# train_needle.py — the needle TTT layer's outer loop on a GPU (PyTorch). The SAME arithmetic as src/fused.mjs and
# src/ttt.mjs: unit keys and queries from a causal mix of the last S embeddings, per-token gates η, α, β, and on every token
# one gradient step on the fast network M (d→h→d, tanh) with momentum and forgetting. The inner gradient is written out
# (as fused.mjs does) and autograd differentiates THROUGH it, so the outer gradient is the exact double-backprop gradient the
# tape takes — held to the tape by --parity (float64, 1e-9) before any training run.
#
# Why a GPU: round 3 trains on haystacks with 2,000-8,000 filler tokens AFTER the needle, so the outer gradient has to run
# back through thousands of inner steps. The JS tape on this laptop's CPU cannot do that at any useful batch.
#
#   python train_needle.py --parity parity-ref.json
#   python train_needle.py --init needle-ttt.json --arm long|short --steps N --batch B --lr x --seed s --out out.json
#   python train_needle.py --eval model.json --L 32768 --n 256          (a monitor only; the judged numbers are made in Node)
#   python train_needle.py --graph-check model.json                     (CUDA-graph prefix reads == the eager scan)
#
# arm short: round 2's haystacks (24-512 tokens, 1-3 pairs anywhere), each read from the state after 0-32,768 filler tokens.
# arm long:  half the steps as short; half put the pairs in the first 16-256 tokens and 2,000-8,000 filler tokens after them
#            before the question, from the same prefix state. The gradient runs through the whole post-needle stretch.
# arm far (round 4): a third short, a third long, a third FAR: the pairs are written inside the no-gradient read, then
#            8,192-262,144 filler tokens are read after them, then a window of 256-4,096 filler tokens and the question with
#            the gradient. The cheap long-span gradient: the needle is already worn by up to 256k filler writes when the
#            window starts, and every filler write in the window is charged for wearing it further (the gates are shared).
#            Every arm-far prefix (before the needle, and the short and long haystacks' prefix) reaches 262,144 tokens, not 32,768:
#            round 3's weights lost the needle when it was WRITTEN after 130k+ filler tokens, not only when it was read far away.
# arm control (round 4's ablation): round 3's long arm continued for the same steps.
# arm far1m (round 5): as far, with every no-gradient span (before the needle, and after it) reaching 1,048,576 tokens, the
#            longest stream the page runs; its control is arm far continued for the same steps. (Every arm draws the same
#            random stream as when it was first run: the bytes are cast after the draw, not drawn as bytes.)
import argparse, base64, json, math, time
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import warnings; warnings.filterwarnings('ignore', category=FutureWarning)

NF, NK, NV = 32, 16, 16
QUERY = NF + NK + NV

def load(path):
    j = json.load(open(path))
    P = {k: np.frombuffer(base64.b64decode(p['f32']), dtype=np.float32).reshape(p['r'], p['c']).astype(np.float64) for k, p in j['params'].items()}
    return j, P

def save(j, P, path, extra):
    j = json.loads(json.dumps(j))
    for k, t in P.items(): j['params'][k]['f32'] = base64.b64encode(t.detach().cpu().numpy().astype(np.float32).tobytes()).decode()
    j['trained'] = extra
    json.dump(j, open(path, 'w'))

class Layer:
    def __init__(self, j, P, dev, dt):
        self.cfg = j['cfg']; c = self.cfg
        self.d, self.h, self.S = c['d'], c['h'], c['S']
        self.etaMax, self.alphaMax = c['etaMax'], c['alphaMax']
        self.P = {k: torch.tensor(v, device=dev, dtype=dt, requires_grad=True) for k, v in P.items()}
        self.dev, self.dt = dev, dt
        self.graphs, self.use_graph = {}, dev == 'cuda' and dt == torch.float32

    # a CUDA graph of G scan steps at batch B, its state held in its own buffers (replayed; held to the eager scan)
    def graph(self, B, G=128):
        if (B, G) in self.graphs: return self.graphs[(B, G)]
        z = lambda *sh: torch.zeros(*sh, device=self.dev, dtype=self.dt)
        d, h = self.d, self.h
        g = {'k': z(B, G, d), 'v': z(B, G, d), 'eta': z(B, G, 1, 1), 'keep': z(B, G, 1, 1), 'beta': z(B, G, 1, 1), 'M1': z(B, d, h), 'M2': z(B, h, d), 'S1': z(B, d, h), 'S2': z(B, h, d)}
        args = lambda: (g['M1'], g['M2'], g['S1'], g['S2'], g['k'], g['v'], g['eta'], g['keep'], g['beta'])
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2): Layer.scan(*args())
        torch.cuda.current_stream().wait_stream(side)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out = Layer.scan(*args())
            for n, o in zip(('M1', 'M2', 'S1', 'S2'), out): g[n].copy_(o)
        g['cg'] = cg; self.graphs[(B, G)] = g
        return g

    # token-parallel: everything that depends only on the tokens and the slow weights. ids [B,T]; recent [B,S] (newest first,
    # -1 = none): the tokens before the window. Returns k, v, q [B,T,d], eta, keep, beta [B,T,1,1], x [B,T,d]
    def prep(self, ids, recent):
        P, S = self.P, self.S
        E = P['E']; B, T = ids.shape
        x = E[ids]
        k = v = q = 0
        gl = {g: P['g_' + g].reshape(1, 1, 1) for g in ('eta', 'alpha', 'beta')}
        full = torch.cat([recent.flip(1), ids], 1)          # the S tokens before the window (oldest first), then the window
        for s in range(S):
            tok = full[:, S - s:S - s + T]                     # hist[s] at window position t is the token s places back
            mask = (tok >= 0).to(self.dt).unsqueeze(-1)
            xs = E[tok.clamp(min=0)] * mask
            k = k + xs @ P['K%d' % s]; v = v + xs @ P['V%d' % s]; q = q + xs @ P['Q%d' % s]
            for g in gl: gl[g] = gl[g] + xs @ P['G_%s%d' % (g, s)]
        unit = lambda z: z / torch.sqrt((z * z).sum(-1, keepdim=True) + 1e-6)
        sg = {g: torch.sigmoid(gl[g]).unsqueeze(-1) for g in gl}
        return unit(k), v, unit(q), self.etaMax * sg['eta'], 1 - self.alphaMax * sg['alpha'], sg['beta'], x

    # the scan: one inner gradient step per token. state = (M1 [B,d,h], M2 [B,h,d], S1, S2)
    @staticmethod
    def scan(M1, M2, S1, S2, k, v, eta, keep, beta):
        for t in range(k.shape[1]):
            kt = k[:, t].unsqueeze(1)                       # [B,1,d]
            act = torch.tanh(kt @ M1)                       # [B,1,h]
            dp = 2 * (act @ M2 - v[:, t].unsqueeze(1))      # [B,1,d]
            dh = (dp @ M2.transpose(1, 2)) * (1 - act * act)
            g2 = act.transpose(1, 2) @ dp                   # [B,h,d]
            g1 = kt.transpose(1, 2) @ dh                    # [B,d,h]
            e, kp, b = eta[:, t], keep[:, t], beta[:, t]
            S2 = b * S2 - e * g2; M2 = kp * M2 + S2
            S1 = b * S1 - e * g1; M1 = kp * M1 + S1
        return M1, M2, S1, S2

    def fresh(self, B):
        z1 = torch.zeros(B, self.d, self.h, device=self.dev, dtype=self.dt); z2 = torch.zeros(B, self.h, self.d, device=self.dev, dtype=self.dt)
        return self.P['W1'].unsqueeze(0).expand(B, -1, -1), self.P['W2'].unsqueeze(0).expand(B, -1, -1), z1, z2

    # read a prefix with no outer gradient (the fused kernel's job in Node): the state it leaves, and its last S tokens
    @torch.no_grad()
    def read_prefix(self, ids, chunk=4096, graph=None):
        B, T = ids.shape
        st = tuple(s.detach().clone() for s in self.fresh(B))
        recent = torch.full((B, self.S), -1, dtype=torch.long, device=self.dev)
        use = self.use_graph if graph is None else graph
        g = self.graph(B) if use else None
        if g:
            for n, s0 in zip(('M1', 'M2', 'S1', 'S2'), st): g[n].copy_(s0)
        for a in range(0, T, chunk):
            c = ids[:, a:a + chunk].long()   # long reads arrive as bytes (a million tokens × 64 streams)
            k, v, q, eta, keep, beta, x = self.prep(c, recent)
            if g:
                G, n = g['k'].shape[1], c.shape[1]; full = n - n % G
                for b0 in range(0, full, G):
                    for nm, t in (('k', k), ('v', v), ('eta', eta), ('keep', keep), ('beta', beta)): g[nm].copy_(t[:, b0:b0 + G])
                    g['cg'].replay()
                if full < n:
                    out = Layer.scan(g['M1'], g['M2'], g['S1'], g['S2'], k[:, full:], v[:, full:], eta[:, full:], keep[:, full:], beta[:, full:])
                    for nm, o in zip(('M1', 'M2', 'S1', 'S2'), out): g[nm].copy_(o)
            else:
                st = Layer.scan(*st, k, v, eta, keep, beta)
            tail = torch.cat([recent.flip(1), c], 1)[:, -self.S:]
            recent = tail.flip(1)
        if g: st = tuple(g[n].clone() for n in ('M1', 'M2', 'S1', 'S2'))
        return st, recent

    # the window, from a state, with the outer gradient: logits at the last token (the question), checkpointed in chunks
    def window(self, ids, state, recent, chunk=256):
        k, v, q, eta, keep, beta, x = self.prep(ids, recent)
        st = state
        T = ids.shape[1]
        for a in range(0, T, chunk):
            sl = slice(a, a + chunk)
            if torch.is_grad_enabled(): st = checkpoint(Layer.scan, *st, k[:, sl], v[:, sl], eta[:, sl], keep[:, sl], beta[:, sl], use_reentrant=False)
            else: st = Layer.scan(*st, k[:, sl], v[:, sl], eta[:, sl], keep[:, sl], beta[:, sl])
        M1, M2 = st[0], st[1]
        out = torch.tanh(q[:, -1].unsqueeze(1) @ M1) @ M2
        return (out.squeeze(1) + x[:, -1]) @ self.P['H'] + self.P['hb']

# ---- the streams (numpy; training draws, not the sealed generator — the judged numbers are made in Node) ----------------
def place(rng, L, pairs, lo, hi):
    used, at = set(), []
    for _ in range(pairs):
        while True:
            p = int(rng.integers(lo, hi))
            if p not in used and p + 1 not in used and p - 1 not in used: break
        used.update((p, p + 1)); at.append(p)
    return at

def draw(rng, B, arm):
    u = rng.random()
    far = arm in ('far', 'far1m')
    kind = ('short' if u < 1 / 3 else 'long' if u < 2 / 3 else 'far') if far else ('long' if u < 0.5 else 'short') if arm in ('long', 'control') else 'short'
    PMAX = {'far': 262144, 'far1m': 1048576}.get(arm, 32768)
    if kind == 'far': return draw_far(rng, B, PMAX)
    long = kind == 'long'
    pairs = 1 + int(rng.random() * 3)
    if long:
        pre = int(16 + rng.random() * 240); post = int(2000 * 4 ** rng.random()); L = pre + post
    else:
        L = int(24 * (512 / 24) ** rng.random())
    P = int((PMAX + 1) ** rng.random()) - 1
    ids = rng.integers(0, NF, size=(B, L + 2)); tg = np.zeros(B, dtype=np.int64)
    for b in range(B):
        keys = rng.choice(NK, size=pairs, replace=False); vals = rng.integers(0, NV, size=pairs)
        at = place(rng, L, pairs, 0, (pre - 1) if long else (L - 1))
        for kk, vv, p in zip(keys, vals, at): ids[b, p] = NF + kk; ids[b, p + 1] = NF + NK + vv
        ask = int(rng.integers(0, pairs)); ids[b, L] = QUERY; ids[b, L + 1] = NF + keys[ask]; tg[b] = NF + NK + vals[ask]
    pre_ids = rng.integers(0, NF, size=(B, P)).astype(np.uint8) if P > 0 else None
    return ids, tg, pre_ids, kind, L

# far: [0-262,144 filler][a 64-token block holding the pairs][8,192-262,144 filler] read with no gradient, then the window
def draw_far(rng, B, PMAX):
    pairs = 1 + int(rng.random() * 3)
    P0 = int((PMAX + 1) ** rng.random()) - 1; D = int(8192 * (PMAX // 8192) ** rng.random()); W = int(256 * 16 ** rng.random())
    pre = rng.integers(0, NF, size=(B, P0 + 64 + D)).astype(np.uint8); ids = rng.integers(0, NF, size=(B, W + 2)); tg = np.zeros(B, dtype=np.int64)
    for b in range(B):
        keys = rng.choice(NK, size=pairs, replace=False); vals = rng.integers(0, NV, size=pairs)
        for kk, vv, p in zip(keys, vals, place(rng, 64, pairs, 0, 63)): pre[b, P0 + p] = NF + kk; pre[b, P0 + p + 1] = NF + NK + vv
        ask = int(rng.integers(0, pairs)); ids[b, W] = QUERY; ids[b, W + 1] = NF + keys[ask]; tg[b] = NF + NK + vals[ask]
    return ids, tg, pre, 'far', D + W

def lr_at(step, total, rate, warm=100):
    if step < warm: return rate * (step + 1) / warm
    p = min(1, (step - warm) / max(1, total - warm))
    return rate * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

def parity(path):
    ref = json.load(open(path)); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    j = ref['model']; _, P = j, {k: np.frombuffer(base64.b64decode(p['f32']), dtype=np.float32).reshape(p['r'], p['c']).astype(np.float64) for k, p in j['params'].items()}
    worst = 0.0
    for c in ref['cases']:
        lay = Layer(j, P, dev, torch.float64)
        ids = torch.tensor([c['ids']], device=dev)
        if c['from']:
            f = c['from']; sh = lambda a, r, cc: torch.tensor(a, device=dev, dtype=torch.float64).reshape(1, r, cc)
            st = (sh(f['M1'], lay.d, lay.h), sh(f['M2'], lay.h, lay.d), sh(f['S1'], lay.d, lay.h), sh(f['S2'], lay.h, lay.d)); recent = torch.tensor([f['recent']], device=dev)
        else:
            st = lay.fresh(1); recent = torch.full((1, lay.S), -1, dtype=torch.long, device=dev)
        assert c['at'] == len(c['ids']) - 1
        logits = lay.window(ids, st, recent, chunk=17)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([c['target']], device=dev))
        gs = [g if g is not None else torch.zeros_like(t) for g, t in zip(torch.autograd.grad(loss, list(lay.P.values()), allow_unused=True), lay.P.values())]   # W1, W2 are unused from a prefix state, as on the tape
        rel = abs(loss.item() - c['loss']) / max(1e-12, abs(c['loss']))
        for (k, t), g in zip(lay.P.items(), gs):
            r = np.array(c['grads'][k]); d = g.detach().cpu().numpy().ravel()
            rel = max(rel, float(np.abs(d - r).max() / max(1e-12, np.abs(r).max())))
        worst = max(worst, rel)
        print('case loss %.9f (tape %.9f) worst relative gap %.2e' % (loss.item(), c['loss'], rel))
    print('PARITY', 'PASS' if worst < 1e-9 else 'FAIL', '%.2e' % worst)
    return worst < 1e-9

@torch.no_grad()
def evaluate(path, L, n, seed=7, B=64, by=None):
    j, P = load(path); lay = Layer(j, P, 'cuda', torch.float32); rng = np.random.default_rng(seed); right = 0
    for a in range(0, n, B):
        b = min(B, n - a); ids = rng.integers(0, NF, size=(b, L)); tg = np.zeros(b, dtype=np.int64); q = np.zeros((b, 2), dtype=np.int64)
        dist = []
        for i in range(b):
            k, vv, p = int(rng.integers(0, NK)), int(rng.integers(0, NV)), int(rng.integers(0, L - 1))
            ids[i, p] = NF + k; ids[i, p + 1] = NF + NK + vv; q[i] = (QUERY, NF + k); tg[i] = NF + NK + vv; dist.append(L - p)
        full = torch.tensor(np.concatenate([ids, q], 1), device='cuda')
        st, recent = lay.read_prefix(full[:, :-64]); lg = lay.window(full[:, -64:], st, recent)
        ok = lg.argmax(-1).cpu().numpy() == tg; right += ok.sum()
        if by is not None:
            for dd, o in zip(dist, ok): kb = int(math.log2(dd)); by.setdefault(kb, [0, 0]); by[kb][0] += int(o); by[kb][1] += 1
    return right / n

# the CUDA-graph read must equal the eager scan (the same ops replayed): a 3,000-token prefix both ways
@torch.no_grad()
def graph_check(path):
    j, P = load(path); lay = Layer(j, P, 'cuda', torch.float32); ids = torch.randint(0, NF, (8, 3001), device='cuda')
    a, ra = lay.read_prefix(ids, graph=False); b, rb = lay.read_prefix(ids, graph=True)
    gap = max(float((x - y).abs().max()) for x, y in zip(a, b)); same = bool((ra == rb).all())
    print('GRAPH', 'PASS' if gap < 1e-5 and same else 'FAIL', '%.2e' % gap); return gap < 1e-5 and same

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parity'); ap.add_argument('--eval'); ap.add_argument('--L', type=int, default=32768); ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--init'); ap.add_argument('--arm', default='long'); ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--lr', type=float, default=1.5e-3); ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--out'); ap.add_argument('--eval-every', type=int, default=200); ap.add_argument('--graph-check'); ap.add_argument('--monitor-L', type=int, default=32768)
    a = ap.parse_args()
    if a.parity: raise SystemExit(0 if parity(a.parity) else 1)
    if a.graph_check: raise SystemExit(0 if graph_check(a.graph_check) else 1)
    if a.eval:
        by = {}; t = time.time(); r = evaluate(a.eval, a.L, a.n, by=by)
        print('eval', a.eval, a.L, r, '%ds' % (time.time() - t), ' '.join('2^%d:%d/%d' % (k, v[0], v[1]) for k, v in sorted(by.items()))); return
    j, P = load(a.init); lay = Layer(j, P, 'cuda', torch.float32)
    params = list(lay.P.values()); opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8)
    rng = np.random.default_rng(a.seed); t0 = time.time(); ema = acc = None; log = open(a.out.replace('.json', '.log'), 'w')
    for step in range(a.steps):
        ids, tg, pre, kind, L = draw(rng, a.batch, a.arm)
        ids_t = torch.tensor(ids, device='cuda'); tg_t = torch.tensor(tg, device='cuda')
        if pre is not None: st, recent = lay.read_prefix(torch.tensor(pre, device='cuda'))
        else:
            st = lay.fresh(a.batch); recent = torch.full((a.batch, lay.S), -1, dtype=torch.long, device='cuda')
        logits = lay.window(ids_t, st, recent)
        loss = torch.nn.functional.cross_entropy(logits, tg_t)
        opt.zero_grad(set_to_none=True); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        for g in opt.param_groups: g['lr'] = lr_at(step, a.steps, a.lr)
        opt.step()
        r = (logits.argmax(-1) == tg_t).float().mean().item()
        ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item(); acc = r if acc is None else 0.95 * acc + 0.05 * r
        if step % 25 == 0 or step == a.steps - 1:
            line = 'step %d loss %.4f acc %.3f norm %.3f %s L %d %ds' % (step, ema, acc, norm, kind, L, time.time() - t0)
            print(line, flush=True); log.write(line + '\n'); log.flush()
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            save(j, lay.P, a.out, {'task': 'needle', 'arm': a.arm, 'steps': step + 1, 'batch': a.batch, 'lr': a.lr, 'seed': a.seed, 'seconds': round(time.time() - t0), 'finalLoss': ema, 'finalAcc': acc, 'trainer': 'scripts/gpu/train_needle.py'})
            m = 'monitor %d: %.3f' % (a.monitor_L, evaluate(a.out, a.monitor_L, 128))
            print(m, flush=True); log.write(m + '\n'); log.flush()

if __name__ == '__main__': main()

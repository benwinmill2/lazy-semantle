"""Compact Semantle solver.

  python semantle.py build [w2v.gz]            one-time: makes semantle_data.npz (~20 MB)
  python semantle.py play word:score ... [--hints NEAR TENTH THOUSANDTH]
  python semantle.py sim 300                   benchmark on random common words (needs build files)

Vocabulary = top VOCAB lowercase words of Google News word2vec. Vectors stored as float16.
"""
import sys, re, numpy as np

VOCAB, TOL, DATA = 30000, 0.016, 'semantle_data.npz'   # TOL in score points: 0.005 rounding + 0.009 max float16 error


def load():
    d = np.load(DATA)
    V = d['v'].astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V, d['w'].tolist(), d['nn'].astype(np.float32), str(d['first'])


def best_guess(V, rem, pool, step=250):
    """Guess whose scores split `rem` into the most evenly sized buckets (max entropy)."""
    best, bh = pool[0], -1.0
    for s in range(0, len(pool), step):
        P = pool[s:s + step]
        S = np.rint(V[P] @ V[rem].T * 1000).astype(np.int64) + 1000      # 0.1-point buckets
        S += np.arange(len(P))[:, None] * 20001
        c = np.bincount(S.ravel(), minlength=len(P) * 20001).reshape(len(P), 20001)
        p = c / len(rem)
        h = -np.where(c > 0, p * np.log2(np.where(c > 0, p, 1)), 0).sum(1)
        i = int(h.argmax())
        if h[i] > bh: bh, best = h[i], P[i]
    return best


def narrow(V, rem, g, score, tol=TOL):
    return rem[np.abs(V[rem] @ V[g] * 100 - score) <= tol]


def choose(V, rem, rng):
    if len(rem) <= 2: return rem[0]
    pool = rem if len(rem) <= 400 else rng.choice(rem, 400, replace=False)
    return best_guess(V, rem, pool)


def rank_by_hints(rem, nn, h):
    """Order candidates by how well their (1st, 10th, 1000th) neighbor sims match the game's hints."""
    h = np.array(h)
    return rem[np.argsort((np.abs(nn[rem] - h) * [2, 1, 1.5]).sum(1))]


def build(src='w2v.gz'):
    from gensim.models import KeyedVectors
    kv = KeyedVectors.load_word2vec_format(src, binary=True, limit=300000); kv.fill_norms()
    M = (kv.vectors / kv.norms[:, None]).astype(np.float32)
    keep = [i for i, w in enumerate(kv.index_to_key) if re.fullmatch(r'[a-z]{3,}', w)][:VOCAB]
    nn = np.zeros((len(keep), 3), np.float32)
    for s in range(0, len(keep), 400):                                    # neighbor stats vs full 300k vocab
        S = M[keep[s:s + 400]] @ M.T
        P = -np.partition(-S, 1001, axis=1)[:, :1002]
        T = -np.sort(-P, axis=1) * 100
        nn[s:s + 400] = T[:, [1, 10, 1000]]
    V = M[keep]; rng = np.random.default_rng(0)
    pool = rng.choice(len(keep), 3000, replace=False)
    first = kv.index_to_key[keep[best_guess(V, np.arange(len(keep)), pool)]]
    np.savez_compressed(DATA, v=V.astype(np.float16), w=np.array([kv.index_to_key[i] for i in keep]),
                        nn=nn.astype(np.float16), first=first)
    print('built; first guess =', first)


def play(args):
    hints = None
    if '--hints' in args:
        k = args.index('--hints'); hints = [float(x) for x in args[k + 1:k + 4]]; args = args[:k]
    V, W, nn, first = load(); idx = {w: i for i, w in enumerate(W)}
    rem = np.arange(len(W))
    for a in args:
        w, s = a.rsplit(':', 1)
        if w not in idx: print('not in vocab:', w); continue
        r = narrow(V, rem, idx[w], float(s))
        if len(r) == 0: r = narrow(V, rem, idx[w], float(s), TOL * 4); print('(widened tolerance)')
        rem = r
    print('candidates left:', len(rem))
    if not len(rem): return print('none: target outside vocab or a score was mistyped')
    if hints and len(rem) > 1:
        top = rank_by_hints(rem, nn, hints)[:8]
        print('best hint matches:', [(W[i], *nn[i].round(2)) for i in top[:5]]); print('NEXT GUESS:', W[top[0]]); return
    print('NEXT GUESS:', first if not args else W[choose(V, rem, np.random.default_rng(0))])


def sim(n):
    V, W, nn, first = load(); idx = {w: i for i, w in enumerate(W)}
    rng = np.random.default_rng(1); ks = []
    d = np.load(DATA); Vt = d['v'].astype(np.float32); Vt /= np.linalg.norm(Vt, axis=1, keepdims=True)
    for t in rng.choice(8000, n, replace=False):
        rem, g = np.arange(len(W)), idx[first]
        for k in range(1, 21):
            if g == t: ks.append(k); break
            rem = narrow(V, rem, g, round(float(Vt[g] @ Vt[t]) * 100, 2))   # game's 2-decimal score
            g = choose(V, rem, rng) if len(rem) else t
    print(f'mean {np.mean(ks):.2f}  max {max(ks)}  solved {len(ks)}/{n}')


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else 'play'
    {'build': lambda: build(*sys.argv[2:3]), 'sim': lambda: sim(int(sys.argv[2])), 'play': lambda: play(sys.argv[2:])}[c]()

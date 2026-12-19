"""Step 3 clustering benchmark: K-Means, BIRCH + Ward and Leiden on every retained website.

Reads the processed matrices read-only and writes to output/partb/clustering/.
Every fit is cached (labels .npy plus a .json record), so runs are resumable.
Any other algorithm (e.g. Leiden) can be scored with `evaluate_labels`, or added to
the tables with `save_run`: int32 labels in processed_row order, -1 for noise.

    uv run python scripts/partb_clustering.py            # full grid
    uv run python scripts/partb_clustering.py --views E5 --algorithms leiden
"""
from __future__ import annotations
from itertools import combinations
from pathlib import Path
import argparse, json, time, warnings
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN, Birch, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             pairwise_distances_argmin)
from sklearn.mixture import GaussianMixture
from partb_preprocessing import SEED, digest, write_json

ROOT = Path(__file__).resolve().parents[1]
VIEWS = {'TF-IDF': 'tf_idf', 'E5': 'e5', 'Qwen': 'qwen'}
KS = (8, 12, 16, 20, 30, 40, 60)
KS_EDGE = (4, 6, 80, 100)                            # K-Means only, added after the grid to test its edges
KMEANS_SEEDS = tuple(SEED + i for i in range(5))
BIRCH_SEEDS = tuple(SEED + i for i in range(3))      # row orders: BIRCH depends on insertion order
BIRCH_T = {'TF-IDF': (.80, .75, .70), 'E5': (.95, .90, .87), 'Qwen': (.85, .80, .75)}
MAX_K_SKLEARN = 2000                                 # above this, Davies-Bouldin and Calinski-Harabasz are left blank
MAX_SUBCLUSTERS = 22000                              # Ward memory grows with the square of this
# Selection rule, fixed before the full grid was run.
MAX_SHARE, MIN_SHARE, TIE_MARGIN = .40, .001, .05
# Leiden chooses its own number of communities and always leaves a few tiny ones, so MIN_SHARE would
# reject every setting. Fixed before the Leiden grid (after a 3-fit timing test): instead of the
# smallest-cluster condition, at most 5% of sites may sit in clusters below MIN_SHARE.
MAX_TINY = {'Leiden': .05}
# Leiden: graph settings follow the development study in notebook 04a (union graph, binary weights).
NEIGHBOURS, GAMMAS = (10, 20, 40), (.25, .5, 1., 2., 4.)
LEIDEN_SEEDS = (SEED, SEED + 101, SEED + 202)        # the seeds of notebook 04a
LEIDEN_04A = {'TF-IDF': (10, 2.), 'E5': (40, 2.), 'Qwen': (40, 1.)}     # chosen on development sites in notebook 04a


class Benchmark:
    """Processed matrices plus a cache of fitted labels and their metrics."""
    def __init__(self, root=ROOT, out=None):
        self.root = Path(root)
        self.src = self.root / 'output/partb/preprocessing_v2/final'
        self.out = Path(out) if out else self.root / 'output/partb/clustering'
        self.contract = json.loads((self.src / 'contract.json').read_text())
        self.mapping = pd.read_csv(self.src / 'row_mapping.csv')
        self.n = len(self.mapping)
        self.key = digest(self.contract)
        assert (self.mapping.processed_row == np.arange(self.n)).all(), 'Row mapping is not in order'
        assert digest(self.mapping.host.tolist()) == self.contract['retained_digest'], 'Hosts changed'
        for d in ('labels', 'runs'):
            (self.out / d).mkdir(parents=True, exist_ok=True)

    def load(self, view):
        X = np.load(self.src / VIEWS[view] / 'vectors.npy').astype(np.float32, copy=False)
        assert len(X) == self.n, f'{view}: wrong number of rows'
        return X

    def _paths(self, name):
        return self.out / 'labels' / f'{name}.npy', self.out / 'runs' / f'{name}.json'

    def cached(self, name):
        labels, record = self._paths(name)
        if not record.exists():
            return None
        r = json.loads(record.read_text())
        if r.get('data_key') != self.key:
            return None
        return r if r['status'] != 'ok' or labels.exists() else None

    def labels(self, name):
        return np.load(self._paths(name)[0])

    def save_run(self, X, view, algorithm, setting, seed, labels, seconds=np.nan, **extra):
        """Score one labelling and store it. Works for any algorithm."""
        name = run_name(view, algorithm, setting, seed)
        labels = np.asarray(labels, dtype=np.int32)
        assert labels.shape == (self.n,), f'{name}: expected {self.n} labels'
        path, record = self._paths(name)
        np.save(path, labels)
        r = dict(name=name, view=view, algorithm=algorithm, setting=setting, seed=int(seed), status='ok',
                 seconds=float(seconds), data_key=self.key, **extra, **evaluate_labels(X, labels))
        write_json(record, r)
        return r

    def skip_run(self, view, algorithm, setting, seed, reason, **extra):
        name = run_name(view, algorithm, setting, seed)
        write_json(self._paths(name)[1], dict(name=name, view=view, algorithm=algorithm, setting=setting,
                   seed=int(seed), status=reason, data_key=self.key, **extra))

    def runs(self):
        rows = [json.loads(p.read_text()) for p in sorted((self.out / 'runs').glob('*.json'))]
        df = pd.DataFrame([r for r in rows if r.get('data_key') == self.key])
        if len(df):
            df.to_csv(self.out / 'runs.csv', index=False)
        return df


def run_name(view, algorithm, setting, seed):
    return f'{VIEWS.get(view, view)}__{algorithm.lower()}__{setting}__s{int(seed)}'


# ---------------------------------------------------------------- metrics

def cosine_silhouette(X, labels):
    """Exact mean cosine silhouette over all rows, in O(n k).

    For unit vectors the summed cosine distance from x to a cluster is |C| - x.sum(C),
    so no pairwise distance matrix (and no sampling) is needed.
    """
    ids, y = np.unique(labels, return_inverse=True)
    n, k = len(y), len(ids)
    if k < 2 or k >= n:
        return np.nan
    size = np.bincount(y, minlength=k).astype(np.float64)
    onehot = sparse.csr_matrix((np.ones(n, dtype=np.float64), (y, np.arange(n))), shape=(k, n))
    sums = onehot @ X
    sums = np.asarray(sums.todense() if sparse.issparse(sums) else sums, dtype=np.float64)
    total = 0.; step = int(np.clip(2.5e7 // k, 64, 16384))      # about 200 MB per block, however large k is
    for i in range(0, n, step):
        yy = y[i:i+step]; r = np.arange(len(yy))
        dist = np.maximum(size - np.asarray(X[i:i+step] @ sums.T), 0)      # rounding can give tiny negatives
        own = dist[r, yy] / np.maximum(size[yy] - 1, 1)
        mean = dist / size
        mean[r, yy] = np.inf
        other = mean.min(axis=1)
        top = np.maximum(own, other)
        s = (other - own) / np.maximum(top, 1e-12)
        s[(size[yy] == 1) | (top < 1e-5)] = 0        # singletons, and copies split between clusters (0/0)
        total += s.sum()
    return float(total / n)


def evaluate_labels(X, labels):
    """Internal metrics and size statistics. Noise (-1) is excluded from the metrics."""
    labels = np.asarray(labels); keep = labels >= 0
    Z, y = (X, labels) if keep.all() else (X[keep], labels[keep])
    size = np.bincount(y) if len(y) else np.array([], dtype=int)
    size = size[size > 0]; k = len(size); tiny = size[size < MIN_SHARE*len(labels)]
    r = dict(k=k, noise=float(1 - keep.mean()), largest=float(size.max()/len(labels)) if k else np.nan,
             smallest=float(size.min()/len(labels)) if k else np.nan, tiny=float(tiny.sum()/len(labels)),
             silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    if 1 < k < len(y):
        r['silhouette'] = cosine_silhouette(Z, y)
        # sklearn needs dense input for these two, and memory that grows with k squared
        if not sparse.issparse(Z) and k <= MAX_K_SKLEARN:
            r['davies_bouldin'] = float(davies_bouldin_score(Z, y))
            r['calinski_harabasz'] = float(calinski_harabasz_score(Z, y))
    return r


# ---------------------------------------------------------------- algorithms

def run_kmeans(b, X, view, k, seed, n_init=5, init='k-means++', algorithm='KMeans'):
    setting = f'k{k}' if (n_init, init) == (5, 'k-means++') else f'k{k}-{init}-n{n_init}'
    hit = b.cached(run_name(view, algorithm, setting, seed))
    if hit:
        return hit
    t = time.time()
    m = KMeans(k, init=init, n_init=n_init, max_iter=300, random_state=seed).fit(X)
    return b.save_run(X, view, algorithm, setting, seed, m.labels_, time.time()-t, k_requested=k,
                      n_init=n_init, init=init, inertia=float(m.inertia_), iterations=int(m.n_iter_))


def run_birch(b, X, view, threshold, seed, ks=KS, branching=50, cap=MAX_SUBCLUSTERS):
    """One CF-tree and one Ward tree, cut at every k. Rows are inserted in a seeded order."""
    def setting(k):
        return f't{threshold:.2f}-bf{branching}-k{k}'
    if all(b.cached(run_name(view, 'BIRCH', setting(k), seed)) for k in ks):
        return
    t = time.time(); order = np.random.default_rng(seed).permutation(len(X))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        centers = Birch(threshold=threshold, branching_factor=branching, n_clusters=None,
                        compute_labels=False).fit(X[order]).subcluster_centers_
    m = len(centers)
    info = dict(threshold=threshold, branching=branching, subclusters=m)
    if m > cap or m < max(2, min(ks)):
        reason = 'skipped: too many subclusters' if m > cap else 'skipped: too few subclusters'
        for k in ks:
            b.skip_run(view, 'BIRCH', setting(k), seed, reason, k_requested=k, **info)
        return
    nearest = pairwise_distances_argmin(X, centers)
    tree = linkage(centers.astype(np.float64), 'ward')
    seconds = time.time() - t
    for k in ks:
        if k <= m:
            b.save_run(X, view, 'BIRCH', setting(k), seed, (fcluster(tree, k, 'maxclust') - 1)[nearest],
                       seconds, k_requested=k, **info)
        else:
            b.skip_run(view, 'BIRCH', setting(k), seed, 'skipped: too few subclusters', k_requested=k, **info)


def neighbours(b, view, wanted=max(NEIGHBOURS), seed=SEED):
    """Approximate cosine nearest neighbours (HNSW, parameters of notebook 04a), cached on disk.

    Multi-threaded HNSW is not exactly repeatable, so the cached file is the reference."""
    path = b.out / (f'knn_{VIEWS[view]}_{wanted}_{b.key}' + ('' if seed == SEED else f'_s{seed}') + '.npy')
    if path.exists():
        return np.load(path)
    import hnswlib
    X = b.load(view); wanted = min(wanted, b.n - 2)
    index = hnswlib.Index(space='cosine', dim=X.shape[1])
    index.init_index(b.n, M=24, ef_construction=180, random_seed=int(seed))
    index.add_items(X, np.arange(b.n)); index.set_ef(160)
    I = index.knn_query(X, k=wanted + 1)[0].astype(np.int64)
    # Move the site itself to the end, keeping the others in order of similarity, then drop it.
    order = np.argsort(I == np.arange(b.n)[:, None], axis=1, kind='stable')
    I = np.take_along_axis(I, order, axis=1)[:, :wanted].astype(np.int32)
    np.save(path, I)
    return I


def neighbour_recall(b, view, queries=500, top=10):
    """Share of the exact nearest neighbours that the approximate search found."""
    X, I = b.load(view), neighbours(b, view)
    q = np.random.default_rng(SEED).choice(b.n, min(queries, b.n), replace=False)
    S = X[q] @ X.T; S[np.arange(len(q)), q] = -np.inf
    exact = np.argpartition(S, -top, axis=1)[:, -top:]
    return float(np.mean([len(np.intersect1d(a, I[i, :top])) / top for a, i in zip(exact, q)]))


def leiden_setting(nn, gamma, mode='union', weights='binary'):
    return f'nn{nn}-g{gamma:.2f}' + ('' if (mode, weights) == ('union', 'binary') else f'-{mode}-{weights}')


def run_leiden(b, view, nn, seed, gammas=GAMMAS, mode='union', weights='binary', graph_seed=SEED, algorithm='Leiden'):
    """Leiden communities of one neighbour graph at several resolutions."""
    todo = [g for g in gammas if not b.cached(run_name(view, algorithm, leiden_setting(nn, g, mode, weights), seed))]
    if not todo:
        return
    import igraph, leidenalg
    X = b.load(view); I = neighbours(b, view, seed=graph_seed)[:, :nn]; n = b.n
    if weights == 'binary':                      # edge existence is all that matters, so skip the similarities
        sim = np.ones(I.size, dtype=np.float32)
    else:
        sim = np.maximum(np.concatenate([np.einsum('ij,ikj->ik', X[i:i+1024], X[I[i:i+1024]]).ravel()
                                         for i in range(0, n, 1024)]), 1e-6)
    A = sparse.csr_matrix((sim, I.ravel(), np.arange(0, I.size + 1, I.shape[1])), shape=(n, n)); del sim, I
    A = sparse.triu(A.maximum(A.T) if mode == 'union' else A.minimum(A.T), 1).tocoo(); A.eliminate_zeros()
    rows, cols, W = A.row.astype(np.int32), A.col.astype(np.int32), A.data.astype(np.float32); del A
    graph = igraph.Graph(n=n, edges=np.column_stack([rows, cols]))
    graph.es['weight'] = W.tolist()
    info = dict(neighbours=nn, graph=mode, weights=weights, edges=len(W), isolates=float(np.mean(np.array(graph.degree()) == 0)))
    for g in todo:
        t = time.time()
        p = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition, weights='weight',
                                     resolution_parameter=float(g), n_iterations=4, seed=int(seed))
        y = np.asarray(p.membership); del p
        b.save_run(X, view, algorithm, leiden_setting(nn, g, mode, weights), seed, y, time.time()-t, gamma=float(g),
                   modularity=float(graph.modularity(y.tolist(), weights='weight')),
                   cross_edges=float(W[y[rows] != y[cols]].sum(dtype=float) / W.sum(dtype=float)), **info)


def run_leiden_regraph(b, views=tuple(VIEWS)):
    """Diagnostic: the 04a settings on a second, independently built neighbour graph."""
    for view in views:
        nn, gamma = LEIDEN_04A[view]
        for s in LEIDEN_SEEDS:
            run_leiden(b, view, nn, s, gammas=(gamma,), graph_seed=SEED + 1, algorithm='Leiden-regraph')


def _leiden_job(job):
    root, out, kw = job
    run_leiden(Benchmark(root, out), **kw)
    return kw


def run_leiden_grid(b, views=tuple(VIEWS), log=print, processes=1):
    """The full grid, plus a test of the two graph choices at 20 neighbours and resolution 1.

    Each process can need several GB at 40 neighbours; three at once exhausted 10 GB of RAM."""
    from multiprocessing import get_context
    jobs = []
    for view in views:
        for nn in NEIGHBOURS[::-1]:
            jobs += [dict(view=view, nn=nn, seed=s) for s in LEIDEN_SEEDS]
        for mode, weights in (('mutual', 'binary'), ('union', 'cosine')):
            jobs += [dict(view=view, nn=20, seed=s, gammas=(1.,), mode=mode, weights=weights) for s in LEIDEN_SEEDS]
    jobs = [j for j in jobs if not all(b.cached(run_name(j['view'], 'Leiden', leiden_setting(
        j['nn'], g, j.get('mode', 'union'), j.get('weights', 'binary')), j['seed'])) for g in j.get('gammas', GAMMAS))]
    if not jobs:
        return
    for view in {j['view'] for j in jobs}:
        neighbours(b, view)
    t = time.time()
    with get_context('spawn').Pool(processes, maxtasksperchild=1) as pool:
        for i, kw in enumerate(pool.imap_unordered(_leiden_job, [(b.root, b.out, j) for j in jobs]), 1):
            log(f'Leiden {i}/{len(jobs)} {kw} ({time.time()-t:.0f}s)')


def run_grid(b, views=tuple(VIEWS), ks=KS, log=print):
    for view in views:
        X = b.load(view); t = time.time()
        for k in ks:
            for seed in KMEANS_SEEDS:
                run_kmeans(b, X, view, k, seed)
            log(f'{view} KMeans k={k} done ({time.time()-t:.0f}s)')
        for n_init, init in [(1, 'k-means++'), (10, 'k-means++'), (1, 'random'), (5, 'random'), (10, 'random')]:
            for seed in KMEANS_SEEDS:
                run_kmeans(b, X, view, 20, seed, n_init=n_init, init=init)
        log(f'{view} KMeans init test done ({time.time()-t:.0f}s)')
        for th in BIRCH_T[view]:
            for seed in BIRCH_SEEDS:
                run_birch(b, X, view, th, seed, ks)
            log(f'{view} BIRCH threshold={th} done ({time.time()-t:.0f}s)')
        run_birch(b, X, view, BIRCH_T[view][1], BIRCH_SEEDS[0], ks, branching=100)
        log(f'{view} BIRCH branching test done ({time.time()-t:.0f}s)')
        b.runs()


def run_edges(b, views=tuple(VIEWS), log=print):
    """K-Means beyond both ends of the grid. A diagnostic: not used by the selection rule."""
    for view in views:
        if all(b.cached(run_name(view, 'KMeans-edge', f'k{k}', s)) for k in KS_EDGE for s in KMEANS_SEEDS):
            continue
        X = b.load(view)
        for k in KS_EDGE:
            for seed in KMEANS_SEEDS:
                run_kmeans(b, X, view, k, seed, algorithm='KMeans-edge')
        log(f'{view} edge test done')


def run_originals(b, corpus, ks, log=print):
    """K-Means on the original matrices (same hosts), for comparison with the processed ones."""
    for view, k in ks.items():
        seeds = KMEANS_SEEDS[:3]
        if all(b.cached(run_name(view, 'KMeans-original', f'k{k}', s)) for s in seeds):
            continue
        X = sparse.vstack([x for _, x in corpus.blocks(view)], format='csr')[b.mapping.source_row.to_numpy()] \
            if view == 'TF-IDF' else corpus.read(view, b.mapping.source_row.to_numpy())
        if not sparse.issparse(X):
            X /= np.linalg.norm(X, axis=1, keepdims=True)
        for seed in seeds:
            # n_init=1 for sparse TF-IDF (60,000 features) to keep the runtime reasonable
            t = time.time(); n_init = 1 if sparse.issparse(X) else 5
            m = KMeans(k, n_init=n_init, max_iter=300, random_state=seed).fit(X)
            b.save_run(X, view, 'KMeans-original', f'k{k}', seed, m.labels_, time.time()-t, k_requested=k, n_init=n_init)
            log(f'{view} original k={k} seed={seed} {time.time()-t:.0f}s')


def screen_rejected(b, n=15000, k=20):
    """Why HDBSCAN and diagonal GMM were not used: both on one random sample, with K-Means as reference."""
    path = b.out / f'screen_{n}_{b.key}.csv'
    if path.exists():
        return pd.read_csv(path)
    ix = np.sort(np.random.default_rng(SEED).choice(b.n, min(n, b.n), replace=False)); rows = []
    for view in VIEWS:
        X = b.load(view)[ix]
        ref = KMeans(k, n_init=5, random_state=SEED).fit_predict(X)
        models = {'KMeans (reference)': None,
                  'HDBSCAN min_cluster_size=15': HDBSCAN(min_cluster_size=15, min_samples=5, n_jobs=-1, copy=True),
                  'HDBSCAN min_cluster_size=50': HDBSCAN(min_cluster_size=50, min_samples=5, n_jobs=-1, copy=True),
                  'GMM diagonal': GaussianMixture(k, covariance_type='diag', reg_covar=1e-5, random_state=SEED)}
        for name, model in models.items():
            t = time.time(); y = ref if model is None else model.fit_predict(X)
            rows.append(dict(view=view, model=name, seconds=time.time()-t, ari_vs_kmeans=adjusted_rand_score(ref, y),
                             **evaluate_labels(X, y)))
    df = pd.DataFrame(rows); df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------- tables and selection

def summarise(b, runs=None):
    """One row per setting: metric means over repeats plus stability (mean pairwise ARI)."""
    runs = b.runs() if runs is None else runs
    metrics = ['k', 'noise', 'largest', 'smallest', 'tiny', 'silhouette', 'davies_bouldin', 'calinski_harabasz', 'seconds']
    rows = []
    if 'tiny' not in runs or runs.tiny.isna().any():      # runs saved before this column existed
        runs = runs.copy(); ok = runs.status == 'ok'
        def tiny(name):
            y = b.labels(name); size = np.bincount(y[y >= 0]); return size[size < MIN_SHARE*len(y)].sum() / len(y)
        old = ok & (runs.tiny.isna() if 'tiny' in runs else True)
        runs.loc[old, 'tiny'] = [tiny(x) for x in runs.name[old]]
    for (view, algorithm, setting), g in runs.groupby(['view', 'algorithm', 'setting'], sort=False):
        ok = g[g.status == 'ok']
        r = dict(view=view, algorithm=algorithm, setting=setting, repeats=len(ok), status=g.status.iloc[0])
        for c in ('k_requested', 'threshold', 'branching', 'subclusters', 'n_init', 'init', 'neighbours', 'gamma', 'graph', 'weights'):
            if c in g and g[c].notna().any():
                r[c] = g[c].mean() if c == 'subclusters' else g[c].iloc[0]
        if len(ok):
            r['status'] = 'ok' if len(ok) == len(g) else f'ok ({len(g)-len(ok)} skipped)'
            r.update(ok[metrics].mean().to_dict()); r['silhouette_sd'] = ok.silhouette.std()
            if len(ok) > 1:
                L = [b.labels(x) for x in ok.name]
                r['stability'] = float(np.mean([adjusted_rand_score(x, y) for x, y in combinations(L, 2)]))
        rows.append(r)
    return pd.DataFrame(rows)


def select(summary):
    """Pick one setting per view and algorithm with the rule stated at the top of this file."""
    out = []
    for (view, algorithm), g in summary[summary.stability.notna()].groupby(['view', 'algorithm'], sort=False):
        g = g.copy()
        small = g.tiny <= MAX_TINY[algorithm] if algorithm in MAX_TINY else g.smallest >= MIN_SHARE
        ok = (g.largest <= MAX_SHARE) & small
        if not ok.any():
            best = g.sort_values(['largest', 'k']).iloc[0].to_dict(); best.update(fallback=True, score=np.nan)
        else:
            g = g[ok]
            g['score'] = pd.concat([g.silhouette.rank(pct=True), (-g.davies_bouldin).rank(pct=True),
                                    g.stability.rank(pct=True)], axis=1).mean(axis=1)
            near = g[g.score >= g.score.max() - TIE_MARGIN]
            best = near.sort_values(['k', 'score'], ascending=[True, False]).iloc[0].to_dict()
            best['fallback'] = False
        best['feasible'] = int(ok.sum()); out.append(best)
    return pd.DataFrame(out)


def final_run(runs, choice):
    """The repeat to report for a chosen setting: the one with the best silhouette."""
    g = runs[(runs.view == choice['view']) & (runs.algorithm == choice['algorithm']) &
             (runs.setting == choice['setting']) & (runs.status == 'ok')]
    return g.sort_values('silhouette', ascending=False).name.iloc[0]


# ---------------------------------------------------------------- interpretation

STOP = set('και του της τησ των στη στην στο στον στα στις στισ στους στουσ απο από για τους τουσ μια τις τισ ενα ειναι '
           'είναι με σε το τα τη την ο η οι να που θα μας μασ σας σασ ή ως ωσ κατα αυτο αν δεν στ '
           'with the and this that for from you your our are of to in on is it we by or an at as be all'.split())


def load_terms(corpus, mapping):
    """Word-presence matrix from the original TF-IDF, in processed_row order, with its vocabulary."""
    names = joblib.load(corpus.rep / 'tfidf/models.joblib')['word'].get_feature_names_out()
    parts = []
    for _, block in corpus.blocks('TF-IDF', 1024):
        block = block[:, :len(names)].tocsr(); block.data = (block.data > 0).astype(np.float32)
        block.eliminate_zeros(); parts.append(block)
    return sparse.vstack(parts, format='csr')[mapping.source_row.to_numpy()], np.asarray(names, dtype=str)


def distinctive_terms(P, names, labels, take=10, min_share=.05):
    """Terms over-represented in each cluster: lift weighted by how many of its sites use them."""
    ids, y = np.unique(labels, return_inverse=True); size = np.bincount(y)
    onehot = sparse.csr_matrix((np.ones(len(y), dtype=np.float32), (y, np.arange(len(y)))), shape=(len(ids), len(y)))
    counts = np.asarray((onehot @ P).todense()); total = counts.sum(axis=0)
    usable = np.array([len(w) >= 3 and w.casefold() not in STOP and ' ' not in w for w in names])
    rows = []
    for i, c in enumerate(ids):
        inside = counts[i] / size[i]; outside = (total - counts[i] + 1) / (len(y) - size[i] + 2)
        score = np.where(usable & (inside >= min_share), np.sqrt(inside) * np.log2((inside + 1e-9) / outside), -np.inf)
        top = [j for j in np.argsort(-score)[:take] if score[j] > 0]
        rows.append(dict(cluster=int(c), sites=int(size[i]), share=size[i]/len(y), terms=', '.join(names[top])))
    return pd.DataFrame(rows)


def example_rows(X, labels, cluster, central=3, random=3, seed=SEED):
    """Rows nearest the cluster centroid plus random members, so examples are not only the best ones."""
    ix = np.flatnonzero(labels == cluster); c = X[ix].mean(axis=0)
    near = ix[np.argsort(-(X[ix] @ c))[:central]]; rest = np.setdiff1d(ix, near)
    pick = np.random.default_rng(seed + int(cluster)).choice(rest, min(random, len(rest)), replace=False)
    return near, pick


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--views', nargs='+', choices=list(VIEWS), default=list(VIEWS))
    a.add_argument('--algorithms', nargs='+', choices=['kmeans-birch', 'leiden'], default=['kmeans-birch', 'leiden'])
    a.add_argument('--processes', type=int, default=1, help='parallel Leiden fits (memory-hungry)')
    args = a.parse_args(); bench = Benchmark(); show = lambda s: print(s, flush=True)
    if 'kmeans-birch' in args.algorithms:
        run_grid(bench, args.views, log=show)
    if 'leiden' in args.algorithms:
        run_leiden_grid(bench, args.views, log=show, processes=args.processes)
    print(bench.runs().groupby(['view', 'algorithm', 'status']).size())

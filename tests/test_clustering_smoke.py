"""Synthetic-data smoke test of partb_clustering. Run directly: uv run python tests/test_clustering_smoke.py"""
from pathlib import Path
import json, sys, tempfile
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import partb_clustering as pc
from partb_preprocessing import digest

with tempfile.TemporaryDirectory() as td:
    root = Path(td); src = root / 'output/partb/preprocessing_v2/final'; src.mkdir(parents=True)
    rng = np.random.default_rng(0); n, k = 600, 4
    truth = np.repeat(np.arange(k), n // k)
    X = normalize(np.eye(k, 16)[truth] + rng.normal(scale=.08, size=(n, 16))).astype(np.float32)
    hosts = [f's{i}.gr' for i in range(n)]
    pd.DataFrame(dict(source_row=range(n), host=hosts, processed_row=range(n))).to_csv(src/'row_mapping.csv', index=False)
    (src/'contract.json').write_text(json.dumps(dict(retained_digest=digest(hosts))))
    for folder in pc.VIEWS.values():
        (src/folder).mkdir(); np.save(src/folder/'vectors.npy', X)
    b = pc.Benchmark(root); X = b.load('E5')

    # The O(nk) silhouette equals sklearn's, for dense and sparse input and with singletons.
    noisy = rng.integers(0, 5, n); noisy[0] = 9
    for y in (truth, noisy):
        want = silhouette_score(X, y, metric='cosine')
        assert abs(pc.cosine_silhouette(X, y) - want) < 1e-4
        assert abs(pc.cosine_silhouette(sparse.csr_matrix(X), y) - want) < 1e-4

    # Identical sites split between clusters must not blow up the silhouette.
    D = np.repeat(X[:20], 4, axis=0); y = np.arange(80) // 2
    assert abs(pc.cosine_silhouette(D, y)) < 1e-6
    assert -1 <= pc.cosine_silhouette(np.vstack([X, D]), np.r_[truth, 10 + y]) <= 1

    # Noise is excluded from the metrics and counted.
    part = truth.copy(); part[:60] = -1; r = pc.evaluate_labels(X, part)
    assert abs(r['noise'] - .1) < 1e-9 and r['k'] == k
    assert np.isnan(pc.evaluate_labels(X, np.zeros(n, dtype=int))['silhouette'])

    # Both algorithms recover the blobs; K-Means is deterministic and cached.
    for seed in (1, 2):
        r = pc.run_kmeans(b, X, 'E5', k, seed)
        assert adjusted_rand_score(truth, b.labels(r['name'])) > .99
        pc.run_birch(b, X, 'E5', .2, seed, ks=(3, k))
        assert adjusted_rand_score(truth, b.labels(pc.run_name('E5', 'BIRCH', f't0.20-bf50-k{k}', seed))) > .99
    path = b._paths(r['name']); first = b.labels(r['name']); stamp = path[0].stat().st_mtime_ns
    pc.run_kmeans(b, X, 'E5', k, 2); assert path[0].stat().st_mtime_ns == stamp, 'cache was not used'
    path[1].unlink(); pc.run_kmeans(b, X, 'E5', k, 2); assert (b.labels(r['name']) == first).all()

    # Leiden recovers the blobs (several communities per blob are allowed), and neighbours exclude the site itself.
    I = pc.neighbours(b, 'E5'); assert I.shape == (n, 40) and not (I == np.arange(n)[:, None]).any()
    assert pc.neighbour_recall(b, 'E5', 100) > .95
    for seed in (1, 2):
        for kw in ({}, dict(mode='mutual'), dict(weights='cosine')):
            pc.run_leiden(b, 'E5', 20, seed, gammas=(.25,), **kw)
            y = b.labels(pc.run_name('E5', 'Leiden', pc.leiden_setting(20, .25, **kw), seed))
            assert all(len(set(truth[y == c])) == 1 for c in set(y)), 'a community mixes blobs'

    # The subcluster cap skips and logs the fit.
    pc.run_birch(b, X, 'E5', .01, 1, ks=(k,), cap=50)
    s = pc.summarise(b)
    assert s.status.str.contains('too many').sum() == 1
    choice = pc.select(s); assert set(choice.algorithm) == {'KMeans', 'BIRCH', 'Leiden'}
    assert all(b.labels(pc.final_run(b.runs(), c)).shape == (n,) for c in choice.to_dict('records'))

    P = sparse.csr_matrix(np.eye(k, dtype=np.float32)[truth])
    t = pc.distinctive_terms(P, np.array(['alpha', 'beta', 'gamma', 'delta']), truth)
    assert t.terms.tolist() == ['alpha', 'beta', 'gamma', 'delta']
print('clustering smoke test passed')

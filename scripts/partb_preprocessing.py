"""Greek Web preprocessing: auditable quality flags, experiments, and safe export.
Reads original SQLite/TF-IDF/E5/Qwen data without modifying it. All feature fitting
uses development domains; the 200-site annotation cohort is never used for tuning.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json, math, re, sqlite3, time, warnings, zlib, unicodedata
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import Birch, MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import normalize
from sklearn.utils.sparsefuncs import mean_variance_axis
SEED = 3352606
PREPROCESSING_API = "single-file-v2.1"  # Detect stale two-module facades in notebooks.
TOK = re.compile(r"[^\W_\d]+", re.UNICODE)
PLACEHOLDER = re.compile(r"under construction|coming soon|domain for sale|buy this domain|registered domain|domain parking|website under construction|υπο κατασκευ|υπό κατασκευ|σε κατασκευ|προσεχως|προσεχώς", re.I)

def digest(x):
    return sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str)); tmp.replace(path)

def _sqlite(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)

class Corpus:
    """Manifest-aligned, memory-bounded access to all three source feature views."""
    def __init__(self, root):
        self.root = Path(root).resolve(); self.rep = self.root / 'output/partb/representations'
        self.out = self.root / 'output/partb/preprocessing_v2'; self.out.mkdir(parents=True, exist_ok=True)
        self.db = self.root / 'output/partb/site_text.sqlite3'; self.manifest = pd.read_csv(self.rep / 'manifest.csv')
        self.meta = json.loads((self.rep / 'manifest.json').read_text()); self.hosts = self.manifest.host.astype(str).tolist(); assert len(set(self.hosts)) == len(self.hosts)
        assert digest(self.hosts) == self.meta['manifest_host_digest'], 'Manifest changed'
        self.index = pd.Series(np.arange(len(self.hosts)), index=self.hosts); self.exports, self._arrays = {}, {}
        for name, folder, dim in [('TF-IDF', 'tfidf', 60000), ('E5', 'dense', 384), ('Qwen', 'llm', 1024)]:
            info = json.loads((self.rep / folder / 'progress.json').read_text()); assert info['rows'] == info['total'] == len(self.hosts)
            assert info['manifest_digest'] == self.meta['manifest_host_digest']
            assert int(info.get('columns', info.get('dim', 0))) == dim
            self.exports[name] = dict(folder=folder, dim=dim, info=info)
    def split(self, name):
        return self.manifest.loc[self.manifest.split == name].sort_values('rank').host.tolist()
    def indices(self, hosts):
        return self.index.loc[list(hosts)].to_numpy(dtype=np.int64)
    def read(self, name, indices):
        ix = np.asarray(indices, dtype=np.int64)
        if name != 'TF-IDF':
            if name not in self._arrays:
                self._arrays[name] = np.load(self.rep / self.exports[name]['folder'] / 'vectors.npy', mmap_mode='r')
            return np.asarray(self._arrays[name][ix], dtype=np.float32)
        width = self.exports['TF-IDF']['info']['shard_rows']; order = np.argsort(ix, kind='stable'); ss = ix[order]; parts = []
        for block in np.unique(ss // width):
            local = ss[ss // width == block] % width; parts.append(sparse.load_npz(self.rep / 'tfidf' / f'shard_{block:04d}.npz')[local])
        return sparse.vstack(parts, format='csr')[np.argsort(order)] if parts else sparse.csr_matrix((0, 60000))
    def blocks(self, name, size=2048):
        for i in range(0, len(self.hosts), size):
            yield i, self.read(name, np.arange(i, min(i + size, len(self.hosts))))
    def page_sample(self, hosts, pages=2, words=1000):
        """Normalized saved text for lexical deduplication (not embedding recreation)."""
        result = {}
        with _sqlite(self.db) as con:
            for i in range(0, len(hosts), 180):
                batch = hosts[i:i+180]; grouped = defaultdict(list)
                sql = ('SELECT host,is_home,words,url,text_hash,payload FROM pages '
                       f"WHERE host IN ({','.join('?'*len(batch))}) ORDER BY host,is_home DESC,words DESC,url")
                for host, _, _, _, hsh, payload in con.execute(sql, batch):
                    if len(grouped[host]) < pages and hsh not in {x[0] for x in grouped[host]}:
                        grouped[host].append((hsh, payload))
                for host in batch:
                    tokens = []
                    for _, payload in grouped[host]:
                        if len(tokens) >= words: break
                        s = unicodedata.normalize('NFC', zlib.decompress(payload).decode('utf-8')).casefold(); tokens.extend(TOK.findall(s)[:words-len(tokens)])
                    result[host] = tokens
        return result

def matrix_integrity(c, block=2048):
    rows, zero_indices = [], {}
    for name in c.exports:
        zero, invalid, not_unit, count = [], 0, 0, 0
        for i, x in c.blocks(name, block):
            norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel()) if sparse.issparse(x) else np.linalg.norm(x, axis=1)
            invalid += int((~np.isfinite(x.data if sparse.issparse(x) else x)).sum()); zero.extend((i + np.flatnonzero(norms < 1e-8)).tolist())
            not_unit += int((abs(norms - 1) > .03).sum()); count += x.shape[0]
        rows.append(dict(view=name, rows=count, dims=c.exports[name]['dim'], zero_rows=len(zero), nonfinite=invalid, not_unit=not_unit)); zero_indices[name] = np.asarray(zero, dtype=int)
    table = pd.DataFrame(rows); table.to_csv(c.out/'matrix_integrity.csv', index=False)
    if int(table.nonfinite.sum()) or (table.rows != len(c.hosts)).any(): raise RuntimeError('Invalid source features')
    return table, zero_indices

def exact_quality(c, zero_indices=None, min_words=30):
    """Exact = identical SET of all saved page hashes; shared one page is not exact."""
    wal = c.db.with_name(c.db.name+'-wal')
    key = dict(version='4', manifest=digest(c.hosts), min_words=min_words, sqlite_bytes=c.db.stat().st_size,
               sqlite_mtime=c.db.stat().st_mtime_ns,
               wal_signature=(wal.stat().st_size, wal.stat().st_mtime_ns) if wal.exists() else None)
    path, meta = c.out/'quality_flags.csv', c.out/'quality_meta.json'
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == key:
        qc = pd.read_csv(path); assert qc.host.tolist() == c.hosts
        return qc
    groups, pages, shared, previous, hashes = defaultdict(list), {}, Counter(), None, []
    with _sqlite(c.db) as con:
        for host, h in con.execute('SELECT host,text_hash FROM pages ORDER BY host,text_hash'):
            if previous is not None and host != previous:
                group = tuple(sorted(set(hashes))); groups[digest(group)].append(previous); shared.update(group); pages[previous] = group; hashes = []
            previous = host; hashes.append(h)
        if previous is not None:
            group = tuple(sorted(set(hashes))); groups[digest(group)].append(previous); shared.update(group); pages[previous] = group
    words = c.manifest.set_index('host').words.to_dict(); count_pages = c.manifest.set_index('host').pages.to_dict(); gid, representative, group_size = {}, {}, {}
    for signature, members in groups.items():
        keep = min(members, key=lambda h: (-float(words.get(h, 0)), -float(count_pages.get(h, 0)), h))
        for h in members: gid[h], representative[h], group_size[h] = signature, keep, len(members)
    qc = c.manifest[['host', 'split']].copy(); qc['words'], qc['pages'] = c.manifest.words, c.manifest.pages
    qc['exact_group'] = [gid.get(h, f'unseen-{h}') for h in c.hosts]; qc['canonical_host'] = [representative.get(h, h) for h in c.hosts]
    qc['group_size'] = [group_size.get(h, 1) for h in c.hosts]; qc['exact_duplicate'] = qc.host != qc.canonical_host
    qc['shared_any_page'] = [any(shared[x] > 1 for x in pages.get(h, [])) for h in c.hosts]; qc['short_text'], qc['tfidf_zero'] = qc.words < min_words, False
    if zero_indices is not None: qc.loc[zero_indices.get('TF-IDF', []), 'tfidf_zero'] = True
    qc.to_csv(path, index=False); write_json(meta, key)
    return qc

def cross_split_duplicate_report(qc, column='exact_group'):
    g = qc.groupby(column).agg(sites=('host', 'size'), n_splits=('split', 'nunique'),
                               splits=('split', lambda x: ','.join(sorted(set(x)))))
    return g[(g.sites > 1) & (g.n_splits > 1)].reset_index().sort_values('sites', ascending=False)

def text_shingles(tokens, n=5):
    hashes = [zlib.crc32(t.encode()) for t in tokens]; result = set()
    for i in range(max(0, len(hashes)-n+1)):
        h = 2166136261
        for t in hashes[i:i+n]: h = ((h ^ t)*16777619) & 0xffffffff
        result.add(h)
    return result

def minhash32(shingles, aa, bb):
    if not shingles: return np.full(len(aa), np.uint32(0xffffffff), dtype=np.uint32)
    x = np.fromiter(shingles, dtype=np.uint64)
    return ((aa[:, None]*x[None, :] + bb[:, None]) % np.uint64(4294967291)).min(axis=1).astype(np.uint32)

def near_signatures(c, rebuild=False, num_perm=32, text_words=900):
    """Checkpointed full-corpus sketches: 5-token shingles, 32 deterministic hashes."""
    path, done = c.out/'minhash32.npy', c.out/'minhash_progress.json'; wal = c.db.with_name(c.db.name+'-wal')
    key = dict(version='5', manifest=digest(c.hosts), num_perm=num_perm, words=text_words,
               shingle=5, pages=2, sqlite_bytes=c.db.stat().st_size,
               sqlite_mtime=c.db.stat().st_mtime_ns,
               wal_signature=(wal.stat().st_size, wal.stat().st_mtime_ns) if wal.exists() else None)
    if path.exists() and done.exists():
        progress = json.loads(done.read_text())
        if progress['key'] != key: raise RuntimeError('MinHash cache was built with different settings')
        if progress['rows'] == len(c.hosts) and not rebuild: return np.load(path, mmap_mode='r'), key
    else:
        progress = {'key': key, 'rows': 0}; x = np.lib.format.open_memmap(path, 'w+', np.uint32, shape=(len(c.hosts), num_perm)); x.flush(); del x; write_json(done, progress)
    sig = np.lib.format.open_memmap(path, 'r+'); rng = np.random.default_rng(SEED); aa = rng.integers(1, 4294967290, size=num_perm, dtype=np.uint64)
    bb = rng.integers(0, 4294967290, size=num_perm, dtype=np.uint64)
    for i in range(progress['rows'], len(c.hosts), 128):
        text = c.page_sample(c.hosts[i:i+128], words=text_words)
        for j, host in enumerate(c.hosts[i:i+128]): sig[i+j] = minhash32(text_shingles(text[host]), aa, bb)
        sig.flush(); write_json(done, {'key': key, 'rows': i+len(text)})
        if i % (128*80) == 0: print('MinHash', i+len(text), '/', len(c.hosts), flush=True)
    return np.load(path, mmap_mode='r'), key

def near_pairs(c, sig, min_jaccard=.80, max_bucket=150, max_candidates=200000, max_verify=50000):
    """Approximate 8x4 LSH proposal; exact text Jaccard verification; recall not guaranteed."""
    output, stats = c.out/'near_pairs.csv', c.out/'near_search_meta.json'
    key = dict(version='3', sig_progress=json.loads((c.out/'minhash_progress.json').read_text())['key'],
               min_jaccard=min_jaccard, max_bucket=max_bucket, max_candidates=max_candidates, max_verify=max_verify)
    if output.exists() and stats.exists() and json.loads(stats.read_text()).get('key') == key:
        return pd.read_csv(output)
    buckets = defaultdict(list)
    for i, row in enumerate(sig):
        if np.all(row == np.uint32(0xffffffff)): continue
        for b in range(8): buckets[(b, row[b*4:(b+1)*4].tobytes())].append(i)
    candidates, capped, overfull = set(), 0, 0
    for members in buckets.values():
        if len(members) > max_bucket: overfull += 1; continue
        for i, j in combinations(members, 2):
            if len(candidates) >= max_candidates: capped += 1; break
            if np.mean(sig[i] == sig[j]) >= .60: candidates.add((min(i, j), max(i, j)))
    ordered = sorted(candidates, key=lambda p: float(np.mean(sig[p[0]] == sig[p[1]])), reverse=True)[:max_verify]
    @lru_cache(maxsize=2000)
    def shingles_at(i): return text_shingles(c.page_sample([c.hosts[int(i)]], words=900)[c.hosts[int(i)]])
    records = []
    for i, j in ordered:
        a, b = shingles_at(i), shingles_at(j); jaccard = len(a & b)/len(a | b) if a and b else 0.
        if jaccard >= min_jaccard:
            records.append(dict(i=i, j=j, host_a=c.hosts[i], host_b=c.hosts[j], jaccard=jaccard,
                                minhash_agreement=float(np.mean(sig[i] == sig[j]))))
    df = pd.DataFrame(records, columns=['i', 'j', 'host_a', 'host_b', 'jaccard', 'minhash_agreement']); df.to_csv(output, index=False)
    write_json(stats, dict(key=key, buckets=len(buckets), overfull_buckets=overfull,
                           candidate_cap_reached=bool(capped), candidates_verified=len(ordered),
                           accepted_pairs=len(df), approximate_candidate_search=True,
                           note='High-precision candidates; cannot claim exhaustive recall when caps apply'))
    return df

def near_groups(c, qc, pairs, threshold=.90):
    """Union-find on verified text pairs; chain linkage need not imply pairwise similarity."""
    n = len(c.hosts); parent = np.arange(n); size = np.ones(n, dtype=int)
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for p in pairs.itertuples():
        if p.jaccard < threshold: continue
        i, j = find(int(p.i)), find(int(p.j))
        if i != j:
            if size[i] < size[j]: i, j = j, i
            parent[j] = i; size[i] += size[j]
    groups = defaultdict(list)
    for i in range(n): groups[find(i)].append(i)
    duplicate = np.zeros(n, bool); representative = np.arange(n)
    for group in groups.values():
        if len(group) < 2: continue
        keep = min(group, key=lambda i: (-int(qc.iloc[i].words), -int(qc.iloc[i].pages), c.hosts[i]))
        for i in group: representative[i], duplicate[i] = keep, i != keep
    return duplicate, representative

def embedding_diagnostics(c, ix, n_pair=30000, knn_k=10):
    rng = np.random.default_rng(SEED+77); rows, samples = [], {}
    for name in c.exports:
        X = normalize(c.read(name, ix)); n = X.shape[0]; I, J = rng.integers(0, n, size=(2, n_pair)); J[I == J] = (J[I == J]+1) % n
        cos = np.asarray(X[I].multiply(X[J]).sum(axis=1)).ravel() if sparse.issparse(X) else np.einsum('ij,ij->i', X[I], X[J])
        d, nn = NearestNeighbors(n_neighbors=min(knn_k+1, n), metric='cosine', n_jobs=-1).fit(X).kneighbors(X); nearest = 1-d[:, 1]; freq = np.bincount(nn[:, 1:].ravel(), minlength=n)
        rows.append(dict(view=name, random_median=float(np.median(cos)), random_p05=float(np.quantile(cos, .05)),
                         random_p95=float(np.quantile(cos, .95)), nearest_median=float(np.median(nearest)),
                         hub_top_1pct=float(np.sort(freq)[-max(1, n//100):].sum()/max(1, freq.sum()))))
        samples[name] = dict(random=cos, nearest=nearest, hub=freq)
    report = pd.DataFrame(rows); report.to_csv(c.out/'geometry.csv', index=False)
    return report, samples

def feature_correlations(c, ix, count=20):
    result = {}
    for name in c.exports:
        X = c.read(name, ix)
        if name == 'TF-IDF':
            freq = np.asarray((X > 0).sum(axis=0)).ravel(); usable = np.where((freq >= max(5, int(.02*len(ix)))) & (freq <= .8*len(ix)))[0]
            chosen = usable[np.argsort(freq[usable])[::-1][:count]]; A = (X[:, chosen] > 0).astype(np.float32).toarray(); labels = [f'term {int(i)}' for i in chosen]
            try:
                names = joblib.load(c.rep/'tfidf/models.joblib')['word'].get_feature_names_out(); labels = [str(names[i])[:22] if i < len(names) else f'term {i}' for i in chosen]
            except Exception: pass
        else:
            chosen = np.argsort(np.var(X, axis=0))[-count:][::-1]; A = np.asarray(X[:, chosen], dtype=np.float32); labels = [f'd{int(i)}' for i in chosen]
        result[name] = np.nan_to_num(np.corrcoef(A, rowvar=False), nan=0), labels
    return result

def variance_models(c, fit_ix, svd_rank=512, dense_full=True):
    """Full PCA on dense views for exact k85; bounded sparse TF-IDF SVD."""
    folder = c.out/'variance'; folder.mkdir(exist_ok=True)
    fit_key = digest(dict(indices=np.asarray(fit_ix, dtype=int).tolist(),
                          export_keys={k:v['info'].get('key', 'release') for k,v in c.exports.items()}))
    rows, models = [], {}
    for name in c.exports:
        path = folder/f'{name.lower().replace("-", "_")}_rank{svd_rank}_{fit_key}.joblib'
        if path.exists(): est = joblib.load(path)
        else:
            X = c.read(name, fit_ix)
            if name == 'TF-IDF':
                est = TruncatedSVD(n_components=min(svd_rank, X.shape[0]-2, X.shape[1]-1), n_iter=5, random_state=SEED).fit(X)
            else:
                rank = min(X.shape)-1
                est = PCA(n_components=rank if dense_full else min(svd_rank, rank),
                          svd_solver='full' if dense_full else 'randomized', random_state=SEED).fit(X)
            joblib.dump(est, path, compress=2)
        models[name] = est
        for i, v in enumerate(np.cumsum(est.explained_variance_ratio_)):
            rows.append(dict(view=name, k=i+1, cumulative=float(v)))
    table = pd.DataFrame(rows); table.to_csv(c.out/'explained_variance.csv', index=False)
    return table, models

def variants(c, fit_ix, tune_ix, variance_models_, ranks=(64, 128, 256)):
    """Train-only feature ablations; same fitting and tuning rows for every view."""
    parts = {name: {'fit': c.read(name, fit_ix), 'tune': c.read(name, tune_ix)} for name in c.exports}; views, specs = {}, {}
    for name, pair in parts.items():
        views[name+'/original'] = {k: normalize(x) for k,x in pair.items()}; specs[name+'/original'] = {'kind': 'original'}; fit = pair['fit']
        if name == 'TF-IDF':
            freq = np.asarray((fit > 0).sum(axis=0)).ravel()/max(1, fit.shape[0])
            for low, high in [(0., .40), (.003, .80)]:
                keep = np.flatnonzero((freq >= low) & (freq <= high))
                if len(keep) < 50: continue
                key = f'TF-IDF/df_{low:g}_{high:g}'; views[key] = {k: normalize(x[:, keep]) for k,x in pair.items()}; specs[key] = dict(kind='df', low=low, high=high, features=len(keep))
            var = mean_variance_axis(fit, axis=0)[1]; keep = np.sort(np.argsort(-var, kind='stable')[:max(50, fit.shape[1]//2)])
            views['TF-IDF/variance_top50pct'] = {k: normalize(x[:, keep]) for k,x in pair.items()}; specs['TF-IDF/variance_top50pct'] = dict(kind='var', fraction=.50, features=len(keep))
        est = variance_models_[name]; projected = {k: est.transform(x) for k,x in pair.items()}
        if name != 'TF-IDF':
            center = fit.mean(axis=0); key = name+'/centered'; views[key] = {k: normalize(x-center) for k,x in pair.items()}; specs[key] = dict(kind='center')
        cum = np.cumsum(est.explained_variance_ratio_); reached = np.flatnonzero(cum >= .85); dims = set(ranks) | ({int(reached[0]+1)} if len(reached) else set())
        for d in sorted(dims):
            if d > projected['fit'].shape[1]: continue
            key = f'{name}/{"SVD" if name=="TF-IDF" else "PCA"}{d}'; views[key] = {k: normalize(x[:, :d]) for k,x in projected.items()}
            specs[key] = dict(kind='svd' if name=='TF-IDF' else 'pca', dim=d, explained_variance=float(cum[d-1]))
    return views, specs

def neighborhood_preservation(original, transformed, k=10, cap=700):
    n = min(original.shape[0], cap)
    def neighbors(x):
        return NearestNeighbors(n_neighbors=min(k+1, x.shape[0]), metric='cosine').fit(x).kneighbors(x, return_distance=False)[:, 1:]
    A, B = neighbors(original[:n]), neighbors(transformed[:n])
    return float(np.mean([len(set(a) & set(b))/len(a) for a,b in zip(A, B)]))

def outlier_scores(X, hosts, k=15, contam=.02):
    """Independent kNN / LOF / Isolation Forest rankings, not automatic exclusions."""
    if sparse.issparse(X):
        X = normalize(TruncatedSVD(n_components=min(64, min(X.shape)-2), random_state=SEED).fit_transform(X))
    else: X = np.asarray(X, dtype=np.float32)
    n = len(X); d = NearestNeighbors(n_neighbors=min(k+1,n), metric='euclidean').fit(X).kneighbors(X)[0][:,1:].mean(axis=1)
    lof = LocalOutlierFactor(n_neighbors=min(k,n-1), metric='euclidean').fit(X); forest = IsolationForest(n_estimators=150, max_samples=min(512,n), random_state=SEED, n_jobs=-1).fit(X)
    df = pd.DataFrame(dict(host=hosts, knn=d, lof=-lof.negative_outlier_factor_, isolation=-forest.score_samples(X)))
    for key in ('knn','lof','isolation'): df[key+'_pct'] = df[key].rank(pct=True)
    for q in (1,3):
        df[f'consensus_{q}pct'] = (df[['knn_pct','lof_pct','isolation_pct']] >= 1-q/100).sum(axis=1) >= 2
    return df

def _predict_model(algorithm, k, seed, threshold=None):
    if algorithm == 'KMeans':
        return MiniBatchKMeans(n_clusters=int(k), n_init=3, max_iter=150, batch_size=512,
                               reassignment_ratio=.005, random_state=seed)
    return Birch(n_clusters=int(k), threshold=float(threshold))

def birch_thresholds(X):
    distances = NearestNeighbors(n_neighbors=min(11,len(X)), metric='euclidean').fit(X).kneighbors(X)[0][:,-1]
    return [float(t) for t in np.unique(np.quantile(distances, [.20,.40,.60]))]

def screen_variant(Xtr, Xte, k, algorithm='KMeans', threshold=None, repeats=4, frac=.80, eval_cap=350):
    """Matched tuning rows, predeclared seeds and common k-grid."""
    n = Xte.shape[0]; rng = np.random.default_rng(SEED+173); ev = np.sort(rng.choice(n, min(n,eval_cap), replace=False))
    predictions, silhouettes, realized, largest, elapsed = [], [], [], [], []
    for t in range(repeats):
        inds = np.random.default_rng(SEED+t*101).choice(Xtr.shape[0], max(k+3, int(frac*Xtr.shape[0])), replace=False)
        model = _predict_model(algorithm, k, SEED+t*103, threshold); start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); model.fit(Xtr[inds])
        pred = model.predict(Xte); counts = np.unique(pred, return_counts=True)[1]
        predictions.append(pred); elapsed.append(time.perf_counter()-start); realized.append(len(counts)); largest.append(counts.max()/n); labels = pred[ev]
        silhouettes.append(float(silhouette_score(Xte[ev], labels, metric='cosine'))
                           if 1 < len(np.unique(labels)) < len(labels) else np.nan)
    ari = [adjusted_rand_score(a,b) for a,b in combinations(predictions, 2)]
    return dict(stability=float(np.median(ari)),
                silhouette=float(np.nanmedian(silhouettes)) if np.isfinite(silhouettes).any() else np.nan,
                realized=float(np.median(realized)), largest=float(np.median(largest)),
                seconds=float(np.sum(elapsed)), k=int(k), algorithm=algorithm, threshold=threshold, repeats=repeats)

def scan_grid(c, variants_, specs, config, use_cache=True):
    path, meta = c.out/'preprocessing_grid.csv', c.out/'grid_config.json'
    cfg = dict(config, specs=specs, manuscript_digest=c.meta['manifest_host_digest'],
               source_keys={k:v['info'].get('key','release') for k,v in c.exports.items()})
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise RuntimeError('Cached grid uses different settings: archive preprocessing_grid.csv before rerunning')
    write_json(meta,cfg); rows = pd.read_csv(path).to_dict('records') if path.exists() else []; done = {r['run_id'] for r in rows if 'run_id' in r}
    for name, pair in variants_.items():
        family = name.split('/')[0]; preservation = neighborhood_preservation(variants_[family+'/original']['tune'], pair['tune']); options = [('KMeans', None)]
        if not sparse.issparse(pair['fit']):
            options += [('BIRCH',th) for th in birch_thresholds(pair['fit'])]
        for algorithm,th in options:
            for k in config['ks']:
                run_id = digest([name,algorithm,int(k),None if th is None else round(float(th),8)])
                if run_id in done: continue
                try:
                    r = screen_variant(pair['fit'],pair['tune'],k,algorithm,th,repeats=config['repeats'])
                    rows.append(dict(run_id=run_id,view=name,family=family,preservation=preservation,**r,error=''))
                except (ValueError,MemoryError) as err:
                    rows.append(dict(run_id=run_id,view=name,family=family,algorithm=algorithm,k=k,
                                     threshold=th,error=str(err)))
                pd.DataFrame(rows).to_csv(path,index=False); done.add(run_id)
        print('Screened',name,flush=True)
    return pd.DataFrame(rows)

def choose_features(grid, min_realization=.75, max_largest=.50, min_preservation=.50):
    """Choose within family; never rank silhouettes across different embedding spaces."""
    g = grid[(grid.algorithm=='KMeans') & grid.stability.notna() & grid.silhouette.notna()].copy()
    g['feasible'] = (g.realized >= min_realization*g.k) & (g.largest <= max_largest); g['preserved'] = g.preservation >= min_preservation; chosen = []
    for family, frame in g.groupby('family'):
        f = frame[frame.feasible & frame.preserved]; fallback = f.empty
        if f.empty: f = frame[frame.feasible]
        if f.empty: f = frame
        f = f[f.silhouette >= f.silhouette.median()].sort_values(
            ['stability','silhouette','largest','seconds'], ascending=[False,False,True,True])
        row = f.iloc[0].to_dict(); row['fallback'] = fallback; chosen.append(row)
    return pd.DataFrame(chosen)

def cluster_overlap(X, labels, hosts, group, out_dir):
    """Centroid proximity and runner-up margins for provisional clusters."""
    labels = np.asarray(labels); unique = np.unique(labels)
    if len(unique) < 2: return pd.DataFrame(), pd.DataFrame()
    centers = np.vstack([np.asarray(X[labels==j].mean(axis=0)).ravel() for j in unique]); C = normalize(centers); sim = normalize(X) @ C.T
    if sparse.issparse(sim): sim = sim.toarray()
    sim = np.asarray(sim); assigned = np.searchsorted(unique,labels)
    own = sim[np.arange(len(labels)),assigned]; other = sim.copy(); other[np.arange(len(labels)),assigned] = -np.inf
    alternative = other.argmax(axis=1); alt_cos = other[np.arange(len(labels)),alternative]
    boundaries = pd.DataFrame(dict(host=hosts, family=group, cluster=labels,
        best=labels, runner_up=unique[alternative], margin=own-alt_cos,
        best_cosine=own, cosine_disagreement=own<alt_cos))
    overlap = pd.DataFrame(C@C.T, index=unique, columns=unique); overlap.to_csv(out_dir/f'{group.lower()}_centroid_overlap.csv')
    boundaries.to_csv(out_dir/f'{group.lower()}_margins.csv', index=False)
    return overlap, boundaries

def _fit_transform(spec, raw, *, solver='randomized'):
    """One shared transform definition for screening sensitivity and full export."""
    kind = spec['kind']
    if kind == 'svd': return TruncatedSVD(n_components=min(spec['dim'],min(raw.shape)-2),random_state=SEED).fit(raw)
    if kind == 'pca':
        return PCA(n_components=min(spec['dim'],min(raw.shape)-1),svd_solver=solver,random_state=SEED).fit(raw)
    if kind == 'center': return np.asarray(raw.mean(axis=0),dtype=np.float32)
    if kind == 'df':
        freq = np.asarray((raw>0).sum(axis=0)).ravel()/len(raw)
        return np.flatnonzero((freq>=spec['low']) & (freq<=spec['high']))
    if kind == 'var':
        variance = mean_variance_axis(raw,axis=0)[1]
        return np.sort(np.argsort(-variance,kind='stable')[:max(50,int(spec['fraction']*raw.shape[1]))])
    if kind == 'original': return None
    raise ValueError(f'Unsupported transform {kind}')

def _apply_transform(spec, model, raw):
    kind = spec['kind']
    if kind == 'center': z = raw-model
    elif kind in ('df','var'): z = raw[:,model]
    elif kind in ('svd','pca'): z = model.transform(raw)
    else: z = raw
    return normalize(z)

def refit_transform(name, spec, raw_train, raw_test):
    model = _fit_transform(spec, raw_train)
    return _apply_transform(spec,model,raw_train),_apply_transform(spec,model,raw_test),model

def sensitivity(c, decisions, specs, variants_, fit_ix, tune_ix, quality, near_drop_masks, outliers):
    """Refit feature models and clusters; paired evaluation uses identical kept tuning rows.
    'all' with 0% outliers is an exact no-change control (ARI=1, delta=0).
    """
    loc = quality.set_index('host').loc[c.hosts]; valid = ~loc.tfidf_zero.to_numpy(dtype=bool); exact = ~loc.exact_duplicate.to_numpy(dtype=bool)
    policies = {'all':np.ones(len(c.hosts),bool), 'valid':valid,'exact':valid&exact,
                'short_text':valid&exact&~loc.short_text.to_numpy(dtype=bool)}
    for t, flags in near_drop_masks.items(): policies[f'near_{t:.2f}'] = valid&exact&~np.asarray(flags,dtype=bool)
    results = []
    for r in decisions.itertuples():
        family, spec = r.family, specs[r.view]; rawfit, rawtune = c.read(family,fit_ix), c.read(family,tune_ix); basefit, basetune, _ = refit_transform(family,spec,rawfit,rawtune)
        base = _predict_model('KMeans',int(r.k),SEED).fit(basefit).predict(basetune)
        for policy, mask in policies.items():
            fit_mask, eval_mask = mask[fit_ix], mask[tune_ix]
            if fit_mask.sum() < int(r.k)+20 or eval_mask.sum() < 80: continue
            for fraction in (0,.01,.03):
                out_mask = np.ones(len(fit_ix),bool)
                if fraction:
                    frame = outliers[family].set_index('host').reindex([c.hosts[i] for i in fit_ix])
                    bad = (frame[['knn_pct','lof_pct','isolation_pct']] >= 1-fraction).sum(axis=1) >= 2; out_mask = ~bad.fillna(False).to_numpy()
                use = fit_mask & out_mask
                if use.sum() < int(r.k)+20: continue
                no_change = policy == 'all' and fraction == 0
                if no_change:
                    # Exactly the model/transform already used as the control; only
                    # alternative seeds are newly fitted to measure repeatability.
                    Xtr,Xev = basefit,basetune
                    labels = [base] + [_predict_model('KMeans',int(r.k),seed).fit(Xtr).predict(Xev)
                                       for seed in (SEED+101,SEED+202)]
                else:
                    Xtr,Xev,_ = refit_transform(family,spec,rawfit[use],rawtune[eval_mask])
                    labels = [_predict_model('KMeans',int(r.k),seed).fit(Xtr).predict(Xev)
                              for seed in (SEED,SEED+101,SEED+202)]
                y, control = labels[0], base[eval_mask]; counts = np.unique(y,return_counts=True)[1]
                def sil(x,z):
                    return float(silhouette_score(x,z,metric='cosine')) if 1<len(np.unique(z))<len(z) else np.nan
                baseline_s = sil(basetune[eval_mask],control); score = sil(Xev,y)
                results.append(dict(family=family,view=r.view,policy=policy,outlier_frac=fraction,
                   fit_n=int(use.sum()),eval_n=int(eval_mask.sum()),realized=len(counts),
                   largest=float(counts.max()/len(y)),silhouette=score,baseline_silhouette=baseline_s,
                   delta_silhouette=score-baseline_s,assignment_ari=adjusted_rand_score(control,y),
                   stability=adjusted_rand_score(labels[0],labels[1])))
    table = pd.DataFrame(results); table.to_csv(c.out/'sensitivity.csv',index=False)
    return table

def export_processed(c, selection, specs, mask, fit_hosts, *, chunk=1024, dtype='float32'):
    """Resume-safe, manifest-ordered export; original representations never overwritten."""
    out = c.out/'final'; out.mkdir(exist_ok=True); mask = np.asarray(mask,dtype=bool); kept = np.asarray(c.hosts)[mask]
    contract = dict(source_manifest_digest=c.meta['manifest_host_digest'],source_n=len(c.hosts),
       retained_n=len(kept),retained_digest=digest(kept.tolist()),
       source_export_keys={k:v['info'].get('key','release') for k,v in c.exports.items()},
       selection=selection,selected_specs={fam:specs[view] for fam,view in selection.items()},
       dtype=dtype,chunk=chunk,fit_hosts_digest=digest(fit_hosts),version=2)
    contract_file = out/'contract.json'
    if contract_file.exists() and json.loads(contract_file.read_text()) != contract:
        raise RuntimeError('Existing final/ export has a different contract; choose another folder')
    if not contract_file.exists() and any((out/f.lower().replace('-','_')).exists() for f in selection):
        raise RuntimeError('Pre-existing output with no contract; refusing unsafe reuse')
    pd.DataFrame(dict(source_row=np.flatnonzero(mask),host=kept,
                      processed_row=np.arange(len(kept)))).to_csv(out/'row_mapping.csv',index=False)
    c.manifest.loc[mask].to_csv(out/'retained_manifest.csv',index=False); write_json(contract_file,contract); keep_ix = np.flatnonzero(mask); train_ix = c.indices(fit_hosts)
    for family, view in selection.items():
        spec = specs[view]; kind = spec['kind']; folder = out/family.lower().replace('-','_'); folder.mkdir(exist_ok=True)
        model_file, progress_file = folder/'transform.joblib', folder/'progress.json'
        if model_file.exists(): model = joblib.load(model_file)
        else:
            model = _fit_transform(spec,c.read(family,train_ix[mask[train_ix]])); joblib.dump(model,model_file,compress=2)
        dim = len(model) if kind in ('df','var') else spec['dim'] if kind in ('svd','pca') else c.exports[family]['dim']
        sparse_output = family == 'TF-IDF' and kind in ('df','var','original'); fmt = 'csr-shards' if sparse_output else 'npy-float'
        key = digest(dict(contract=contract,view=view,dim=dim,format=fmt)); done = 0
        if progress_file.exists():
            progress = json.loads(progress_file.read_text())
            if progress['key'] != key: raise RuntimeError('Incompatible checkpoint '+str(progress_file))
            done = int(progress['rows'])
        if sparse_output:
            for i in range(0,done,chunk):
                if not (folder/f'shard_{i//chunk:05d}.npz').exists(): raise RuntimeError('Missing completed sparse shard')
        else:
            file = folder/'vectors.npy'
            if file.exists():
                if not progress_file.exists(): raise RuntimeError('Array exists with no checkpoint: '+str(file))
                arr = np.lib.format.open_memmap(file,'r+'); assert arr.shape == (len(keep_ix),dim)
            else: arr = np.lib.format.open_memmap(file,'w+',dtype=np.dtype(dtype),shape=(len(keep_ix),dim))
        for i in range(done,len(keep_ix),chunk):
            z = _apply_transform(spec,model,c.read(family,keep_ix[i:i+chunk]))
            if sparse_output:
                z = z.tocsr()
                if not np.isfinite(z.data).all(): raise RuntimeError(f'{family}: nonfinite sparse output')
                temp, target = folder/f'shard_{i//chunk:05d}.tmp.npz',folder/f'shard_{i//chunk:05d}.npz'; sparse.save_npz(temp,z,compressed=True); temp.replace(target)
            else:
                z = np.asarray(z,dtype=dtype)
                if not np.isfinite(z).all(): raise RuntimeError(f'{family}: nonfinite output')
                arr[i:i+len(z)] = z; arr.flush()
            write_json(progress_file,dict(key=key,rows=i+len(z),total=len(keep_ix),dim=dim,
                                          format=fmt,chunk=chunk,view=view))
            if (i//chunk)%30 == 0: print('Export',family,i+len(z),'/',len(keep_ix),flush=True)
        if not sparse_output: del arr
    write_json(out/'COMPLETE.json',dict(contract=contract,finished=True))
    return out

def placeholder_scan(c):
    """Heuristic flag from saved first page; never automatic removal."""
    path, meta = c.out/'placeholder_flags.csv',c.out/'placeholder_meta.json'; wal = c.db.with_name(c.db.name+'-wal')
    key = dict(version=1,manifest=digest(c.hosts),sqlite_size=c.db.stat().st_size,
               sqlite_mtime_ns=c.db.stat().st_mtime_ns,
               wal_signature=(wal.stat().st_size,wal.stat().st_mtime_ns) if wal.exists() else None)
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == key: return pd.read_csv(path)
    result, previous = {}, None
    with _sqlite(c.db) as con:
        for host,title,payload in con.execute('SELECT host,title,payload FROM pages ORDER BY host,is_home DESC,words DESC,url'):
            if host == previous: continue
            previous = host
            try: hit = bool(PLACEHOLDER.search((title or '')+' '+zlib.decompress(payload).decode('utf-8')[:3000]))
            except Exception: hit = False
            result[host] = dict(host=host,placeholder_flag=hit,title=(title or '')[:120])
    df = pd.DataFrame([result.get(h,dict(host=h,placeholder_flag=False,title='')) for h in c.hosts]); df.to_csv(path,index=False); write_json(meta,key)
    return df

def text_examples(c, hosts, max_chars=250):
    samples = c.page_sample(list(hosts),pages=1,words=100)
    return pd.DataFrame([dict(host=h,saved_excerpt=' '.join(samples.get(h,[]))[:max_chars]) for h in hosts])

def cluster_terms(c, eval_ix, labels, min_sites=3, take=8):
    """Distinctive original TF-IDF term PRESENCE (lift over shared evaluation pool)."""
    X = c.read('TF-IDF',eval_ix); frequencies = np.asarray((X>0).sum(axis=0)).ravel()
    common = set('και του της των στη στην απο από για τους τουσ μια τις ενα ειναι είναι with the and this that for from you your our στο'.split())
    try: names = joblib.load(c.rep/'tfidf/models.joblib')['word'].get_feature_names_out()
    except Exception: names = None
    results = []
    for cluster in sorted(set(labels)):
        subset = labels==cluster; counts = np.asarray((X[subset]>0).sum(axis=0)).ravel(); lift = np.log2(((counts+1)/(subset.sum()+2))/((frequencies+1)/(len(labels)+2)))
        ok = np.flatnonzero((counts>=min_sites) & (frequencies<len(labels)*.7) & (lift>0))
        if names is not None:
            ok = np.asarray([i for i in ok if i<len(names) and str(names[i]).casefold() not in common and len(str(names[i]))>=3],dtype=int)
        ranked = ok[np.argsort(-(lift[ok]*np.sqrt(counts[ok])))]; terms = [str(names[i]) if names is not None and i<len(names) else str(i) for i in ranked[:take]]
        results.append(dict(cluster=int(cluster),sites=int(subset.sum()),terms=', '.join(terms)))
    return pd.DataFrame(results)

def verify_processed(c):
    """Verify every full exported row and preserve downstream row alignment."""
    folder = c.out/'final'; contract_file = folder/'contract.json'
    if not contract_file.exists(): raise FileNotFoundError('Final export contract missing')
    contract = json.loads(contract_file.read_text()); assert contract['source_manifest_digest'] == c.meta['manifest_host_digest']
    kept = pd.read_csv(folder/'retained_manifest.csv'); mapping = pd.read_csv(folder/'row_mapping.csv'); assert kept.host.tolist() == mapping.host.tolist()
    assert digest(mapping.host.tolist()) == contract['retained_digest']
    assert kept.host.tolist() == np.asarray(c.hosts)[mapping.source_row.to_numpy()].tolist()
    results = []
    for family, view in contract['selection'].items():
        root = folder/family.lower().replace('-','_'); p = json.loads((root/'progress.json').read_text()); assert p['rows'] == p['total'] == len(kept)
        if p['format'] == 'csr-shards':
            blocks = (sparse.load_npz(root/f'shard_{i:05d}.npz') for i in range(math.ceil(len(kept)/p['chunk'])))
        else:
            arr = np.load(root/'vectors.npy',mmap_mode='r'); assert arr.shape == (len(kept),p['dim']); blocks = (arr[i:i+2048] for i in range(0,len(arr),2048))
        bad = zero = nonunit = seen = 0
        for x in blocks:
            assert x.shape[1] == p['dim']
            values = np.asarray(x.data) if sparse.issparse(x) else np.asarray(x,dtype=np.float32)
            norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel()) if sparse.issparse(x) else np.linalg.norm(values,axis=1)
            bad += int((~np.isfinite(values)).sum()); zero += int((norm<1e-8).sum()); nonunit += int((abs(norm-1)>.035).sum()); seen += x.shape[0]
        results.append(dict(view=family,rows=seen,features=p['dim'],zero=zero,nonfinite=bad,
                            nonunit=nonunit,format=p['format'],source=view))
    table = pd.DataFrame(results); table.to_csv(folder/'verification.csv',index=False)
    if (table.nonfinite!=0).any() or (table.rows!=len(kept)).any() or (table.zero!=0).any() or (table.nonunit!=0).any():
        raise AssertionError('Processed output validation failed')
    return table

def transform_heldout(family, spec, original_fit, original_heldout, variance_estimator):
    """Keep the same PCA/SVD coordinate basis used to build the screening view."""
    if spec['kind'] in ('svd','pca'):
        return normalize(variance_estimator.transform(original_heldout)[:,:spec['dim']])
    model = _fit_transform(spec,original_fit)
    return _apply_transform(spec,model,original_heldout)

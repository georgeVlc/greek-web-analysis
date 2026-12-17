"""Part B / stage 2: read-only Greek-web corpus -> reproducible representations.

Reads output/partb/{domains,site_text}.sqlite3. Writes only under
output/partb/representations/. No crawling, no Part A database access.

The notebook is the experiment/report; this file holds reusable operations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import blake2b, sha256
from pathlib import Path
import json
import math
import os
import re
import sqlite3
import time
import unicodedata
import zlib

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "output/partb/domains.sqlite3"
TEXT = ROOT / "output/partb/site_text.sqlite3"
OUT = ROOT / "output/partb/representations"
SEED = 3352606
WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


@dataclass(frozen=True)
class Policy:
    mode: str = "novelty"          # home / url / longest / novelty
    pages: int = 4                 # at most this many distinct-content pages
    words: int = 1500             # total site-document word budget, not per page
    home_weight: float = 2.0      # word allocation or vector pooling; never repeat text


def _connect(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Database missing: {path}")
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=40)


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def freeze_manifest(dev=12000, val=4000, annotations=200, seed=SEED, force=False):
    """One fixed, uniform without-replacement draw from ALL text-covered inventory hosts.

    Leaves missing-text domains outside representation cohort, NOT outside coverage denominator.
    Only replaces a previous frozen manifest if force=True.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "manifest.csv"
    meta = OUT / "manifest.json"
    if dest.exists() and not force:
        if not meta.exists():
            raise RuntimeError("An older manifest.csv exists without manifest.json. Back it up before regenerating.")
        old = pd.read_csv(dest)
        details = json.loads(meta.read_text(encoding="utf-8"))
        if details["seed"] != seed or details["requested"] != [dev, val, annotations]:
            raise RuntimeError("Existing manifest has different sampling settings. Delete/force only deliberately.")
        return old
    with _connect(INV) as inv, _connect(TEXT) as page_db:
        inv.execute("ATTACH DATABASE ? AS txt", (str(TEXT.resolve()),))
        raw = inv.execute("""
            SELECT d.host, d.suffix, COUNT(p.url) AS pages, COALESCE(SUM(p.words),0) AS words,
                   COALESCE(SUM(p.is_home),0) AS home_pages,
                   COALESCE(SUM(p.words * p.greek_share),0) AS greek_words,
                   COALESCE(SUM(CASE WHEN p.source='part_a' THEN 1 ELSE 0 END),0) AS part_a_pages
              FROM domains d LEFT JOIN txt.pages p ON p.host=d.host
             GROUP BY d.host ORDER BY d.host
        """).fetchall()
    all_df = pd.DataFrame(raw, columns=["host","suffix","pages","words","home_pages","greek_words","part_a_pages"])
    total = len(all_df)
    covered = all_df[all_df.pages > 0].copy()
    if len(covered) < dev + val + annotations:
        raise ValueError(f"Only {len(covered)} text-covered websites; requested splits total {dev+val+annotations}")
    covered["greek_share"] = (covered.greek_words / covered.words.clip(lower=1)).round(5)
    covered.drop(columns="greek_words", inplace=True)
    covered["rank"] = covered.host.map(lambda h: blake2b(f"{seed}|{h}".encode(), digest_size=12).hexdigest())
    rank = covered.sort_values(["rank", "host"]).index
    covered["split"] = "rest"
    covered.loc[rank[:annotations], "split"] = "annotate"
    covered.loc[rank[annotations:annotations+val], "split"] = "validation"
    covered.loc[rank[annotations+val:annotations+val+dev], "split"] = "development"
    covered.sort_values("host", inplace=True)
    covered.reset_index(drop=True, inplace=True)
    # CSV is small and readable; stable row order is the matrix row order.
    covered.to_csv(dest, index=False)
    info = {"seed": seed, "requested": [dev,val,annotations], "inventory": total,
            "text_domains": len(covered), "missing_text": total-len(covered),
            "manifest_host_digest": _digest(covered.host.to_list()),
            "original_db": str(TEXT), "note": "Annotation split is held out of all tuning."}
    _write_json(meta, info)
    return covered


def get_split(manifest, split="development", n=0):
    part = manifest[manifest.split == split].sort_values("rank")
    return part.host.head(n).tolist() if n else part.host.tolist()


def _words(text):
    return WORD.findall(unicodedata.normalize("NFC", text).casefold())


def read_pages(hosts):
    """Read only requested sites, using bounded IN queries. Returns original order."""
    hosts = list(hosts)
    by_host = {h: [] for h in hosts}
    if not hosts:
        return by_host
    with _connect(TEXT) as con:
        for left in range(0, len(hosts), 200):
            sub = hosts[left:left+200]
            placeholders = ",".join("?" for _ in sub)
            query = ("SELECT host,url,is_home,words,greek_share,text_hash,title,payload "
                     f"FROM pages WHERE host IN ({placeholders}) ORDER BY host,is_home DESC,words DESC,url")
            for h, url, is_home, words, share, digest, title, payload in con.execute(query, sub):
                try:
                    body = zlib.decompress(payload).decode("utf-8")
                except (zlib.error, UnicodeError) as err:
                    raise RuntimeError(f"Corrupt page payload for {h} / {url}") from err
                by_host[h].append({"host":h,"url":url,"home":bool(is_home),"words":int(words),
                                   "share":float(share),"hash":digest,"title":title or "","text":body})
    # Deduplicate exact text WITHIN site; prioritize homepage if same text.
    for h in hosts:
        seen = set()
        unique = []
        for page in by_host[h]:
            if page["hash"] not in seen:
                unique.append(page)
                seen.add(page["hash"])
        by_host[h] = unique
    return by_host


def sample_idf(samples, top=90000):
    """Sample-only page IDF for informative-page selection; never uses human labels."""
    df = Counter()
    n = 0
    for pages in samples.values():
        for page in pages:
            df.update(set(_words(page["text"][:12000])))
            n += 1
    return {t: 1.0 + math.log((n+1)/(f+1)) for t,f in df.most_common(top)}


def choose_pages(pages, policy, idf=None):
    if not pages:
        return []
    if policy.mode not in {"home", "url", "longest", "novelty"}:
        raise ValueError(policy.mode)
    homes = [p for p in pages if p["home"]]
    anchor = homes[0] if homes else max(pages, key=lambda p:p["words"])
    if policy.mode == "home":
        return [anchor]
    rest = [p for p in pages if p is not anchor]
    if policy.mode == "url":
        rest.sort(key=lambda p: p["url"])
    elif policy.mode == "longest":
        rest.sort(key=lambda p: (-p["words"], p["url"]))
    else:
        selected = [anchor]
        known = set(_words(anchor["text"][:12000]))
        while rest and len(selected) < policy.pages:
            def novelty_score(p):
                terms = set(_words(p["text"][:12000]))
                new = terms - known
                # Reward new discriminative terms, not repeated navigation text;
                # sqrt penalizes sheer length, without treating length as valueless.
                return (sum((idf or {}).get(t,1.0) for t in new) /
                        math.sqrt(max(1,len(terms))), p["words"], p["url"])
            chosen = max(rest, key=novelty_score)
            selected.append(chosen)
            known.update(_words(chosen["text"][:12000]))
            rest.remove(chosen)
        return selected
    return [anchor] + rest[:max(0,policy.pages-1)]


def _allocate(capacities, weights, total):
    """Allocate fixed word budget, redistributing spare capacity to other pages."""
    remain = max(0, int(total))
    caps = list(capacities)
    result = [0]*len(caps)
    while remain > 0:
        active = [i for i in range(len(caps)) if caps[i] > result[i]]
        if not active:
            break
        denom = sum(weights[i] for i in active)
        given = 0
        for i in active:
            share = max(1, int(remain * weights[i]/denom))
            take = min(share, caps[i]-result[i], remain-given)
            if take:
                result[i] += take
                given += take
            if given >= remain:
                break
        if given == 0:
            break
        remain -= given
    return result


def document(pages, policy, idf=None):
    selected = choose_pages(pages, policy, idf)
    if not selected:
        return ""
    parts = [p["text"].split() for p in selected]
    weights = [policy.home_weight if i==0 and selected[i]["home"] else 1.0 for i in range(len(parts))]
    quotas = _allocate([len(p) for p in parts], weights, policy.words)
    return "\n\n".join(" ".join(block[:q]) for block,q in zip(parts,quotas) if q)


def hostname_text(host):
    """Optional weak custom view, never treated as a full website description."""
    labels = [x for x in host.lower().split(".") if x not in
              {"www","gr","com","eu","org","net","info","edu","gov","co","ac","cy"}]
    return " ".join(re.sub("[^a-z0-9]+", " ", x) for x in labels[:3])


def word_vectorizer(ngrams=(1,2), accents="unicode", max_features=40000, min_df=2):
    return TfidfVectorizer(ngram_range=ngrams, strip_accents=accents, min_df=min_df,
                           max_df=.97, max_features=max_features, sublinear_tf=True,
                           dtype=np.float32, token_pattern=r"(?u)\b[^\W\d_]{2,}\b")


def make_sparse(train_text, test_text, train_hosts, test_hosts, method, params):
    """Fit on development TRAIN only; apply identical fitted models to held-out docs."""
    word = word_vectorizer(tuple(params.get("ngrams",(1,2))), params.get("accents","unicode"),
                           params.get("word_features",40000), min_df=2)
    wtrain = word.fit_transform(train_text)
    wtest = word.transform(test_text)
    if method == "tfidf":
        return normalize(wtrain), normalize(wtest), {"word":word}
    if method != "custom":
        raise ValueError(method)
    char = TfidfVectorizer(analyzer="char_wb",ngram_range=tuple(params.get("char_ngrams",(3,5))),
                           strip_accents=params.get("accents","unicode"), min_df=2,max_df=.98,
                           max_features=params.get("char_features",50000),
                           sublinear_tf=True,dtype=np.float32)
    ctrain=char.fit_transform(train_text)
    ctest=char.transform(test_text)
    gamma=float(params.get("hostname_weight",0.0))
    beta=float(params.get("char_weight",.3))
    alpha=1.0-beta-gamma
    if min(alpha,beta,gamma) < 0:
        raise ValueError("Custom view weights must be nonnegative and total at most 1")
    models={"word":word,"char":char}
    train_blocks=[wtrain*math.sqrt(alpha),ctrain*math.sqrt(beta)]
    test_blocks=[wtest*math.sqrt(alpha),ctest*math.sqrt(beta)]
    if gamma>0:
        host_model=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),
                                   min_df=2,max_features=6000,dtype=np.float32)
        htrain=host_model.fit_transform([hostname_text(h) for h in train_hosts])
        htest=host_model.transform([hostname_text(h) for h in test_hosts])
        train_blocks.append(htrain*math.sqrt(gamma))
        test_blocks.append(htest*math.sqrt(gamma))
        models["host"]=host_model
    return (normalize(sparse.hstack(train_blocks, format="csr")),
            normalize(sparse.hstack(test_blocks, format="csr")), models)


def probe(train, test, ks=(12,24,40), seed=SEED, silhouette_n=500):
    """Same fixed clustering probe for tuning; NOT the final Step 3 benchmark."""
    rows=[]
    for k in ks:
        if min(train.shape[0],test.shape[0]) <= k:
            continue
        start=time.perf_counter()
        runs=[]
        for s in (seed,seed+1):
            model=MiniBatchKMeans(n_clusters=k,random_state=s,n_init=3,
                                  batch_size=min(512,train.shape[0]),max_iter=100)
            model.fit(train)
            runs.append(model.predict(test))
        y=runs[0]
        unique, counts=np.unique(y,return_counts=True)
        sil=float("nan")
        if 1<len(unique)<len(y):
            sil=float(silhouette_score(test,y,metric="cosine",
                  sample_size=min(silhouette_n,len(y)),random_state=seed))
        stability=float(np.mean([adjusted_rand_score(runs[0],rr) for rr in runs[1:]]))
        biggest=counts.max()/len(y)
        tiny=float(np.mean(counts<max(2,round(.001*len(y)))))
        # Diagnostic only. Do not compare raw scores ACROSS feature spaces.
        utility=(sil if np.isfinite(sil) else -1.) + .1*stability-.2*max(0,biggest-.5)-.02*tiny
        rows.append({"k":k,"silhouette":round(sil,5),"stability_ari":round(stability,5),
                     "largest_cluster":round(biggest,4),"tiny_cluster_fraction":round(tiny,4),
                     "score_within_family":round(float(utility),5),
                     "seconds":round(time.perf_counter()-start,1)})
    return rows


def sparse_search(sample, candidate_policies, method, accents=(None,"unicode"), ks=(12,24)):
    """Fixed trial grid; reuse fitted word/char views across mixing-weight ablations."""
    hosts=sorted(sample)
    ranked=sorted(hosts, key=lambda h:blake2b(f"{SEED}:train:{h}".encode(),digest_size=8).digest())
    ntrain=int(len(hosts)*.7)
    train_hosts=ranked[:ntrain]; test_hosts=ranked[ntrain:]
    idf=sample_idf({h:sample[h] for h in train_hosts})
    rows=[]
    for policy in candidate_policies:
        train_text=[document(sample[h],policy,idf) for h in train_hosts]
        test_text=[document(sample[h],policy,idf) for h in test_hosts]
        configs=([{"ngrams":ng,"accents":acc} for ng in ((1,1),(1,2)) for acc in accents]
                 if method=="tfidf" else
                 [{"ngrams":(1,2),"accents":"unicode","char_ngrams":ch,
                   "char_weight":beta,"hostname_weight":gamma}
                  for ch in ((3,5),(4,6)) for beta,gamma in ((.25,0),(.45,0),(.35,.10))])
        word_cache={}; char_cache={}; host_cache=None
        for params in configs:
            try:
                word_key=(tuple(params['ngrams']),params['accents'])
                if word_key not in word_cache:
                    vec=word_vectorizer(word_key[0],word_key[1])
                    word_cache[word_key]=(vec.fit_transform(train_text),vec.transform(test_text))
                wtr,wte=word_cache[word_key]
                if method=="tfidf":
                    tr,te=wtr,wte
                elif method=="custom":
                    char_key=(tuple(params['char_ngrams']),params['accents'])
                    if char_key not in char_cache:
                        cv=TfidfVectorizer(analyzer="char_wb",ngram_range=char_key[0],
                           strip_accents=char_key[1], min_df=2,max_df=.98,max_features=50000,
                           sublinear_tf=True,dtype=np.float32)
                        char_cache[char_key]=(cv.fit_transform(train_text),cv.transform(test_text))
                    ctr,cte=char_cache[char_key]
                    beta=float(params['char_weight']);gamma=float(params['hostname_weight'])
                    pieces_tr=[wtr*math.sqrt(1-beta-gamma),ctr*math.sqrt(beta)]
                    pieces_te=[wte*math.sqrt(1-beta-gamma),cte*math.sqrt(beta)]
                    if gamma:
                        if host_cache is None:
                            hv=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),
                                               min_df=2,max_features=6000,dtype=np.float32)
                            host_cache=(hv.fit_transform([hostname_text(h) for h in train_hosts]),
                                        hv.transform([hostname_text(h) for h in test_hosts]))
                        pieces_tr.append(host_cache[0]*math.sqrt(gamma))
                        pieces_te.append(host_cache[1]*math.sqrt(gamma))
                    tr=normalize(sparse.hstack(pieces_tr,format='csr'))
                    te=normalize(sparse.hstack(pieces_te,format='csr'))
                else:
                    raise ValueError(method)
                for result in probe(tr,te,ks):
                    rows.append({"method":method,"policy":json.dumps(asdict(policy),sort_keys=True),
                                 "params":json.dumps(params,sort_keys=True),**result})
            except (ValueError,MemoryError) as e:
                rows.append({"method":method,"policy":json.dumps(asdict(policy),sort_keys=True),
                             "params":json.dumps(params,sort_keys=True),"error":str(e)})
    return pd.DataFrame(rows)


def make_dense_encoder(model_name, token_limit=512):
    """Lazy import; models download on first use. E5 clustering uses query: prefix."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError("Install first: uv add sentence-transformers torch") from e
    model=SentenceTransformer(model_name)
    model.max_seq_length=token_limit
    return model


def dense_encode(model, texts, batch_size=24):
    if not texts:
        return np.empty((0,model.get_sentence_embedding_dimension()),dtype=np.float32)
    data=model.encode(["query: "+x for x in texts], batch_size=batch_size,
                      normalize_embeddings=True, convert_to_numpy=True,show_progress_bar=False)
    return np.asarray(data,dtype=np.float32)


def dense_vectors(sample, model, policy, idf=None, aggregation="pool", batch_size=24,
                  cache=None, weighting="static"):
    """Pool per-page embeddings, or embed one concatenated document (fair ablation)."""
    hosts=sorted(sample)
    if aggregation=="concat":
        return dense_encode(model,[document(sample[h],policy,idf) for h in hosts],batch_size)
    if aggregation!="pool":
        raise ValueError(aggregation)
    if cache is None:
        cache={}
    missing={}
    selected={}
    for h in hosts:
        pp=choose_pages(sample[h],policy,idf)
        selected[h]=pp
        for p in pp:
            key=(h,p["url"],p["hash"])
            if key not in cache:
                missing[key]=p["text"]
    keys=list(missing)
    # Cache only requested page embeddings; permit different pooling configurations.
    for i in range(0,len(keys),batch_size):
        sub=keys[i:i+batch_size]
        enc=dense_encode(model,[missing[key] for key in sub],batch_size)
        for key,v in zip(sub,enc):
            cache[key]=v
    result=[]
    for h in hosts:
        pp=selected[h]
        mat=np.array([cache[(h,p["url"],p["hash"])] for p in pp],dtype=np.float32)
        weights=[policy.home_weight if i==0 and pp[0]["home"] else 1.0 for i in range(len(pp))]
        if weighting=="novelty" and len(pp)>1:
            covered=set(_words(pp[0]["text"][:12000]))
            for i,p in enumerate(pp[1:],1):
                terms=set(_words(p["text"][:12000]))
                new=terms-covered
                total_idf=sum((idf or {}).get(t,1.0) for t in terms)
                novel_idf=sum((idf or {}).get(t,1.0) for t in new)
                length_factor=min(1.5,math.log1p(p["words"])/math.log1p(300))
                weights[i]=max(.2, 2.0*novel_idf/max(1.0,total_idf)*length_factor)
                covered.update(terms)
        elif weighting!="static":
            raise ValueError(f"Unknown page-vector weighting: {weighting}")
        vec=np.average(mat,axis=0,weights=weights)
        result.append(vec)
    return normalize(np.asarray(result,dtype=np.float32))


def dense_search(sample, models=("intfloat/multilingual-e5-small",),
                 token_limits=(256,512),ks=(12,24,40),batch_size=24):
    """Model/token/pooling search; page cache reused across candidate policies."""
    hosts=sorted(sample)
    ranked=sorted(hosts,key=lambda h:blake2b(f"{SEED}:train:{h}".encode(),digest_size=8).digest())
    tr_set=set(ranked[:int(.7*len(hosts))]); train_idx=np.array([i for i,h in enumerate(hosts) if h in tr_set]);
    test_idx=np.array([i for i,h in enumerate(hosts) if h not in tr_set]);
    idf=sample_idf({h:sample[h] for h in tr_set})
    policies=[Policy("home",1,1000,1),Policy("url",4,1500,1),
              Policy("novelty",2,1500,1),Policy("novelty",4,1500,1),
              Policy("novelty",4,1500,2),Policy("novelty",4,1500,4)]
    rows=[]
    for name in models:
        model=make_dense_encoder(name)
        for token_limit in token_limits:
            model.max_seq_length=token_limit
            cache={}
            for policy in policies:
                variants=([("concat","static")] if policy.mode=="home" else
                          [("pool","static"),("concat","static")]+
                          ([("pool","novelty")] if policy.mode=="novelty" else []))
                for aggregation,weighting in variants:
                    try:
                        X=dense_vectors(sample,model,policy,idf,aggregation,batch_size,cache,weighting)
                        for score in probe(X[train_idx],X[test_idx],ks):
                            rows.append({"method":"dense","model":name,"tokens":token_limit,
                              "aggregation":aggregation,"weighting":weighting,
                              "policy":json.dumps(asdict(policy),sort_keys=True), **score})
                    except (ValueError,MemoryError) as e:
                        rows.append({"method":"dense","model":name,"tokens":token_limit,
                          "aggregation":aggregation,"weighting":weighting,
                          "policy":json.dumps(asdict(policy),sort_keys=True),"error":str(e)})
            del cache
        del model
    return pd.DataFrame(rows)


def provisional_best(table, method):
    part=table[(table.method==method)&table.score_within_family.notna()].copy()
    if part.empty:
        raise ValueError(f"No usable results for {method}")
    row=part.sort_values(["score_within_family","stability_ari"],ascending=False).iloc[0].to_dict()
    return {k:row[k] for k in ("method","model","tokens","aggregation","weighting","policy","params","k") if k in row and pd.notna(row[k])}


def validate_sparse(sample_train,sample_val,selection):
    policy=Policy(**json.loads(selection["policy"])); params=json.loads(selection["params"])
    train_hosts=sorted(sample_train); val_hosts=sorted(sample_val)
    idf=sample_idf(sample_train)
    xtrain, xval, _=make_sparse([document(sample_train[h],policy,idf) for h in train_hosts],
                                 [document(sample_val[h],policy,idf) for h in val_hosts],
                                 train_hosts,val_hosts,selection["method"],params)
    return probe(xtrain,xval,(int(selection["k"]),))


def validate_dense(sample_train,sample_val,selection,batch_size=24):
    model=make_dense_encoder(selection["model"],int(selection["tokens"]))
    policy=Policy(**json.loads(selection["policy"])); idf=sample_idf(sample_train)
    # Validation does not fit the encoder to the validation sample.
    Xtr=dense_vectors(sample_train,model,policy,idf,selection["aggregation"],batch_size,
                       weighting=selection.get("weighting","static"))
    Xval=dense_vectors(sample_val,model,policy,idf,selection["aggregation"],batch_size,
                        weighting=selection.get("weighting","static"))
    return probe(Xtr,Xval,(int(selection["k"]),))


def build_full_sparse(manifest, selection, shard_rows=1024, vocabulary_n=20000):
    """Checkpointed full-corpus sparse export; common rows in manifest host order.

    Vectorizer vocabulary and DF are estimated on a uniformly drawn subset of
    the *frozen* corpus. Do not mistake this for full-corpus IDF re-fitting.
    """
    method=selection["method"]
    if method not in {"tfidf","custom"}:
        raise ValueError(method)
    host_list=manifest.host.tolist()
    folder=OUT / method
    folder.mkdir(parents=True,exist_ok=True)
    key=_digest({"selection":selection,"manifest":_digest(host_list),"vocabulary_n":vocabulary_n,
                 "shard_rows":shard_rows})
    progress=folder/"progress.json"
    if progress.exists():
        state=json.loads(progress.read_text())
        if state["key"] != key:
            raise RuntimeError(f"Settings changed for {folder}; choose a different folder or remove old export.")
        done=state["rows"]
    else:
        done=0
    models_path=folder/"models.joblib"
    models_meta=folder/"models_meta.json"
    if models_path.exists():
        if not models_meta.exists() or json.loads(models_meta.read_text())["key"] != key:
            raise RuntimeError(f"Existing fitted {method} models were created with different settings.")
        models=joblib.load(models_path)
        idf=joblib.load(folder/"selection_idf.joblib")
    else:
        fitting=manifest[manifest.split!="annotate"].sort_values("rank").host.head(vocabulary_n).tolist()
        sample=read_pages(fitting)
        idf=sample_idf(sample)
        policy=Policy(**json.loads(selection["policy"]))
        docs=[document(sample[h],policy,idf) for h in fitting]
        params=json.loads(selection["params"])
        _,_,models=make_sparse(docs,docs[:1],fitting,fitting[:1],method,params)
        joblib.dump(models,models_path,compress=3)
        joblib.dump(idf,folder/"selection_idf.joblib",compress=3)
        _write_json(models_meta,{"key":key,"vocabulary_fit_n":len(fitting),"selection":selection})
        del sample,docs
    policy=Policy(**json.loads(selection["policy"]))
    params=json.loads(selection["params"])
    def transform(hosts, pages):
        docs=[document(pages[h],policy,idf) for h in hosts]
        w=models["word"].transform(docs)
        if method=="tfidf":
            return normalize(w)
        beta=float(params["char_weight"]); gamma=float(params["hostname_weight"])
        pieces=[w*math.sqrt(1-beta-gamma),models["char"].transform(docs)*math.sqrt(beta)]
        if gamma:
            pieces.append(models["host"].transform([hostname_text(h) for h in hosts])*math.sqrt(gamma))
        return normalize(sparse.hstack(pieces,format="csr"))
    # A completed export can be reopened without recalculating it.
    for pos in range(done,len(host_list),shard_rows):
        hosts=host_list[pos:pos+shard_rows]
        block=transform(hosts,read_pages(hosts))
        final=folder/f"shard_{pos//shard_rows:04d}.npz"
        tmp=folder/f"shard_{pos//shard_rows:04d}.tmp.npz"
        sparse.save_npz(tmp,block,compressed=True)
        os.replace(tmp,final)
        _write_json(progress,{"key":key,"rows":pos+len(hosts),"total":len(host_list),
                               "columns":block.shape[1],"selection":selection,
                               "shard_rows":shard_rows,
                               "vocab_source_n":min(vocabulary_n,len(manifest)),
                               "idf_note":"DF estimated on the frozen uniform vocabulary fitting sample"})
        if (pos//shard_rows)%25==0:
            print(method,f"{pos+len(hosts):,}/{len(host_list):,} sites",flush=True)
    return json.loads(progress.read_text())


def build_full_dense(manifest, selection, batch_sites=32, encode_batch=24):
    """Checkpointed float32 memmap. Read-only SQLite. One vector per manifest host."""
    if selection["method"]!="dense":
        raise ValueError(selection)
    folder=OUT/"dense"
    folder.mkdir(parents=True,exist_ok=True)
    hosts=manifest.host.tolist()
    key=_digest({"selection":selection,"hosts":_digest(hosts)})
    progress=folder/"progress.json"
    if progress.exists():
        state=json.loads(progress.read_text())
        if state["key"]!=key:
            raise RuntimeError("Existing dense export has different parameters; move/remove old export first.")
        done=state["rows"]
    else:
        done=0
    model=make_dense_encoder(selection["model"],int(selection["tokens"]))
    dim=model.get_sentence_embedding_dimension()
    output=folder/"vectors.npy"
    if not output.exists():
        vectors=np.lib.format.open_memmap(output,mode="w+",dtype=np.float32,shape=(len(hosts),dim))
    else:
        vectors=np.lib.format.open_memmap(output,mode="r+")
        if vectors.shape!=(len(hosts),dim):
            raise RuntimeError("Existing dense array shape differs from expected corpus")
    policy=Policy(**json.loads(selection["policy"]))
    # Important: the IDF used for novelty page selection is frozen, not recomputed on each batch.
    idf_path=folder/"selection_idf.joblib"
    if idf_path.exists():
        idf=joblib.load(idf_path)
    else:
        sample=read_pages(manifest[manifest.split=="development"].sort_values("rank").host.head(5000).tolist())
        idf=sample_idf(sample)
        joblib.dump(idf,idf_path,compress=3)
    for i in range(done,len(hosts),batch_sites):
        batch=hosts[i:i+batch_sites]
        pages=read_pages(batch)
        vectors[i:i+len(batch)]=dense_vectors(pages,model,policy,idf,selection["aggregation"],encode_batch,
                                              weighting=selection.get("weighting","static"))
        vectors.flush()  # crash-resume checkpoint after actual data reaches disk
        _write_json(progress,{"key":key,"rows":i+len(batch),"total":len(hosts),
                               "dim":dim,"selection":selection})
        if (i//batch_sites)%100==0:
            print("dense",f"{i+len(batch):,}/{len(hosts):,} sites",flush=True)
    return json.loads(progress.read_text())


def verify_exports(manifest, methods=("tfidf","custom","dense")):
    """Check shapes and matching row-order contract (manifest.csv supplies host order)."""
    n=len(manifest)
    result=[]
    for method in methods:
        folder=OUT/method
        info=folder/"progress.json"
        if not info.exists():
            result.append((method,"NOT BUILT",0,None)); continue
        meta=json.loads(info.read_text())
        status="COMPLETE" if meta["rows"]==n else "INCOMPLETE"
        if method=="dense" and status=="COMPLETE":
            x=np.load(folder/"vectors.npy",mmap_mode="r")
            if x.shape[0]!=n or x.shape[1]!=meta["dim"]:
                raise AssertionError("Dense array shape differs from manifest/metadata")
            if not (np.isfinite(x[0]).all() and np.isfinite(x[-1]).all()):
                raise AssertionError("Invalid values in dense first/last row")
        elif method in {"tfidf","custom"} and status=="COMPLETE":
            shard_rows=meta["shard_rows"]
            expected=math.ceil(n/shard_rows)
            if sum((folder/f"shard_{j:04d}.npz").is_file() for j in range(expected))!=expected:
                raise AssertionError(f"Missing {method} matrix shard despite completed progress")
        result.append((method,status,meta["rows"],meta.get("columns",meta.get("dim"))))
    return pd.DataFrame(result,columns=["Representation","Status","Rows","Dimensions"])

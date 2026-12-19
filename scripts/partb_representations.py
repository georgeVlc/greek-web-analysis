"""Greek Web Stage 2: reproducible experiments and compatible, resumable exports.

Use as scripts/partb_representations.py. This implementation deliberately preserves
2026 candidate IDs, host order, selection JSON, and 02d checkpoint fingerprints.
"""
from collections import Counter
from dataclasses import dataclass, asdict
from hashlib import blake2b, sha256
from itertools import combinations
from pathlib import Path
import json, math, os, re, shutil, sqlite3, time, unicodedata, zlib
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
INV, TEXT = ROOT/'output/partb/domains.sqlite3', ROOT/'output/partb/site_text.sqlite3'
OUT = ROOT/'output/partb/representations'
SEED = 3352606
WORD = re.compile(r'[^\W\d_]{2,}', re.UNICODE)

@dataclass(frozen=True)
class Policy:
    mode: str = 'novelty'
    pages: int = 4
    words: int = 1500
    home_weight: float = 2.0

def _digest(x):
    return sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]

def _json(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)

def _write_json(path, x):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    os.replace(tmp, path)

def _connect(path):
    if not path.is_file(): raise FileNotFoundError(path)
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=40)

def freeze_manifest(dev=12000, val=4000, annotations=200, seed=SEED):
    path, info = OUT/'manifest.csv', OUT/'manifest.json'
    if path.exists():
        if not info.exists(): raise RuntimeError('Manifest metadata is missing')
        m = pd.read_csv(path); meta = json.loads(info.read_text())
        assert meta['requested'] == [dev,val,annotations] and meta['seed'] == seed
        assert _digest(m.host.tolist()) == meta['manifest_host_digest']
        return m
    OUT.mkdir(parents=True, exist_ok=True)
    with _connect(INV) as con:
        con.execute('ATTACH DATABASE ? AS txt', (str(TEXT.resolve()),))
        q = '''SELECT d.host,d.suffix,COUNT(p.url),COALESCE(SUM(p.words),0),
              COALESCE(SUM(p.is_home),0),COALESCE(SUM(p.words*p.greek_share),0),
              COALESCE(SUM(CASE WHEN p.source='part_a' THEN 1 ELSE 0 END),0)
              FROM domains d LEFT JOIN txt.pages p ON d.host=p.host
              GROUP BY d.host ORDER BY d.host'''
        raw = con.execute(q).fetchall()
    cols = ['host','suffix','pages','words','home_pages','greek_words','part_a_pages']
    all_sites = pd.DataFrame(raw, columns=cols)
    m = all_sites[all_sites.pages>0].copy()
    if len(m)<dev+val+annotations: raise ValueError('Not enough text-covered sites')
    m['greek_share']=(m.greek_words/m.words.clip(lower=1)).round(5)
    m.drop(columns='greek_words', inplace=True)
    m['rank']=m.host.map(lambda h: blake2b(f'{seed}|{h}'.encode(),digest_size=12).hexdigest())
    ranked=m.sort_values(['rank','host']).index
    m['split']='rest'; m.loc[ranked[:annotations],'split']='annotate'
    m.loc[ranked[annotations:annotations+val],'split']='validation'
    m.loc[ranked[annotations+val:annotations+val+dev],'split']='development'
    m.sort_values('host',inplace=True); m.reset_index(drop=True,inplace=True)
    m.to_csv(path,index=False)
    _write_json(info, {'seed':seed,'requested':[dev,val,annotations],
        'inventory':len(all_sites),'text_domains':len(m),'missing_text':len(all_sites)-len(m),
        'manifest_host_digest':_digest(m.host.tolist()),'original_db':str(TEXT),
        'note':'Annotation split is held out of all tuning.'})
    return m

def get_split(m, split, n=0):
    hosts=m[m.split==split].sort_values('rank').host.tolist()
    return hosts[:n] if n else hosts

def read_pages(hosts):
    hosts=list(hosts); found={h:[] for h in hosts}
    with _connect(TEXT) as con:
        for start in range(0,len(hosts),200):
            part=hosts[start:start+200]
            sql=('SELECT host,url,is_home,words,greek_share,text_hash,title,payload FROM pages '
                 f'WHERE host IN ({",".join("?" for _ in part)}) ORDER BY host,is_home DESC,words DESC,url')
            for h,url,home,words,share,digest,title,payload in con.execute(sql,part):
                body=zlib.decompress(payload).decode('utf-8')
                found[h].append(dict(host=h,url=url,home=bool(home),words=int(words),
                  share=float(share),hash=digest,title=title or '',text=body))
    for h in hosts:
        used=set(); unique=[]
        for p in found[h]:
            if p['hash'] not in used: unique.append(p); used.add(p['hash'])
        found[h]=unique
    return found

def _words(t):
    return WORD.findall(unicodedata.normalize('NFC',t).casefold())

def sample_idf(sample, top=90000):
    df=Counter(); n=0
    for pages in sample.values():
        for p in pages: df.update(set(_words(p['text'][:12000]))); n+=1
    return {t:1+math.log((n+1)/(f+1)) for t,f in df.most_common(top)}

def choose_pages(pages, policy, idf=None):
    if not pages: return []
    anchor=next((p for p in pages if p['home']),max(pages,key=lambda p:p['words']))
    if policy.mode=='home': return [anchor]
    rest=[p for p in pages if p is not anchor]
    if policy.mode=='url': rest.sort(key=lambda p:p['url'])
    elif policy.mode=='longest': rest.sort(key=lambda p:(-p['words'],p['url']))
    elif policy.mode=='novelty':
        selected=[anchor]; known=set(_words(anchor['text'][:12000]))
        while rest and len(selected)<policy.pages:
            def score(p):
                terms=set(_words(p['text'][:12000])); unseen=terms-known
                return (sum((idf or {}).get(t,1.) for t in unseen)/math.sqrt(max(1,len(terms))),p['words'],p['url'])
            winner=max(rest,key=score); selected.append(winner)
            known.update(_words(winner['text'][:12000])); rest.remove(winner)
        return selected
    else: raise ValueError(policy.mode)
    return [anchor]+rest[:max(0,policy.pages-1)]

def _allocate(caps, weights, total):
    caps=list(caps); result=[0]*len(caps); remain=max(0,int(total))
    while remain:
        active=[i for i in range(len(caps)) if caps[i]>result[i]]
        if not active: break
        denom=sum(weights[i] for i in active); given=0
        for i in active:
            share=max(1,int(remain*weights[i]/denom))
            take=min(share,caps[i]-result[i],remain-given)
            result[i]+=take; given+=take
            if given>=remain: break
        if not given: break
        remain-=given
    return result

def document(pages, policy, idf=None):
    selected=choose_pages(pages,policy,idf)
    blocks=[p['text'].split() for p in selected]
    weights=[policy.home_weight if p['home'] else 1. for p in selected]
    quotas=_allocate([len(b) for b in blocks],weights,policy.words)
    return '\n\n'.join(' '.join(b[:q]) for b,q in zip(blocks,quotas) if q)

def hostname_text(host):
    ignore={'www','gr','com','eu','org','net','info','edu','gov','co','ac','cy'}
    return ' '.join(re.sub('[^a-z0-9]+',' ',s) for s in [x for x in host.lower().split('.') if x not in ignore][:3])

def fit_sparse(texts, hosts, method, params):
    accents=params.get('accents','unicode')
    kwargs=dict(strip_accents=accents,min_df=int(params.get('min_df',2)),max_df=.98,
      max_features=int(params.get('word_features',40000)),sublinear_tf=params.get('sublinear_tf',True),
      dtype=np.float32)
    stops={'και','του','της','των','την','στο','στη','στην','στον','στα','στις','τους',
           'για','από','απο','που','με','ως','σε','μια','ένα','ενα','είναι','ειναι','ότι','οτι','αλλά','αλλα','δεν'}
    if params.get('stopwords'):
        if accents=='unicode': stops={''.join(c for c in unicodedata.normalize('NFKD',w) if not unicodedata.combining(c)) for w in stops}
        kwargs['stop_words']=sorted(stops)
    word=TfidfVectorizer(ngram_range=tuple(params.get('ngrams',(1,2))),
        token_pattern=r'(?u)\b[^\W\d_]{2,}\b',**kwargs).fit(texts)
    models={'word':word,'method':method,'params':dict(params)}
    if method=='custom':
        beta=float(params.get('char_weight',.30)); gamma=float(params.get('hostname_weight',0))
        if min(beta,gamma)<0 or beta+gamma>=1: raise ValueError('Invalid custom weights')
        if beta: models['char']=TfidfVectorizer(analyzer='char_wb',
            ngram_range=tuple(params.get('char_ngrams',(3,5))),strip_accents=accents,
            min_df=int(params.get('char_min_df',2)),max_features=int(params.get('char_features',50000)),
            sublinear_tf=True,dtype=np.float32).fit(texts)
        if gamma: models['host']=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),
            min_df=2,max_features=6000,dtype=np.float32).fit([hostname_text(h) for h in hosts])
    elif method!='tfidf': raise ValueError(method)
    return models

def transform_sparse(models,texts,hosts):
    p=models['params']; w=models['word'].transform(texts)
    if models['method']=='tfidf': return normalize(w,norm='l2',copy=False)
    beta=float(p.get('char_weight',.3)); gamma=float(p.get('hostname_weight',0))
    blocks=[w*math.sqrt(1-beta-gamma)]
    if beta: blocks.append(models['char'].transform(texts)*math.sqrt(beta))
    if gamma: blocks.append(models['host'].transform([hostname_text(h) for h in hosts])*math.sqrt(gamma))
    return normalize(sparse.hstack(blocks,format='csr'))

def probe(train,test,ks=(12,24,40),repeats=3,seed=SEED):
    rng=np.random.default_rng(seed+173)
    idx=np.sort(rng.choice(test.shape[0],min(test.shape[0],350),replace=False))
    rows=[]
    for k in ks:
        if min(int(train.shape[0]*.8),test.shape[0])<=k: continue
        start=time.perf_counter(); labels=[]; sils=[]; big=[]; tiny=[]; realized=[]
        for r in range(repeats):
            draw=np.random.default_rng(seed+r*67)
            chosen=np.sort(draw.choice(train.shape[0],size=max(k+2,int(train.shape[0]*.8)),replace=False))
            km=MiniBatchKMeans(n_clusters=int(k),random_state=seed+r*997,n_init=2,
                 batch_size=min(512,len(chosen)),max_iter=110,reassignment_ratio=.005)
            km.fit(train[chosen]); y=km.predict(test); labels.append(y)
            _,counts=np.unique(y,return_counts=True)
            realized.append(len(counts)); big.append(float(counts.max()/len(y)))
            tiny.append(float(np.mean(counts<max(3,round(.002*len(y))))))
            if 1<len(np.unique(y[idx]))<len(idx): sils.append(silhouette_score(test[idx],y[idx],metric='cosine'))
        aris=[adjusted_rand_score(labels[i],labels[j]) for i,j in combinations(range(len(labels)),2)]
        rows.append(dict(k=int(k),repeats=repeats,silhouette=float(np.median(sils)) if sils else np.nan,
            silhouette_std=float(np.std(sils)) if sils else np.nan,stability_ari=float(np.median(aris)) if aris else np.nan,
            stability_ari_min=float(min(aris)) if aris else np.nan,largest_cluster=float(np.median(big)),
            tiny_cluster_fraction=float(np.median(tiny)),realized_clusters=float(np.median(realized)),
            eval_n=len(idx),fit_fraction=.8,seconds=time.perf_counter()-start))
    return rows

def page_policies(budget=1500):
    return [Policy('home',1,budget,1.),Policy('url',4,budget,1.),
            Policy('longest',4,budget,1.),Policy('novelty',4,budget,1.)]

def aggregation_ablation():
    return list(dict.fromkeys(page_policies(750)+[Policy('novelty',p,b,w)
           for b in (750,1500) for p in (2,4) for w in (1.,2.)]))

def tfidf_grid():
    options=[dict(accents=a,ngrams=n,min_df=d,word_features=60000,
                  stopwords=False,sublinear_tf=True)
             for a in (None,'unicode') for n in ((1,1),(1,2)) for d in (2,5,10)]
    options += [dict(accents='unicode',ngrams=(1,2),min_df=5,word_features=60000,
                     stopwords=s,sublinear_tf=t) for s,t in ((True,True),(False,False))]
    return options

def custom_grid(params):
    options=[dict(params,char_weight=0.,hostname_weight=0.)]
    options += [dict(params,char_ngrams=n,char_weight=b,hostname_weight=0.,char_features=50000)
        for n in ((3,5),(4,6)) for b in (.15,.30,.45)]
    options += [dict(params,char_ngrams=(3,5),char_weight=.30,hostname_weight=g,char_features=50000)
        for g in (.05,.10)]
    return options

def sparse_search(sample,policies,method,configs,ks=(12,24,40),repeats=3,phase='search'):
    hosts=sorted(sample,key=lambda h:blake2b(f'{SEED}:train:{h}'.encode(),digest_size=12).digest())
    cut=max(10,min(len(hosts)-10,int(len(hosts)*.7))); tr,te=hosts[:cut],hosts[cut:]
    idf=sample_idf({h:sample[h] for h in tr}); rows=[]
    for policy in policies:
        docs_tr=[document(sample[h],policy,idf) for h in tr]
        docs_te=[document(sample[h],policy,idf) for h in te]
        for params in configs:
            start=time.perf_counter()
            row=dict(method=method,phase=phase,policy=_json(asdict(policy)),params=_json(params),
                sample_n=len(sample),sample_digest=_digest(sorted(sample)))
            row['candidate_id']=_digest({k:row[k] for k in ('method','policy','params','sample_digest')})
            try:
                model=fit_sparse(docs_tr,tr,method,params)
                x=transform_sparse(model,docs_tr,tr); v=transform_sparse(model,docs_te,te)
                rows += [dict(row,**s,dimensions=x.shape[1],fit_seconds=time.perf_counter()-start)
                         for s in probe(x,v,ks,repeats)]
            except (ValueError,MemoryError) as err: rows.append(dict(row,error=str(err)))
    return pd.DataFrame(rows)

def select_candidate(table,method,max_largest=.60,min_realization=.7):
    valid=table[(table.method==method)&table.silhouette.notna()&table.stability_ari.notna()].copy()
    if method=='custom':
        valid=valid[valid.params.map(lambda s:any(json.loads(s).get(k,0)>0 for k in ('char_weight','hostname_weight')))]
    if valid.empty: raise ValueError('No valid '+method+' candidates')
    feasible=valid[(valid.largest_cluster<=max_largest)&(valid.realized_clusters>=min_realization*valid.k)]
    fallback=feasible.empty
    if fallback: feasible=valid
    threshold=float(feasible.silhouette.quantile(.5))
    good=feasible[feasible.silhouette>=threshold].sort_values(
        ['stability_ari','silhouette','largest_cluster','seconds'],ascending=[False,False,True,True])
    w=good.iloc[0]
    fields=['method','policy','k','candidate_id']
    if pd.notna(w.get('params',np.nan)): fields.append('params')
    fields += [k for k in ('model','tokens','aggregation','pooling_budget','weighting') if pd.notna(w.get(k,np.nan))]
    chosen={k:int(w[k]) if k in ('k','tokens') else w[k] for k in fields}
    reason=dict(rule='fallback_no_feasible_candidate' if fallback else 'feasible',
        max_largest=max_largest,min_realized_fraction=min_realization,
        silhouette_median_cut=threshold,feasible_count=len(feasible),contender_count=len(good),
        selected_stability_ari=float(w.stability_ari),selected_silhouette=float(w.silhouette),
        selected_largest_cluster=float(w.largest_cluster))
    return chosen,reason

def make_dense_encoder(name,token_limit=512):
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(name); model.max_seq_length=token_limit
    return model

def dense_vectors(sample,model,policy,idf=None,*,aggregation='pool',tokens=512,
                  pooling_budget='matched',weighting='equal',batch_size=8,cache=None,return_diagnostics=False):
    if not 1<=tokens<=512: raise ValueError('Invalid token budget')
    if cache is None: cache={}
    hosts=sorted(sample); tokenizer=model.tokenizer
    overhead=len(tokenizer.encode('query: ',add_special_tokens=True))
    budget=max(1,int(tokens)-overhead-4); keys_per_site=[]; weights_per_site=[]; use=[]; pending={}
    for h in hosts:
        pages=choose_pages(sample[h],policy,idf)
        if not pages: raise ValueError('Missing text: '+h)
        ids=[tokenizer.encode(p['text'][:15000],add_special_tokens=False,
                 truncation=True,max_length=max(tokens,32)) for p in pages]
        page_weights=[policy.home_weight if p['home'] else 1. for p in pages]
        quotas=(_allocate([len(x) for x in ids],page_weights,budget)
                if aggregation=='concat' or pooling_budget=='matched'
                else [min(budget,len(x)) for x in ids])
        bodies=[tokenizer.decode(x[:q],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                for x,q in zip(ids,quotas) if q]
        weights=[1.]*len(bodies) if weighting=='equal' else [w for w,q in zip(page_weights,quotas) if q]
        if weighting=='novelty' and len(pages)>1:
            known=set(_words(pages[0]['text'][:12000]))
            for i,p in enumerate(pages[1:],1):
                terms=set(_words(p['text'][:12000])); novelty=sum((idf or {}).get(t,1) for t in terms-known)
                total=sum((idf or {}).get(t,1) for t in terms)
                if quotas[i]: weights[sum(bool(q) for q in quotas[:i])]*=max(.1,novelty/max(1.,total))
                known.update(terms)
        if aggregation=='concat': bodies=[' '.join(bodies)]; weights=[1.]
        if not bodies or not any(b.strip() for b in bodies):
            bodies=[tokenizer.decode(ids[0][:1],skip_special_tokens=True)]; weights=[1.]
        use.append(sum(quotas)); keys=[]
        for b in bodies:
            key=sha256(b.encode()).hexdigest(); keys.append(key)
            if key not in cache: pending[key]=b
        keys_per_site.append(keys); weights_per_site.append(weights)
    keys=list(pending)
    for start in range(0,len(keys),batch_size):
        group=keys[start:start+batch_size]
        x=model.encode(['query: '+pending[k] for k in group],batch_size=batch_size,
          normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        for k,v in zip(group,x): cache[k]=np.asarray(v,dtype=np.float32)
    result=normalize(np.asarray([np.average(np.stack([cache[k] for k in keys]),axis=0,weights=w)
                   for keys,w in zip(keys_per_site,weights_per_site)],dtype=np.float32))
    diag=dict(mean_body_tokens=float(np.mean(use)),max_body_tokens=int(max(use)),
              mean_pages_encoded=float(np.mean([len(x) for x in keys_per_site])),embedding_dim=result.shape[1])
    return (result,diag) if return_diagnostics else result

def dense_variants(budget):
    return [dict(policy=Policy(mode,p,1500,w),aggregation=agg,pooling_budget=pool,
                 weighting=weight,tokens=budget)
        for mode,p,w,agg,pool,weight in [
          ('home',1,1.,'concat','matched','equal'),('url',4,1.,'concat','matched','equal'),
          ('novelty',4,1.,'concat','matched','equal'),('novelty',4,1.,'pool','matched','equal'),
          ('novelty',4,2.,'pool','matched','home'),('novelty',4,1.,'pool','expanded','equal'),
          ('novelty',4,2.,'pool','expanded','home'),('novelty',4,2.,'pool','expanded','novelty')]]

def dense_search(sample,path,models=('intfloat/multilingual-e5-small','intfloat/multilingual-e5-base')):
    path=Path(path); previous=pd.read_csv(path) if path.exists() else pd.DataFrame()
    digest=_digest(sorted(sample))
    if len(previous) and not previous.sample_digest.eq(digest).all(): raise RuntimeError('Different dense cohort')
    completed=set(previous.candidate_id) if len(previous) else set(); rows=previous.to_dict('records')
    hosts=sorted(sample); ranked=sorted(hosts,key=lambda h:blake2b(f'{SEED}:train:{h}'.encode(),digest_size=12).digest())
    cut=max(10,min(len(hosts)-10,int(len(hosts)*.7))); train=set(ranked[:cut]);
    ix=[i for i,h in enumerate(hosts) if h in train]; jx=[i for i,h in enumerate(hosts) if h not in train]
    idf=sample_idf({h:sample[h] for h in train})
    for name in models:
        model=make_dense_encoder(name); cache={}
        for budget in (256,512):
            for config in dense_variants(budget):
                spec=dict(method='dense',model=name,policy=_json(asdict(config['policy'])),
                  tokens=budget,aggregation=config['aggregation'],pooling_budget=config['pooling_budget'],
                  weighting=config['weighting'],sample_n=len(sample),sample_digest=digest)
                spec['candidate_id']=_digest(spec)
                if spec['candidate_id'] in completed: continue
                started=time.perf_counter()
                x,diag=dense_vectors(sample,model,config['policy'],idf,
                    aggregation=spec['aggregation'],tokens=budget,pooling_budget=spec['pooling_budget'],
                    weighting=spec['weighting'],batch_size=8,cache=cache,return_diagnostics=True)
                rows += [dict(spec,**diag,**s,fit_seconds=time.perf_counter()-started)
                         for s in probe(x[ix],x[jx])]
                path.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(path,index=False)
        del model,cache
    return pd.DataFrame(rows)

def _export_key(manifest,selection,extra):
    return _digest(dict(manifest_digest=_digest(manifest.host.tolist()),selection=selection,extra=extra))

def _checkpoint_ok(progress,key,folder):
    if not progress.exists(): return 0
    data=json.loads(progress.read_text())
    if data['key']!=key: raise RuntimeError(f'Incompatible checkpoint in {folder}')
    return int(data['rows'])

def export_tfidf(manifest,choice,shard_rows=1024,vocabulary_n=12000):
    folder=OUT/'tfidf'; folder.mkdir(parents=True,exist_ok=True)
    fit=get_split(manifest,'development',vocabulary_n); fit_digest=_digest(fit)
    hosts=manifest.host.tolist(); digest=_digest(hosts)
    key=_export_key(manifest,choice,dict(shard_rows=shard_rows,vocabulary_n=vocabulary_n,
         fitting_split='development',fitting_hosts_digest=fit_digest,exporter='02d-dev-only-v1'))
    progress=folder/'progress.json'; models_file=folder/'models.joblib'
    idf_file=folder/'selection_idf.joblib'; meta_file=folder/'models_meta.json'
    done=_checkpoint_ok(progress,key,folder)
    if done<len(hosts) and done%shard_rows: raise RuntimeError('Bad checkpoint offset')
    if list(folder.glob('shard_*.npz')) and not progress.exists(): raise RuntimeError('Orphaned TF-IDF shards')
    if models_file.exists() or idf_file.exists() or meta_file.exists():
        if not all(p.exists() for p in (models_file,idf_file,meta_file)): raise RuntimeError('Incomplete TF-IDF model')
        meta=json.loads(meta_file.read_text())
        if meta.get('key')!=key or meta.get('fitting_hosts_digest')!=fit_digest: raise RuntimeError('Different TF-IDF model')
        models=joblib.load(models_file); idf=joblib.load(idf_file)
    else:
        if done: raise RuntimeError('Missing fitted vectorizer')
        pages=read_pages(fit); idf=sample_idf(pages)
        policy=Policy(**json.loads(choice['policy']))
        models=fit_sparse([document(pages[h],policy,idf) for h in fit],fit,'tfidf',json.loads(choice['params']))
        joblib.dump(models,models_file,compress=3); joblib.dump(idf,idf_file,compress=3)
        _write_json(meta_file,dict(key=key,fitting_split='development',vocabulary_fit_n=len(fit),
           fitting_hosts_digest=fit_digest,selection=choice,manifest_digest=digest))
    dim=len(models['word'].vocabulary_); policy=Policy(**json.loads(choice['policy']))
    for pos in range(done,len(hosts),shard_rows):
        block_hosts=hosts[pos:pos+shard_rows]; pages=read_pages(block_hosts)
        if not all(pages.values()): raise RuntimeError('Missing page text')
        x=transform_sparse(models,[document(pages[h],policy,idf) for h in block_hosts],block_hosts)
        if not np.isfinite(x.data).all(): raise RuntimeError('Invalid TF-IDF values')
        idx=pos//shard_rows; tmp=folder/f'shard_{idx:04d}.tmp.npz'
        sparse.save_npz(tmp,x,compressed=True); os.replace(tmp,folder/f'shard_{idx:04d}.npz')
        _write_json(progress,dict(key=key,rows=pos+len(block_hosts),total=len(hosts),columns=dim,
             shard_rows=shard_rows,selection=choice,manifest_digest=digest,vocabulary_fit_n=vocabulary_n,
             fit_split='development',fit_digest=fit_digest,exporter='02d-dev-only-v1'))
    return json.loads(progress.read_text())

def export_dense(manifest,choice,batch_sites=64,encode_batch=8,min_free_gib=5.):
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for E5 export')
    folder=OUT/'dense'; folder.mkdir(parents=True,exist_ok=True)
    hosts=manifest.host.tolist(); digest=_digest(hosts)
    fit=get_split(manifest,'development',5000); idf_digest=_digest(fit)
    key=_export_key(manifest,choice,dict(batch_sites=batch_sites,
        idf_fit_digest=idf_digest,exporter='02d-e5-v1'))
    progress=folder/'progress.json'; vector_file=folder/'vectors.npy'
    idf_file=folder/'selection_idf.joblib'; idf_meta=folder/'selection_idf_meta.json'
    done=_checkpoint_ok(progress,key,folder)
    if done<len(hosts) and done%batch_sites: raise RuntimeError('Bad E5 checkpoint offset')
    if vector_file.exists()!=progress.exists(): raise RuntimeError('Incomplete E5 checkpoint')
    if idf_file.exists() or idf_meta.exists():
        if not idf_file.exists() or not idf_meta.exists(): raise RuntimeError('Partial dense IDF')
        if json.loads(idf_meta.read_text()).get('key')!=key: raise RuntimeError('Different page-IDF')
        idf=joblib.load(idf_file)
    else:
        idf=sample_idf(read_pages(fit)); joblib.dump(idf,idf_file,compress=3)
        _write_json(idf_meta,dict(key=key,idf_fit_digest=idf_digest,
                                 fit_split='development',fit_count=len(fit)))
    # Completed exports never load the model again.
    if done==len(hosts): return json.loads(progress.read_text())
    model=make_dense_encoder(choice['model']); model=model.to('cuda')
    dim=model.get_sentence_embedding_dimension()
    if not vector_file.exists():
        free=shutil.disk_usage(folder).free
        if free<len(hosts)*dim*4+int(min_free_gib*2**30): raise OSError('Low disk space')
        array=np.lib.format.open_memmap(vector_file,mode='w+',dtype=np.float32,shape=(len(hosts),dim))
    else: array=np.lib.format.open_memmap(vector_file,mode='r+')
    if array.shape!=(len(hosts),dim): raise RuntimeError('E5 array shape mismatch')
    policy=Policy(**json.loads(choice['policy']))
    for pos in range(done,len(hosts),batch_sites):
        block_hosts=hosts[pos:pos+batch_sites]; pages=read_pages(block_hosts)
        x=dense_vectors(pages,model,policy,idf,aggregation=choice['aggregation'],tokens=int(choice['tokens']),
          pooling_budget=choice['pooling_budget'],weighting=choice['weighting'],batch_size=encode_batch)
        if x.shape!=(len(block_hosts),dim) or not np.isfinite(x).all(): raise RuntimeError('Bad E5 block')
        array[pos:pos+len(x)]=x; array.flush()
        _write_json(progress,dict(key=key,rows=pos+len(x),total=len(hosts),dim=dim,
          selection=choice,manifest_digest=digest,batch_sites=batch_sites,
          idf_fit_digest=idf_digest,exporter='02d-e5-v1'))
    return json.loads(progress.read_text())

def verify_exports(manifest,choices):
    hosts=manifest.host.tolist(); digest=_digest(hosts); rows=[]
    for name,dimkey in [('tfidf','columns'),('dense','dim')]:
        folder=OUT/name; progress=folder/'progress.json'
        if not progress.exists(): rows.append(dict(method=name,status='MISSING')); continue
        p=json.loads(progress.read_text()); n=p['rows']
        if p['selection']!=choices[name] or p['manifest_digest']!=digest: raise RuntimeError(name+' checkpoint conflict')
        if name=='tfidf':
            if p.get('fit_split')!='development': raise RuntimeError('TF-IDF fitting leakage')
            count=math.ceil(n/p['shard_rows'])
            if any(not (folder/f'shard_{i:04d}.npz').exists() for i in range(count)):
                raise RuntimeError('Missing TF-IDF shard')
            if n==len(hosts):
                for i in {0,count//2,count-1}:
                    x=sparse.load_npz(folder/f'shard_{i:04d}.npz')
                    if x.shape[1]!=p['columns'] or not np.isfinite(x.data).all(): raise RuntimeError('Bad TF-IDF shard')
        else:
            x=np.load(folder/'vectors.npy',mmap_mode='r')
            if x.shape!=(len(hosts),p['dim']): raise RuntimeError('Dense shape mismatch')
            if n==len(hosts):
                ids=np.linspace(0,n-1,31,dtype=int); v=np.asarray(x[ids]); norm=np.linalg.norm(v,axis=1)
                if not np.isfinite(v).all() or not np.allclose(norm,1,atol=.01): raise RuntimeError('Invalid E5 vectors')
        rows.append(dict(method=name,status='COMPLETE' if n==len(hosts) else 'INCOMPLETE',
                         rows=n,columns=p[dimkey],manifest_aligned=True,selection_matched=True))
    return pd.DataFrame(rows)

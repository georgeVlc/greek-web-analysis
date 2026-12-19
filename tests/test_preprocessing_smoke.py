from pathlib import Path
from hashlib import sha256
import json, tempfile, sqlite3, zlib, sys, os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import partb_preprocessing as p

with tempfile.TemporaryDirectory() as td:
 root=Path(td)
 rep=root/'output/partb/representations';rep.mkdir(parents=True)
 (root/'output/partb').mkdir(exist_ok=True)
 n=330; rng=np.random.default_rng(42)
 hosts=[f'site{i:04d}.gr' for i in range(n)]
 splits=['development']*240+['validation']*70+['annotate']*20
 df=pd.DataFrame({'host':hosts,'split':splits,'words':[500]*n,'pages':[2]*n,
                  'rank':[f'{i:05d}' for i in range(n)]})
 df.to_csv(rep/'manifest.csv',index=False)
 (rep/'manifest.json').write_text(json.dumps({'manifest_host_digest':p.digest(hosts)}))
 rows=[];cols=[];vals=[]
 for i in range(n):
  idx=rng.choice(2000, size=34,replace=False)
  rows.extend([i]*len(idx));cols.extend(idx);vals.extend(rng.random(len(idx)))
 X=normalize(sparse.coo_matrix((vals,(rows,cols)),shape=(n,60000),dtype=np.float32).tocsr())
 (rep/'tfidf').mkdir(); shard=32
 for i in range(0,n,shard): sparse.save_npz(rep/'tfidf'/f'shard_{i//shard:04d}.npz',X[i:i+shard])
 for folder,dim in [('tfidf',60000),('dense',384),('llm',1024)]:
  path=rep/folder;path.mkdir(exist_ok=True)
  data=dict(rows=n,total=n,manifest_digest=p.digest(hosts))
  data.update(columns=dim,shard_rows=shard) if folder=='tfidf' else data.update(dim=dim)
  (path/'progress.json').write_text(json.dumps(data))
  if folder!='tfidf':
   x=normalize(rng.standard_normal((n,dim)).astype('float32'))
   np.save(path/'vectors.npy',x.astype('float16' if folder=='llm' else 'float32'))
 db=root/'output/partb/site_text.sqlite3'
 con=sqlite3.connect(db)
 con.executescript('CREATE TABLE pages (host TEXT,url TEXT,is_home INT,words INT,greek_share REAL,text_hash TEXT,title TEXT,payload BLOB);')
 for i,h in enumerate(hosts):
  topic=i%8
  for j in range(2):
   text=(f'είδηση ανάλυση προϊόν υπηρεσία τουρισμός ομάδα θεσσαλονίκη '
        f'κατηγορία{topic} αναλυτική περιγραφή της επιχείρησης Ελλάδα '*15)
   if i in (0,1,2):text='A repeated content placeholder site dummy common text item '*30
   digest=sha256(text.encode()).hexdigest()
   con.execute('INSERT INTO pages VALUES(?,?,?,?,?,?,?,?)',
               (h,f'https://{h}/{j}',int(j==0),len(text.split()),.8,digest,f'Title {topic}',zlib.compress(text.encode())))
 con.commit();con.close()
 c=p.Corpus(root)
 integ, zeros=p.matrix_integrity(c,80);print('integrity',integ.to_dict('records'))
 q=p.exact_quality(c,zeros)
 assert len(q)==n
 ph=p.placeholder_scan(c)
 sig,key=p.near_signatures(c)
 pairs=p.near_pairs(c,sig,min_jaccard=.8,max_bucket=1000,max_candidates=5000,max_verify=5000)
 print('near',len(pairs))
 near={v:p.near_groups(c,q,pairs,v)[0] for v in (.8,.9,.95)}
 print('exact',q.exact_duplicate.sum(),'near masks', {v:int(x.sum()) for v,x in near.items()})
 geo,samp=p.embedding_diagnostics(c,np.arange(30),n_pair=200)
 cor=p.feature_correlations(c,np.arange(70),count=10)
 assert len(cor)==3
 fit=np.arange(130);tune=np.arange(130,230);val=np.arange(240,305)
 evr,model=p.variance_models(c,fit,svd_rank=12,dense_full=False)
 views,spec=p.variants(c,fit,tune,model,ranks=(4,8))
 print('variants',len(views),list(views))
 config={'ks':[3,5],'repeats':2,'fit_digest':p.digest(fit.tolist()),'tune_digest':p.digest(tune.tolist())}
 grid=p.scan_grid(c,views,spec,config)
 print('screen',len(grid),'valid',grid.stability.notna().sum())
 winners=p.choose_features(grid,min_preservation=0.0)
 print(winners[['family','view','k']])
 outs={r.family:p.outlier_scores(views[r.view]['fit'],hosts[:130]) for r in winners.itertuples()}
 sens=p.sensitivity(c,winners,spec,views,fit,tune,q,near,outs)
 print('sensitivity',sens.shape)
 assert len(sens)>0
 for row in winners.itertuples():
  Xtr=p.refit_transform(row.family,spec[row.view],c.read(row.family,fit),c.read(row.family,val))[1]
  labels=np.arange(len(val))%4
  sim,bound=p.cluster_overlap(Xtr,labels,hosts[240:305],row.family,c.out)
  assert len(bound)>0
  tf_terms=p.cluster_terms(c,val,labels,min_sites=1)
  assert not tf_terms.empty
 # Export safe with lower-dimensional variants
 select={}
 for family in ['TF-IDF','E5','Qwen']:
  options=[name for name in views if name.startswith(family+'/') and spec[name]['kind'] in ('svd','pca','center')]
  select[family]=options[0]
 exp=p.export_processed(c,select,spec,np.ones(n,bool),hosts[:130],chunk=48)
 print('exported',exp)
 for family in select:
  m=np.load(exp/family.lower().replace('-','_')/'vectors.npy',mmap_mode='r')
  assert m.shape[0]==n and np.isfinite(m).all()
 exp2=p.export_processed(c,select,spec,np.ones(n,bool),hosts[:130],chunk=48)
 assert exp2==exp
 verification=p.verify_processed(c)
 assert (verification[['nonfinite','zero','nonunit']]==0).all().all()
 assert (verification.rows==n).all()
 print('SMOKE PASS')

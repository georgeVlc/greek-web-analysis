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

 from pathlib import Path
 import os, json, ast
 from IPython.display import display
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 notebook=json.loads((Path(__file__).resolve().parents[1]/'notebooks/03_preprocessing_full_audit.ipynb').read_text())
 previous=Path.cwd();os.chdir(root)
 try:
  ns={'__builtins__':__builtins__}
  for i,cell in enumerate(notebook['cells']):
   if cell['cell_type']!='code':continue
   code=''.join(cell['source'])
   if 'FIT_N=2400' in code:
    code=code.replace('FIT_N=2400; TUNE_N=600; VALID_N=600','FIT_N=130; TUNE_N=100; VALID_N=65')
    code=code.replace('GEOMETRY_N=850; PCA_SVD_CAP=512; RANKS=(64,128,256)',
                      'GEOMETRY_N=50; PCA_SVD_CAP=12; RANKS=(4,8)')
    code=code.replace('K_GRID=(12,24,40); REPEATS=4','K_GRID=(3,5); REPEATS=2')
    code=code.replace('RUN_TSNE=True','RUN_TSNE=False')
   if 'max_bucket=150' in code:
    code=code.replace('max_bucket=150','max_bucket=1000')
   print('RUN NOTEBOOK CELL',i,flush=True)
   exec(compile(code, f'nb-cell-{i}','exec'),ns)
  assert all(k in ns for k in ('qc','pairs','views','grid','choices','sensitivity','heldout'))
  control=ns['sensitivity'].query("policy == 'all' and outlier_frac == 0")
  assert len(control)==3 and (abs(control['delta_silhouette'])<1e-8).all()
  print('NOTEBOOK SMOKE PASS',flush=True)
 finally: os.chdir(previous)

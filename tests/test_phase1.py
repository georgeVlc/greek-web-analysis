import gzip
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import types
from types import SimpleNamespace

SCRIPT = Path(__file__).parents[1] / 'scripts' / 'partb_corpus.py'
spec = importlib.util.spec_from_file_location('partb_corpus', SCRIPT)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def install_psl_stub(monkeypatch):
    class Extract:
        def __init__(self, **kw):pass
        def __call__(self, domain):
            parts=domain.split('.')
            suffix='.'.join(parts[-2:]) if domain.endswith('.com.gr') else parts[-1]
            return SimpleNamespace(domain=parts[-3] if suffix=='com.gr' else parts[-2], suffix=suffix)
    monkeypatch.setitem(sys.modules,'tldextract',SimpleNamespace(TLDExtract=Extract))


def create_inventory(tmp_path,monkeypatch):
    install_psl_stub(monkeypatch)
    shared=tmp_path/'shared';shared.mkdir()
    (shared/'team1.txt').write_text('https://www.alpha.gr/path\nalpha.gr\nwww.delta.com.gr\nBAD@foo\n',encoding='utf-8')
    (shared/'team2.txt').write_text('alpha.gr\nbeta.gr\ngamma.gr\n',encoding='utf-8')
    db=tmp_path/'corpus.sqlite3'
    p.ingest(SimpleNamespace(shared=str(shared), db=str(db),seed=123,sample_size=0))
    return db


def test_inventory_and_reuse(tmp_path,monkeypatch):
    db=create_inventory(tmp_path,monkeypatch)
    with p.open_read(str(db)) as conn:
        assert conn.execute('select count(*) from domains').fetchone()[0]==4
        assert conn.execute('select raw_lines,invalid_lines,duplicate_lines from source_files where source="team1.txt"').fetchone()==(4,1,1)
        assert conn.execute("select count(*) from memberships where source='team2.txt'").fetchone()[0]==3
    src=tmp_path/'partA.sqlite3'
    with sqlite3.connect(src) as conn:
        conn.execute('create table domains(domain text, homepage_text blob, homepage_url text)')
        conn.execute('insert into domains values(?,?,?)',('alpha.gr',gzip.compress(('Ελλάδα υπηρεσίες κοινότητα επιστήμη ' * 20).encode()),'https://alpha.gr/'))
        conn.execute('insert into domains values(?,?,?)',('unrelated.gr',gzip.compress(('other text '*40).encode()),'https://unrelated.gr/'))
    p.reuse(SimpleNamespace(db=str(db),part_a_db=str(src),min_words=30))
    with p.open_read(str(db)) as conn:
        assert conn.execute('select count(*) from pages').fetchone()[0]==1
        assert conn.execute('select origin from pages').fetchone()[0]=='part_a_cache'
    target=tmp_path/'all.jsonl.gz'
    p.export(SimpleNamespace(db=str(db),out=str(target),max_pages=4,chars_per_page=1000,only_with_text=False,include_page_details=False))
    with gzip.open(target,'rt',encoding='utf-8') as f:
        rows=[json.loads(line) for line in f]
    assert len(rows)==4 and sum(bool(row['text']) for row in rows)==1
    p.report(SimpleNamespace(db=str(db),out=str(tmp_path/'eda'),figures=True))
    assert (tmp_path/'eda'/'report.json').is_file()
    assert len(list((tmp_path/'eda').glob('*.png')))==5


def test_live_internal_and_links(tmp_path,monkeypatch):
    db=create_inventory(tmp_path,monkeypatch)
    html='''<html><body><nav>Navigation contact</nav><main>Ελλάδα Ελληνικά πολιτισμός ιστορία κοινότητα πολιτισμός Ελλάδα Πολιτιστικός Ελληνικός οργάνωση ιστορία δράσεις υπηρεσίες εδώ για εμάς και νέα</main>
      <a href="/about">Ποιοι είμαστε</a><a href="/services">Υπηρεσίες</a><a href="https://beta.gr/">Partner</a></body></html>'''
    inner='<html><body><main>'+('Ελληνικά νέα ιστορία και πολιτισμός ' * 18)+'</main></body></html>'
    def fake_fetch(session,url,host,agent,rules,timeout,max_bytes):
        if 'about' in url or 'services' in url:return inner,url,None
        return html,url,None
    monkeypatch.setattr(p,'robots',lambda *args:(None,None))
    monkeypatch.setattr(p,'fetch_html',fake_fetch)
    args=SimpleNamespace(user_agent='TestBot (+mailto:valid@example.org)',pages_per_site=3,workers=2,min_free_gb=0,
                         max_sites=1,timeout=10,max_html_mb=2,site_delay=0,min_words=10,progress_every=1,capture_links=True,db=str(db))
    p.crawl(args)
    with p.open_read(str(db)) as conn:
        assert conn.execute('select count(*) from pages').fetchone()[0]>=2
        assert conn.execute('select count(*) from links').fetchone()[0]==1
        assert conn.execute("select count(*) from domains where crawl_status='done'").fetchone()[0]==1


def test_name_variants(tmp_path,monkeypatch):
    install_psl_stub(monkeypatch)
    db=tmp_path/'db.sqlite'
    d=p.connect(str(db))
    for i,host in enumerate(('alpha.gr','alphaa.gr','something.gr','beta.gr')):
        d.execute('INSERT INTO domains (host,registrable_domain,tld,sample_rank) VALUES (?,?,?,?)',(host,host,'gr',str(i)))
    d.commit();d.close()
    out=tmp_path/'variants.tsv'
    p.name_near_duplicates(SimpleNamespace(db=str(db),out=str(out),window=20,max_distance=1))
    assert 'alpha.gr' in out.read_text()

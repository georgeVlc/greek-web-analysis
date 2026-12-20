"""Step 5 human review packet: build an offline HTML review page and merge its export.

    uv run python scripts/partb_step5_review_packet.py build
    uv run python scripts/partb_step5_review_packet.py merge path/to/step5_team_review.csv

`build` reads output/partb/llm_cluster_analysis/ (human_review.csv as written by notebook 06,
evidence_excerpts_PRIVATE.csv, distinctive_terms_SAMPLED.csv) and writes review_packet.html
next to them. The page contains private hostnames: keep it local, do not publish it.
Decisions autosave in the browser; "Export CSV" downloads step5_team_review.csv.

`merge` copies only the rows the reviewer ticked as checked into human_review.csv, marks them
team_verification_status=verified, and backs the old sheet up first. Rerun notebook 06 afterwards.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/partb/llm_cluster_analysis'
HEADLINE = 'formal__e5__birch'
DECISIONS = ['accepted', 'corrected', 'rejected_mixed', 'insufficient']
ERROR_TYPES = ['overgeneralized', 'overspecific', 'mixed_topics', 'boilerplate_or_style', 'ignored_boundary',
               'unsupported_or_invented', 'ambiguous_archive', 'generation_failure', 'other']
EDIT_COLS = ['review_status', 'error_type', 'final_name_en', 'final_name_el', 'final_summary_en',
             'correction_reason']
ROLE_ORDER = {'central': 0, 'random': 1, 'boundary': 2, 'challenge': 3}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, dtype=str, keep_default_na=False)


def tier(r) -> int:
    if str(r.get('needs_rereview', '')).lower() == 'true':
        return 1
    return 2 if r['catalog'] == HEADLINE else 3


def build() -> Path:
    review = read('human_review.csv')
    review['cluster'] = review.cluster.astype(int)
    ev = read('evidence_excerpts_PRIVATE.csv')
    ev['cluster'] = ev.cluster.astype(int)
    terms = read('distinctive_terms_SAMPLED.csv')
    terms['cluster'] = terms.cluster.astype(int)
    terms['rank'] = terms['rank'].astype(int)
    review['tier'] = review.apply(tier, axis=1)
    review['_n'] = review.n_sites.astype(int)
    review = review.sort_values(['tier', 'catalog', '_n'], ascending=[True, True, False])

    cards = []
    for r in review.to_dict('records'):
        k, c = r['catalog'], r['cluster']
        e = ev[(ev.catalog == k) & (ev.cluster == c)].copy()
        e['_o'] = e.role.map(ROLE_ORDER)
        e = e.sort_values(['_o', 'evidence_id'])
        t = terms[(terms.catalog == k) & (terms.cluster == c)].sort_values('rank').term.head(12).tolist()
        flagged = r['tier'] == 1
        cards.append({
            'key': f'{k}|{c}', 'catalog': k, 'cluster': c, 'n_sites': int(r['n_sites']), 'tier': int(r['tier']),
            'flagged': flagged,
            'model': {f: r.get(f, '') for f in ('model_proposal_en', 'model_proposal_el', 'model_summary',
                                                'model_coherence', 'model_confidence', 'support_ids',
                                                'counterexample_ids', 'selected_pass', 'initial_name_en',
                                                'automated_check_pass', 'automated_errors', 'parse_method')},
            'ai': {f: r.get(f, '') for f in EDIT_COLS + ['model_proposal_at_review']},
            # Flagged rows: the AI draft was written while Qwen's proposal was invisible, so decision and
            # error type start blank and must be chosen again. Everything else starts from the AI draft.
            'init': {f: ('' if flagged and f in ('review_status', 'error_type') else r.get(f, ''))
                     for f in EDIT_COLS},
            'terms': t,
            'evidence': [{'id': x.evidence_id, 'role': x.role, 'host': x.host, 'title': x.title,
                          'text': x.text} for x in e.itertuples()],
        })

    page = TEMPLATE.replace('__DATA__', json.dumps(cards, ensure_ascii=False).replace('</', '<\\/'))
    page = page.replace('__DECISIONS__', json.dumps(DECISIONS)).replace('__ERRORS__', json.dumps(ERROR_TYPES))
    page = page.replace('__BUILT__', html.escape(dt.datetime.now().strftime('%Y-%m-%d %H:%M')))
    path = OUT / 'review_packet.html'
    path.write_text(page, encoding='utf-8')
    counts = review.tier.value_counts().sort_index().to_dict()
    print(f'Wrote {path}  ({len(cards)} clusters; by tier: {counts})')
    return path


def merge(export: Path) -> None:
    sheet_path = OUT / 'human_review.csv'
    sheet = read('human_review.csv')
    new = pd.read_csv(export, dtype=str, keep_default_na=False)
    need = {'catalog', 'cluster', 'checked', 'reviewer', *EDIT_COLS}
    if missing := need - set(new.columns):
        sys.exit(f'Export is missing columns: {sorted(missing)}')
    new = new[new.checked.str.lower() == 'true']
    problems = []
    for r in new.itertuples():
        tag = f'{r.catalog} cluster {r.cluster}'
        if r.review_status not in DECISIONS:
            problems.append(f'{tag}: decision must be one of {DECISIONS}')
        if r.review_status == 'corrected' and not r.final_name_en.strip():
            problems.append(f'{tag}: corrected needs a final English name')
        if r.review_status != 'accepted' and r.error_type not in ERROR_TYPES:
            problems.append(f'{tag}: non-accepted decisions need an error type')
        if r.error_type and r.error_type not in ERROR_TYPES:
            problems.append(f'{tag}: unknown error type {r.error_type!r}')
        if not r.reviewer.strip():
            problems.append(f'{tag}: reviewer initials missing')
    if problems:
        sys.exit('Nothing merged. Fix these in the page and export again:\n  ' + '\n  '.join(problems))

    stamp = dt.datetime.now().strftime('%Y%m%d-%H%M%S')
    backup = OUT / f'human_review_BEFORE_TEAM_MERGE_{stamp}.csv'
    shutil.copy2(sheet_path, backup)
    idx = sheet.set_index(['catalog', 'cluster']).index
    for col in ('model_proposal_at_review', 'reviewer', 'review_date', 'team_verification_status', 'review_stage'):
        if col not in sheet:
            sheet[col] = ''
    merged = 0
    for r in new.itertuples():
        hit = (sheet.catalog == r.catalog) & (sheet.cluster == str(r.cluster))
        if hit.sum() != 1:
            sys.exit(f'{r.catalog} cluster {r.cluster} not found exactly once in human_review.csv')
        for col in EDIT_COLS:
            sheet.loc[hit, col] = getattr(r, col).strip()
        sheet.loc[hit, 'reviewer'] = r.reviewer.strip()
        sheet.loc[hit, 'review_date'] = dt.date.today().isoformat()
        sheet.loc[hit, 'team_verification_status'] = 'verified'
        sheet.loc[hit, 'review_stage'] = 'team_verified'
        sheet.loc[hit, 'model_proposal_at_review'] = sheet.loc[hit, 'model_proposal_en']
        merged += 1
    sheet.to_csv(sheet_path, index=False)
    print(f'Merged {merged} verified clusters into {sheet_path} (backup: {backup.name}).')
    print('Now rerun notebook 06 so the catalog, figures and completion table pick them up.')


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Step 5 cluster review</title>
<style>
:root{--ink:#1d3043;--muted:#5d7180;--line:#d9e2e7;--bg:#f6f8f9;--warn:#b45309;--ok:#0f766e}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;color:var(--ink);background:var(--bg)}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:10px 18px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0 12px 0 0}header label{color:var(--muted)}
input,select,textarea{font:inherit;color:inherit;border:1px solid #b9c7cf;border-radius:5px;padding:4px 6px;background:#fff}
button{font:inherit;border:1px solid var(--ok);background:var(--ok);color:#fff;border-radius:5px;padding:5px 12px;cursor:pointer}
button.ghost{background:#fff;color:var(--ok)}
main{max-width:1250px;margin:0 auto;padding:14px 18px 80px}
details.guide{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px 16px;margin-bottom:14px}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;margin:14px 0;padding:14px 16px}
.card.done{border-left:5px solid var(--ok)}.card.flag{border-top:4px solid var(--warn)}
.head{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}.head h2{font-size:15px;margin:0}
.pill{font-size:12px;border-radius:99px;padding:1px 8px;background:#e8eef1;color:var(--muted)}
.pill.warn{background:#fdf0e1;color:var(--warn)}.pill.ok{background:#e0f2ef;color:var(--ok)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px}
.box{border:1px solid var(--line);border-radius:6px;padding:8px 10px}.box h3{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:0 0 4px}
.muted{color:var(--muted)}.err{color:#9f1239;font-size:12px}
table{border-collapse:collapse;width:100%;margin-top:10px;font-size:13px}td,th{border-top:1px solid var(--line);padding:5px 6px;vertical-align:top;text-align:left}
td.id{white-space:nowrap;font-weight:600}td.role{white-space:nowrap;color:var(--muted)}tr.challenge td{background:#fafbfc}
.form{display:grid;grid-template-columns:150px 1fr;gap:6px 10px;margin-top:12px;align-items:start}
.form textarea{width:100%;min-height:44px}.form input[type=text]{width:100%}
.warnbox{background:#fdf6ec;border:1px solid #f3d9b5;border-radius:6px;padding:6px 10px;margin-top:8px;font-size:13px}
</style></head><body>
<header><h1>Step 5 cluster review</h1>
<label>Your initials <input id="who" size="5"></label>
<label>Show <select id="filter"><option value="todo">not yet checked</option><option value="1">Tier 1: re-review</option><option value="2">Tier 2: E5 BIRCH</option><option value="3">Tier 3: other catalogs</option><option value="all">all</option></select></label>
<span id="progress" class="muted"></span>
<button id="export">Export CSV</button><span class="muted">built __BUILT__ · autosaves in this browser</span></header>
<main>
<details class="guide" open><summary><b>How to review (read once)</b></summary>
<ol>
<li><b>Order.</b> Tier 1 first (Qwen's proposal was invisible when the AI draft was written; decision and error type are blank on purpose), then Tier 2 (the formal E5 BIRCH partition, the headline catalog), then Tier 3 if time allows.</li>
<li><b>Read before judging.</b> Read Qwen's name and summary, then the evidence: T = 4 central, R = 3 random, B = 3 boundary-like, X = 4 challenge sites (only shown to Qwen on pass 2). Judge mainly from T and R; B and X are expected to include outliers.</li>
<li><b>Decide on Qwen's proposal</b>, not on the AI draft:
<ul><li><b>accepted</b>: the name describes most (roughly 5+ of the 7) T and R sites and is neither too broad nor too narrow. You may still polish the wording in Final name.</li>
<li><b>corrected</b>: there is one clear subject but Qwen named it wrongly, too broadly or too narrowly. Write the correct name.</li>
<li><b>rejected_mixed</b>: no single subject covers most T and R sites. Give a descriptive "Mixed: …" name.</li>
<li><b>insufficient</b>: most excerpts are empty, placeholders or unreadable.</li></ul></li>
<li><b>Error type</b> (required unless accepted): the main way Qwen was wrong. Use <i>generation_failure</i> only if Qwen produced no usable name; use <i>unsupported_or_invented</i> only if Qwen claimed something the excerpts do not show.</li>
<li><b>Reason</b>: one sentence citing evidence IDs, e.g. "T01–T04 and R01/R02 are sports clubs; B02 is a casino outlier". The AI draft's reason is pre-filled: edit it so it states what <i>you</i> saw. Delete any "AUTOMATED CHECK FAILED" tail.</li>
<li><b>Greek name</b>: check it is natural Greek; Qwen's Greek is often wrong (e.g. "Εθελονικά" for online casinos).</li>
<li>Do <b>not</b> consult the Step 4 annotation labels. Tick <b>checked</b> only when you have read the evidence yourself. Unticked rows are not merged.</li>
<li>Click <b>Export CSV</b> whenever you stop (it downloads <code>step5_team_review.csv</code>) and hand the file over for merging.</li>
</ol></details>
<div id="cards"></div></main>
<script>
const DATA=__DATA__, DECISIONS=__DECISIONS__, ERRORS=__ERRORS__, STORE='step5-review-v1';
const state=JSON.parse(localStorage.getItem(STORE)||'{}');
const who=document.getElementById('who'); who.value=localStorage.getItem(STORE+'-who')||'';
who.oninput=()=>{localStorage.setItem(STORE+'-who',who.value);progress()};
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const get=d=>state[d.key]||(state[d.key]={...d.init,checked:false});
const save=()=>localStorage.setItem(STORE,JSON.stringify(state));
const opts=(list,v)=>'<option value=""></option>'+list.map(x=>`<option${x===v?' selected':''}>${x}</option>`).join('');
function card(d){
  const s=get(d), m=d.model, a=d.ai;
  const ev=d.evidence.map(e=>`<tr class="${e.role}"><td class="id">${esc(e.id)}</td><td class="role">${esc(e.role)}</td><td><b>${esc(e.title)}</b> <span class="muted">${esc(e.host)}</span><br>${esc(e.text)}</td></tr>`).join('');
  const p1=m.initial_name_en&&m.initial_name_en!==m.model_proposal_en?`<div class="muted">Pass 1 name: ${esc(m.initial_name_en)}</div>`:'';
  return `<section class="card${s.checked?' done':''}${d.flagged?' flag':''}" data-key="${esc(d.key)}">
  <div class="head"><h2>${esc(d.catalog)} · cluster ${d.cluster}</h2><span class="pill">${d.n_sites.toLocaleString()} sites</span>
  <span class="pill${d.tier===1?' warn':''}">Tier ${d.tier}</span>${s.checked?'<span class="pill ok">checked</span>':''}</div>
  ${d.flagged?`<div class="warnbox">The AI draft below was written when this proposal was <b>not visible</b> (parser bug). It said: <b>${esc(a.review_status)}</b> / ${esc(a.error_type)}. Decide again from the evidence.</div>`:''}
  <div class="grid"><div class="box"><h3>Qwen proposal (pass ${esc(m.selected_pass)})</h3>
   <b>${esc(m.model_proposal_en)||'<i>none</i>'}</b> · ${esc(m.model_proposal_el)}<br>${esc(m.model_summary)}
   <div class="muted">coherence ${esc(m.model_coherence)||'?'} · confidence ${esc(m.model_confidence)||'?'} · supports ${esc(m.support_ids)} · counter ${esc(m.counterexample_ids)}</div>${p1}
   ${m.automated_check_pass==='True'?'':`<div class="err">Automated check failed: ${esc(m.automated_errors)}</div>`}</div>
  <div class="box"><h3>Sampled distinctive terms</h3>${esc(d.terms.join(', '))}
   <h3 style="margin-top:8px">AI draft (unverified)</h3>${esc(a.review_status)} · ${esc(a.final_name_en)}<br><span class="muted">${esc(a.correction_reason)}</span></div></div>
  <table><tbody>${ev}</tbody></table>
  <div class="form">
   <label>Decision</label><select data-f="review_status">${opts(DECISIONS,s.review_status)}</select>
   <label>Error type</label><select data-f="error_type">${opts(ERRORS,s.error_type)}</select>
   <label>Final name (EN)</label><input type="text" data-f="final_name_en" value="${esc(s.final_name_en)}">
   <label>Final name (EL)</label><input type="text" data-f="final_name_el" value="${esc(s.final_name_el)}">
   <label>Final summary (EN)</label><textarea data-f="final_summary_en">${esc(s.final_summary_en)}</textarea>
   <label>Reason (cite IDs)</label><textarea data-f="correction_reason">${esc(s.correction_reason)}</textarea>
   <label></label><label><input type="checkbox" data-f="checked"${s.checked?' checked':''}> <b>checked</b>: I read the evidence and this decision is mine</label>
  </div></section>`;}
function problems(d){const s=get(d),p=[];
  if(!DECISIONS.includes(s.review_status))p.push('choose a decision');
  if(s.review_status==='corrected'&&!s.final_name_en.trim())p.push('corrected needs a final name');
  if(s.review_status&&s.review_status!=='accepted'&&!s.error_type)p.push('choose an error type');return p;}
function render(){const f=document.getElementById('filter').value;
  document.getElementById('cards').innerHTML=DATA.filter(d=>f==='all'||(f==='todo'?!get(d).checked:String(d.tier)===f)).map(card).join('')||'<p class="muted">Nothing left in this view.</p>';progress();}
function progress(){const done=DATA.filter(d=>get(d).checked);const by=t=>`${done.filter(d=>d.tier===t).length}/${DATA.filter(d=>d.tier===t).length}`;
  document.getElementById('progress').textContent=`checked: Tier 1 ${by(1)} · Tier 2 ${by(2)} · Tier 3 ${by(3)}`;}
document.getElementById('cards').addEventListener('change',ev=>{const el=ev.target,f=el.dataset.f;if(!f)return;
  const card=el.closest('.card'),d=DATA.find(x=>x.key===card.dataset.key),s=get(d);
  if(f==='checked'){const p=problems(d);if(el.checked&&p.length){alert('Before ticking: '+p.join('; '));el.checked=false;return;}
    if(el.checked&&!who.value.trim()){alert('Enter your initials at the top first.');el.checked=false;return;}
    s.checked=el.checked;s.reviewer=who.value.trim();save();card.classList.toggle('done',el.checked);progress();return;}
  s[f]=el.value;if(s.checked){s.checked=false;card.classList.remove('done');}save();progress();});
document.getElementById('cards').addEventListener('input',ev=>{const f=ev.target.dataset.f;if(!f||f==='checked')return;
  const card=ev.target.closest('.card'),d=DATA.find(x=>x.key===card.dataset.key);get(d)[f]=ev.target.value;save();});
document.getElementById('filter').onchange=render;
document.getElementById('export').onclick=()=>{const cols=['catalog','cluster','checked','reviewer','review_status','error_type','final_name_en','final_name_el','final_summary_en','correction_reason'];
  const q=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
  const rows=DATA.map(d=>{const s=get(d);return [d.catalog,d.cluster,s.checked?'true':'false',s.reviewer||'',s.review_status,s.error_type,s.final_name_en,s.final_name_el,s.final_summary_en,s.correction_reason].map(q).join(',')});
  const blob=new Blob(['\ufeff'+cols.join(',')+'\n'+rows.join('\n')+'\n'],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='step5_team_review.csv';a.click();};
render();
</script></body></html>
"""

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('build')
    m = sub.add_parser('merge')
    m.add_argument('export', type=Path)
    a = ap.parse_args()
    build() if a.cmd == 'build' else merge(a.export)

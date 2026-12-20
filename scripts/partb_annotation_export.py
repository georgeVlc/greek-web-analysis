#!/usr/bin/env python3
"""Step 4: export frozen 200-site annotation packet and independent calibration sample.

Uses the project's EXISTING `annotate` manifest split, not a new random holdout.
Does not inspect, choose, or modify any algorithmic cluster assignments.

From repository root:
    uv run python scripts/partb_annotation_export.py

Outputs under output/partb/ground_truth/ (never overwrites existing files without --force).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sqlite3
import zlib
from collections import defaultdict
from pathlib import Path

import pandas as pd

DEFAULT_SEED = 20261220
MAX_PAGES = 4
MAX_WORDS = 1000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def csv_save(path: Path, columns: list[str], rows: list[dict]):
    with path.open('w', encoding='utf-8-sig', newline='') as dst:
        writer = csv.DictWriter(dst, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_saved_pages(dbfile: Path, hosts: list[str]) -> dict[str, list[dict]]:
    """Same zlib-compressed SQLite pages used by the representation exporter."""
    collected: dict[str, list[dict]] = defaultdict(list)
    connection = sqlite3.connect(dbfile.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        for start in range(0, len(hosts), 180):
            batch = hosts[start:start + 180]
            placeholders = ','.join('?' for _ in batch)
            query = (
                'SELECT host,url,is_home,words,text_hash,title,payload FROM pages '
                f'WHERE host IN ({placeholders}) '
                'ORDER BY host,is_home DESC,words DESC,url'
            )
            for host, url, is_home, words, text_hash, title, payload in connection.execute(query, batch):
                try:
                    body = zlib.decompress(payload).decode('utf-8', errors='replace')
                except (zlib.error, TypeError) as exc:
                    raise RuntimeError(f'Cannot decode saved page for {host}: {url}') from exc
                collected[host].append(dict(url=url, is_home=bool(is_home), words=words,
                                            digest=text_hash, title=title or '', body=body))
    finally:
        connection.close()
    result = {}
    for host in hosts:
        unique, seen_hashes = [], set()
        for page in collected[host]:
            if page['digest'] in seen_hashes:
                continue
            seen_hashes.add(page['digest'])
            unique.append(page)
            if len(unique) == MAX_PAGES:
                break
        result[host] = unique
    return result


def build_document(pages: list[dict], maximum_words: int) -> tuple[str, int, list[str]]:
    """Equal page budget, homepage first, then longest distinct saved pages.

    This is fixed independently of TF-IDF/E5/Qwen selection and cluster labels.
    Page titles are retained; URLs and hosts are excluded from annotation text.
    """
    quotas = [maximum_words // len(pages) for _ in pages]
    for idx in range(maximum_words % max(len(pages), 1)):
        quotas[idx] += 1
    # Redistribute unused capacity when a page is shorter than its quota.
    per_page = [re.sub(r'\s+', ' ', p['body']).strip().split() for p in pages]
    used = [min(len(parts), quota) for parts, quota in zip(per_page, quotas)]
    remaining = maximum_words - sum(used)
    while remaining > 0:
        active = [i for i, parts in enumerate(per_page) if used[i] < len(parts)]
        if not active:
            break
        gave = 0
        for i in active:
            if not remaining:
                break
            used[i] += 1
            remaining -= 1
            gave += 1
        if not gave:
            break
    sections = []
    for i, (page, words, count) in enumerate(zip(pages, per_page, used), start=1):
        if count == 0:
            continue
        title = re.sub(r'\s+', ' ', page['title']).strip()[:200]
        header = f'PAGE {i} ({"homepage" if page["is_home"] else "internal page"})'
        if title:
            header += f' | Title: {title}'
        sections.append(f'{header}\n{" ".join(words[:count])}')
    return '\n\n'.join(sections), sum(used), [p['url'] for p in pages]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--calibration-count', type=int, default=40)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--max-words', type=int, default=MAX_WORDS)
    parser.add_argument('--force', action='store_true', help='Replace previously exported packet (only before annotation begins!)')
    args = parser.parse_args()
    root = args.repo_root.resolve()
    source = root / 'output/partb'
    manifest_path = source / 'preprocessing_v2/final/retained_manifest.csv'
    mapping_path = source / 'preprocessing_v2/final/row_mapping.csv'
    rep_manifest_metadata = source / 'representations/manifest.json'
    db_path = source / 'site_text.sqlite3'
    out = source / 'ground_truth'
    assert 1 <= args.calibration_count <= 1000
    assert args.max_words >= 100

    for path in (manifest_path, mapping_path, db_path, rep_manifest_metadata):
        if not path.is_file():
            raise FileNotFoundError(f'Required source missing: {path}')

    retained = pd.read_csv(manifest_path)
    mapping = pd.read_csv(mapping_path)
    required_fields = {'host', 'split'}
    if not required_fields.issubset(retained.columns) or not {'host', 'processed_row'}.issubset(mapping.columns):
        raise ValueError(f'Unexpected CSV columns: retained={list(retained)}, mapping={list(mapping)}')
    if retained['host'].duplicated().any() or mapping['host'].duplicated().any():
        raise ValueError('Host IDs must be unique')
    if not retained['host'].equals(mapping['host']):
        raise ValueError('Manifest and clustering row mapping are not aligned')
    if retained['split'].isna().any():
        raise ValueError('Manifest has missing split values')
    annotation_sites = retained.loc[retained['split'] == 'annotate'].copy()
    if len(annotation_sites) != 200:
        raise ValueError(f'Expected exactly 200 frozen annotate sites, found {len(annotation_sites)}. '
                         'Do not sample new annotation sites.')
    if 'rank' in annotation_sites:
        annotation_sites = annotation_sites.sort_values(['rank', 'host'])
    else:
        annotation_sites = annotation_sites.sort_values('host')
    calibration_pool = sorted(retained.loc[retained['split'] == 'rest', 'host'].tolist())
    if len(calibration_pool) < args.calibration_count:
        raise ValueError('Insufficient rest-split calibration candidates')
    calibration_hosts = random.Random(args.seed).sample(calibration_pool, args.calibration_count)
    annotation_hosts = annotation_sites['host'].tolist()
    assert not (set(annotation_hosts) & set(calibration_hosts))

    expected_files = ['calibration_40.csv' if args.calibration_count == 40 else f'calibration_{args.calibration_count}.csv',
                      'annotation_sample.csv', 'annotation_keys_PRIVATE.csv',
                      'student_a.csv', 'student_b.csv', 'sampling_protocol.json', 'annotation_guidelines_DRAFT.md']
    if out.exists() and not args.force:
        existing = [str(out / name) for name in expected_files if (out / name).exists()]
        if existing:
            raise FileExistsError('Refusing to overwrite an existing annotation packet. '
                                  'This protects independent annotations. Existing files: ' + ', '.join(existing))
    out.mkdir(parents=True, exist_ok=True)

    pages_by_host = read_saved_pages(db_path, calibration_hosts + annotation_hosts)
    missing = [h for h in calibration_hosts + annotation_hosts if not pages_by_host[h]]
    if missing:
        raise RuntimeError(f'No SQLite pages for {len(missing)} selected hosts; examples: {missing[:5]}')
    indexed_mapping = mapping.set_index('host')
    site_rows, private_rows, calibration_rows = [], [], []
    for idx, host in enumerate(annotation_hosts, 1):
        site_id = f'A{idx:03d}'
        pages = pages_by_host[host]
        document, n_words, urls = build_document(pages, args.max_words)
        site_rows.append(dict(site_id=site_id, saved_pages=len(pages), excerpt_words=n_words,
                              website_text=document))
        private_rows.append(dict(site_id=site_id, host=host,
                                 processed_row=int(indexed_mapping.loc[host, 'processed_row']),
                                 saved_page_urls=' | '.join(urls)))
    for idx, host in enumerate(calibration_hosts, 1):
        site_id = f'C{idx:03d}'
        pages = pages_by_host[host]
        document, n_words, urls = build_document(pages, args.max_words)
        calibration_rows.append(dict(site_id=site_id, host=host, saved_pages=len(pages),
                                     excerpt_words=n_words, page_urls=' | '.join(urls),
                                     website_text=document))

    calibration_name = expected_files[0]
    csv_save(out / calibration_name, ['site_id', 'host', 'saved_pages', 'excerpt_words', 'page_urls', 'website_text'], calibration_rows)
    csv_save(out / 'annotation_sample.csv', ['site_id', 'saved_pages', 'excerpt_words', 'website_text'], site_rows)
    csv_save(out / 'annotation_keys_PRIVATE.csv', ['site_id', 'host', 'processed_row', 'saved_page_urls'], private_rows)
    template_columns = ['site_id', 'primary_topic', 'confidence', 'secondary_topic', 'notes']
    for name in ('student_a.csv', 'student_b.csv'):
        csv_save(out / name, template_columns,
                 [dict(site_id=row['site_id'], primary_topic='', confidence='', secondary_topic='', notes='')
                  for row in site_rows])
    source_metadata = json.loads(rep_manifest_metadata.read_text(encoding='utf-8'))
    frozen_files = {}
    for item in ('runs.csv', 'summary.csv', 'final_choices.csv'):
        file_path = source / 'clustering' / item
        if file_path.is_file():
            frozen_files[item] = sha256_file(file_path)
    protocol = {
        'original_annotation_cohort': 'pre-existing manifest split "annotate"',
        'original_split_seed': source_metadata.get('seed'),
        'original_split_requested': source_metadata.get('requested'),
        'annotation_count': len(site_rows),
        'calibration_pool': 'retained, split == "rest" (excludes development, validation, annotate)',
        'calibration_pool_size': len(calibration_pool),
        'calibration_count': len(calibration_rows),
        'calibration_seed': args.seed,
        'calibration_algorithm': 'random.Random(seed).sample(sorted(rest_hosts), count)',
        'calibration_site_order': 'random draw order',
        'annotation_site_order': 'original rank order (or host fallback)',
        'snippet_policy': f'homepage first + up to {MAX_PAGES - 1} longest distinct saved pages, up to {args.max_words} words total, quotas redistributed',
        'text_source': 'SQLite pages.payload (zlib-compressed), not live website',
        'hostnames_in_annotation_packet': False,
        'cluster_labels_used_in_sampling_or_text': False,
        'retained_manifest_sha256': sha256_file(manifest_path),
        'row_mapping_sha256': sha256_file(mapping_path),
        'step3_summary_hashes_at_export': frozen_files,
        'counts': {'rows_in_final_manifest': len(retained), 'annotation': len(site_rows), 'calibration': len(calibration_rows)},
    }
    (out / 'sampling_protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    guidelines = '''# Step 4 — Annotation guidelines (DRAFT; freeze before labeling)

## Status
This is a protocol scaffold, **not the final taxonomy**. We will derive and freeze the topic definitions using `calibration_40.csv`, **outside** the 200 held-out websites.

## Independent procedure
Both students examine the exact same `annotation_sample.csv` and independently fill their own `student_a.csv` or `student_b.csv`. Do not discuss individual 200-site decisions before both files are completed. Do not inspect algorithmic cluster assignments or predictions.

## Evidence and coding rules
1. Label **the primary subject/purpose of the entire website**, not a single incidental phrase.
2. Use the saved page excerpts as primary evidence. Titles are part of the evidence. Never infer a topic from an unseen cluster ID.
3. Assign **exactly one primary topic** from the finalized codebook; an optional secondary topic is descriptive and will not be used for standard Cohen's kappa/ARI.
4. Use the final codebook's decision rules for shops vs services, platforms vs industries, institutions vs news, and multi-purpose sites.
5. If content is too weak to decide, use a separately defined `INSUFFICIENT` category rather than guessing. Specify whether to include it in the external-validation metric and report the count.
6. Record confidence (high/medium/low) and optional notes. Do not replace uncertain decisions with web search unless both annotators follow the same prespecified policy.

## Agreement, reconciliation and evaluation
Compute raw percentage agreement, Cohen's kappa and the annotator confusion matrix **before** reconciliation. Keep both immutable original annotation files. Resolve disagreements against the fixed codebook and record the reason. Join the final labels to the private site_id→host/processed_row map only **after** decisions are frozen. Report ARI, AMI, homogeneity, completeness, cluster count on 200 sites and coverage for every frozen Step 3 run; do not retune on human labels.

## TODO before independent annotation
- [ ] Examine calibration sites and finalize approximately 8–12 topic definitions, examples and edge cases.
- [ ] Freeze one category code per label, including explicit rules for `OTHER`/`INSUFFICIENT`.
- [ ] Decide what to do when a site could fit multiple categories.
- [ ] Decide whether web lookups are prohibited or allowed under a documented equal-evidence rule.
- [ ] Freeze the codebook version and begin independent annotation.
'''
    (out / 'annotation_guidelines_DRAFT.md').write_text(guidelines, encoding='utf-8')
    print(f'Created annotation packet in {out}')
    print(f'  Reserved annotation sites: {len(site_rows)} (original `annotate` split)')
    print(f'  Random calibration sites:  {len(calibration_rows)} from {len(calibration_pool):,} rest sites; seed {args.seed}')
    print(f'  Shared annotation packet:  annotation_sample.csv')
    print(f'  Private row mapping:       annotation_keys_PRIVATE.csv (DO NOT share with annotators)')
    print(f'  Calibration for codebook:  {calibration_name} (send this file first)')
    print('  Re-run protection: output files will not be overwritten without --force')


if __name__ == '__main__':
    main()

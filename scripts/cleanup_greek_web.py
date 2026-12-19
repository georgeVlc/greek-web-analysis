#!/usr/bin/env python3
"""Conservative, reversible cleanup of the Greek Web analysis repository.

Usage (from the project root):
    python scripts/cleanup_greek_web.py
    python scripts/cleanup_greek_web.py --apply
    python scripts/cleanup_greek_web.py --apply --archive-releases
    python scripts/cleanup_greek_web.py --restore ../greek-web-analysis_cleanup_YYYYMMDD_HHMMSS

Only known generated-output folders and Python/Jupyter caches are considered.
Nothing is permanently deleted; candidates move into a sibling archive.
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

# The source representations and processed matrices are atomic: never inspect
# or prune their interiors, regardless of extensions or filenames.
KEEP_TREES = {
    'output/partb/representations/tfidf',
    'output/partb/representations/dense',
    'output/partb/representations/llm',
    'output/partb/preprocessing_v2/final',
    'output/partb/preprocessing_v2/variance',
}

# Reproducibility inputs, expensive checkpoints, report evidence and
# automatically saved stage-2 comparisons. These are deliberately retained.
KEEP_FILES = {
    'output/partb/representations/manifest.csv',
    'output/partb/representations/manifest.json',
    'output/partb/representations/selected.json',
    'output/partb/representations/selected_llm.json',
    'output/partb/representations/selection_rationale_02d.json',
    'output/partb/representations/02_independent_validation.csv',
    'output/partb/representations/stage2_threeway/matched_kmeans.csv',
    'output/partb/representations/stage2_threeway/matched_kmeans_metadata.json',
    'output/partb/representations/stage2_threeway/matched_scores_presentation.csv',
    'output/partb/representations/stage2_deep_evidence/k12_models.joblib',
    'output/partb/representations/stage2_deep_evidence/k12_models_meta.json',
    'output/partb/representations/stage2_deep_evidence/k12_labels.csv',
    'output/partb/representations/stage2_deep_evidence/k12_distinctive_terms.csv',
    'output/partb/representations/stage2_deep_evidence/cluster_examples_central_random_boundary.csv',
    'output/partb/representations/stage2_deep_evidence/neighbor_overlap_CI.csv',
    'output/partb/representations/stage2_deep_evidence/matched_website_examples.csv',
    'output/partb/representations/stage2_deep_evidence/blind_relevance_review.csv',
    'output/partb/representations/stage2_deep_evidence/blind_review_key.csv',
    'output/partb/preprocessing_v2/quality_flags.csv',
    'output/partb/preprocessing_v2/quality_meta.json',
    'output/partb/preprocessing_v2/placeholder_flags.csv',
    'output/partb/preprocessing_v2/placeholder_meta.json',
    'output/partb/preprocessing_v2/minhash32.npy',
    'output/partb/preprocessing_v2/minhash_progress.json',
    'output/partb/preprocessing_v2/near_pairs.csv',
    'output/partb/preprocessing_v2/near_search_meta.json',
    'output/partb/preprocessing_v2/near_duplicate_review.csv',
    'output/partb/preprocessing_v2/cross_split_exact_duplicates.csv',
    'output/partb/preprocessing_v2/preprocessing_grid.csv',
    'output/partb/preprocessing_v2/grid_config.json',
    'output/partb/preprocessing_v2/feature_choices.csv',
    'output/partb/preprocessing_v2/explained_variance.csv',
    'output/partb/preprocessing_v2/sensitivity.csv',
    'output/partb/preprocessing_v2/validation_diagnostic.csv',
    'output/partb/preprocessing_v2/preprocessing_decision_report.json',
    'output/partb/preprocessing_v2/cluster_central_random_boundary.csv',
    'output/partb/preprocessing_v2/01_feature_distributions.png',
    'output/partb/preprocessing_v2/01_geometry_and_correlations.png',
    'output/partb/preprocessing_v2/02_explained_variance.png',
    'output/partb/preprocessing_v2/03_parameter_screen.png',
    'output/partb/preprocessing_v2/04_outlier_agreement.png',
    'output/partb/preprocessing_v2/05_filter_sensitivity.png',
    'output/partb/preprocessing_v2/06_cluster_overlap.png',
    'output/partb/preprocessing_v2/07_projections.png',
}

# Entire obsolete experiments / materialized figure copies can be archived.
OBSOLETE = [
    'output/partb/clustering_pilot',
    'output/partb/preprocessing_pilot',
    'output/partb/preprocessing_full',
    'output/partb/figures',
]
SCANNED = [
    'output/partb/preprocessing_v2',
    'output/partb/representations',
]
CACHES = [
    '.pytest_cache', '.ruff_cache', '.mypy_cache',
    'scripts/__pycache__', 'tests/__pycache__',
    'notebooks/.ipynb_checkpoints',
]


def verify_project(root):
    must = [
        'pyproject.toml', 'uv.lock',
        'output/partb/domains.sqlite3',
        'output/partb/site_text.sqlite3',
        'output/partb/representations/manifest.csv',
        'output/partb/representations/manifest.json',
        'output/partb/representations/tfidf/progress.json',
        'output/partb/representations/dense/vectors.npy',
        'output/partb/representations/llm/vectors.npy',
        'output/partb/preprocessing_v2/final/COMPLETE.json',
        'output/partb/preprocessing_v2/final/contract.json',
        'output/partb/preprocessing_v2/final/retained_manifest.csv',
        'output/partb/preprocessing_v2/final/row_mapping.csv',
    ]
    missing = [p for p in must if not (root / p).is_file()]
    if not list((root / 'output/partb/representations/tfidf').glob('shard_*.npz')):
        missing.append('output/partb/representations/tfidf/shard_*.npz')
    for family in ('tf_idf', 'e5', 'qwen'):
        d = root / 'output/partb/preprocessing_v2/final' / family
        if not (d / 'transform.joblib').is_file():
            missing.append(f'{d.relative_to(root)}/transform.joblib')
        if not (d / 'vectors.npy').is_file() and not list(d.glob('shard_*.npz')):
            missing.append(f'{d.relative_to(root)}/vectors.npy or shard_*.npz')
    if missing:
        print('ABORT: Missing essential inputs/exports:', file=sys.stderr)
        for p in missing:
            print('  -', p, file=sys.stderr)
        raise SystemExit(2)


def tracked_paths(root):
    try:
        data = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root,
                                       stderr=subprocess.DEVNULL)
        return [s.decode('utf-8', 'surrogateescape') for s in data.split(b'\0') if s]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def candidates(root, archive_releases=False):
    planned = []

    def is_valuable_review(p):
        # Never discard potentially hand-annotated reviews/ground truth.
        s = p.name.lower()
        return p.is_file() and (s.endswith('.csv') or s.endswith('.json')) and any(
            word in s for word in ('review', 'annotat', 'ground_truth', 'ratings'))

    def inspect(p):
        if not p.exists() and not p.is_symlink():
            return
        rel = p.relative_to(root).as_posix()
        if rel in KEEP_TREES or rel in KEEP_FILES or is_valuable_review(p):
            return
        if p.is_symlink():
            print('SKIP symlink:', rel)
            return
        if p.is_dir():
            keep_inside = any(k.startswith(rel + '/') for k in KEEP_FILES | KEEP_TREES)
            # Even in obsolete experiment folders, protect files that may
            # contain manually entered ratings or annotation decisions.
            if not keep_inside:
                keep_inside = any(is_valuable_review(q) for q in p.rglob('*') if q.is_file())
            if keep_inside:
                for child in sorted(p.iterdir()):
                    inspect(child)
                return
        planned.append(p)

    for p in OBSOLETE + SCANNED + CACHES:
        inspect(root / p)
    # Only Python/Jupyter caches in source folders; never touch .git or .venv.
    for base in ('scripts', 'notebooks', 'tests'):
        d = root / base
        if d.is_dir():
            for pattern in ('**/__pycache__', '**/.ipynb_checkpoints'):
                for path in d.glob(pattern):
                    inspect(path)
    if archive_releases:
        inspect(root / 'release-assets')
    # Deduplicate nested paths and avoid planning a child of a moved directory.
    result = []
    for p in sorted(set(planned), key=lambda x: (len(x.parts), str(x))):
        if not any(parent in result for parent in p.parents):
            result.append(p)
    return sorted(result)


def approximate_bytes(p):
    if p.is_file():
        return p.stat().st_size
    result = 0
    for base, _, filenames in os.walk(p):
        for name in filenames:
            f = Path(base) / name
            if not f.is_symlink():
                try:
                    result += f.stat().st_size
                except FileNotFoundError:
                    pass
    return result


def restore(root, archive):
    manifest_path = archive / 'CLEANUP_MANIFEST.json'
    manifest = json.loads(manifest_path.read_text())
    if Path(manifest['project']).resolve() != root:
        raise SystemExit('ABORT: Archive belongs to a different project root')
    for rel in reversed(manifest['moved']):
        src, dest = archive / rel, root / rel
        if dest.exists() or dest.is_symlink():
            print('SKIP (destination already exists):', rel)
        elif src.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
            print('Restored:', rel)
    print('Restoration finished. Any conflicts were kept in the archive.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apply', action='store_true', help='Move candidates into an archive; default is dry run')
    ap.add_argument('--archive-releases', action='store_true', help='Also archive original release tarballs (downloadable copies)')
    ap.add_argument('--restore', type=Path, help='Restore a specific sibling cleanup archive')
    args = ap.parse_args()
    root = Path.cwd().resolve()
    if args.restore:
        restore(root, args.restore.expanduser().resolve())
        return
    verify_project(root)
    plan = candidates(root, args.archive_releases)
    tracked = tracked_paths(root)
    unsafe = [str(p.relative_to(root)) for p in plan
              if any(t == str(p.relative_to(root)) or
                     t.startswith(str(p.relative_to(root)) + '/') for t in tracked)]
    if unsafe:
        raise SystemExit('ABORT: Cleanup would move Git-tracked paths:\n  ' +
                         '\n  '.join(unsafe) + '\nUse git status and resolve tracking first.')
    size = sum(approximate_bytes(p) for p in plan)
    print(f'{"APPLY" if args.apply else "DRY RUN"}: {len(plan)} paths, ~{size / 2**20:.1f} MiB')
    for p in plan:
        print('  ARCHIVE', p.relative_to(root))
    if not args.apply:
        print('\nNo files moved. Run with --apply to archive these paths.')
        return
    timestamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    archive = root.parent / f'{root.name}_cleanup_{timestamp}'
    if archive.exists():
        raise SystemExit(f'ABORT: Archive already exists: {archive}')
    archive.mkdir(parents=True)
    moved = []
    try:
        for p in plan:
            rel = p.relative_to(root)
            dest = archive / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise RuntimeError(f'Archive collision: {rel}')
            p.rename(dest)  # Atomic on same filesystem; no deletion.
            moved.append(rel.as_posix())
    finally:
        (archive / 'CLEANUP_MANIFEST.json').write_text(
            json.dumps({'project': str(root), 'moved': moved,
                        'created': timestamp}, indent=2))
    print(f'\nMoved {len(moved)} paths safely into: {archive}')
    print('Restore if necessary:')
    print(f'  python scripts/cleanup_greek_web.py --restore "{archive}"')


if __name__ == '__main__':
    main()

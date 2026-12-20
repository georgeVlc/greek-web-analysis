# Greek Web — Assignment II, Part B

Phase 1: a disk-backed, reproducible corpus of the shared Greek-web domain lists, collected website text and exploratory analysis.

## Setup

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and a C++ compiler, because `hnswlib` is built from source during `uv sync`. On Ubuntu or WSL: `sudo apt install build-essential`.

```bash
# Run from the extracted greek-web-partb directory
uv sync
uv run python -m ipykernel install --user --name greek-web-partb --display-name "Greek Web Part B (uv)"
```

The notebook is `notebooks/01_corpus_eda.ipynb`. Open it using `uv run jupyter lab`, then select **Greek Web Part B (uv)** as the kernel. Running the notebook does not scrape the web; it reads small SQL aggregates from the corpus database.

## 1. Domain lists

Put **every team's .txt file** in `data/`, including any numbered splits. Files may also be in subfolders. Each input line should contain one domain; the parser also recognizes `https://...` URLs and normalizes them. It keeps source-file attribution. Do not copy Part A exports into `data/` unless they really are the team's contribution to the official shared repository.

```bash
uv run python scripts/partb_corpus.py ingest --shared data --db output/partb/corpus.sqlite3
```

The default is the **full domain set**. In the event that the full dataset is too large to scrape, choose a fixed-seed, uniformly hash-ranked random subset *of all deduplicated domains*:

```bash
uv run python scripts/partb_corpus.py ingest --shared data --sample-size 50000
```

Do not do this until all lists have been imported; report the number of unique domains and the selected fraction. To change the sample size later, rerun `ingest` with the same seed. Input-file ingestion commits every 5,000 lines; if interrupted, rerunning resumes at the last committed line.

Each original domain appears once in `domains` after case, IDNA, trailing-dot and `www.` normalization. Other subdomains are retained as separate host identities, since they may represent genuinely different websites. The Public Suffix List is bundled via `tldextract` and the extractor does not update it from the network.

## 2. Reuse Part A text where available

The Part A crawler may already contain compressed homepage text for some domains. Reusing it saves web requests, time and space:

```bash
uv run python scripts/partb_corpus.py reuse \
  --part-a-db /absolute/path/to/part-a/output/final-verification-20261208.sqlite3
```

This copies only matching website homepages with at least 30 words. It never modifies the Part A database. The site still gets crawled for its internal pages later.

## 3. Fetch missing homepages and internal pages

Use a real contact in the User-Agent, with polite delays, bounded concurrency and a disk-space reserve.

```bash
uv run python scripts/partb_corpus.py crawl \
  --user-agent 'GreekAcademicResearchBot/0.1 (+mailto:YOUR-REAL-EMAIL)' \
  --workers 8 \
  --pages-per-site 5 \
  --site-delay 1 \
  --min-free-gb 12 \
  --progress-every 250
```

The tool respects `robots.txt` and per-site crawl delays, refuses cross-domain redirects, limits HTML download sizes, and saves each usable page's extracted text as a gzip-compressed SQLite BLOB. It uses no Scrapy `JOBDIR`, accumulated raw HTML or per-job snapshots. It also retains actual outgoing domain links observed in inspected pages, without claiming these are a complete web graph.

The crawler is resumable: completed websites are skipped. Press Ctrl+C once to stop gracefully. To retry failed sites later, add `--retry-failed`. For an initial small network check, add `--max-sites 100`. Be aware that the actual Part B requirement is to cover as much of the **shared** list as possible; an initial test is not a substitute for full coverage.

`pages_per_site` is a crawl cap, **not** an automatically optimal aggregation weight. The collector stores individual page text, word counts, Greek proportion, main-text/visible-text ratio, lexical diversity, novelty relative to the homepage, content hashes and provenance. We will choose page weighting and aggregation during the representation benchmark rather than discarding pages now.

## 4. Audit duplicates and explore

```bash
# Fast, conservative name-variant candidates, not an exhaustive similarity join
uv run python scripts/partb_corpus.py name-variants

# After collecting page text: possible near-identical homepages, SimHash-based
uv run python scripts/partb_corpus.py near-duplicates --min-words 120

# Machine-readable JSON report and short textual summary
uv run python scripts/partb_corpus.py report

# Notebook reads the same database and produces the titled EDA plots with captions
uv run jupyter lab notebooks/01_corpus_eda.ipynb
```

**Near-duplicates are only flagged, never automatically merged.** Exact shared-list repetitions, domain-name variants and near-identical page contents are distinct phenomena. False positives are possible, especially for templated websites; review the paired examples before excluding anything.

## Files and disk usage

The project creates only the artifacts needed for this phase:

- `output/partb/corpus.sqlite3`: **single authoritative dataset**, including source provenance, compact per-page text, pages' quality statistics and observed links.
- `output/partb/eda/`: small JSON/text report and optional near-duplicate TSVs.
- `output/partb/figures/`: only the PNG/PDF figures actually produced by the notebook (set `SAVE_FIGURES=False` to skip exporting).
- `data/*.txt`: the original domain lists, kept as provided.

It **does not** download the GitHub repository, clone Part A, create separate SQLite files per team, save raw HTML, or duplicate the entire text corpus. If a separate one-row-per-site document file is later needed for representations, there is an **optional streaming export**, not run by default:

```bash
uv run python scripts/partb_corpus.py export --only-with-text \
  --out output/partb/websites.jsonl.gz
```

That JSONL.gz can be read in chunks; one row per domain includes a combined text document. The original, unaggregated page texts remain in SQLite so we can tune how to combine them.

## Reproducibility and methodological cautions

- Use only the shared domain collection as the sampling frame. If sampling is necessary, select by the fixed hash seed over all normalized domains, not by whether they happen to end in `.gr` or were accepted in Part A.
- Domain endings do not prove content language. The corpus may include unavailable or non-Greek sites; report these failures honestly.
- Internal pages are selected by a documented URL/link heuristic, not random page sampling. Coverage and selection bias are limitations.
- Lexical novelty, word length and content-extraction ratio are *diagnostics*, not evidence of topic information. Comparing them to downstream cluster cohesion is a later experiment.
- The recorded hyperlink network is incomplete, and only includes links actually observed during collection.
- Don't tune preprocessing, category taxonomies or representations using the final 200 human-labeled examples as a test set; keep these annotations for independent external evaluation.

## Testing

```bash
uv run pytest -q
```

# Greek Web — Assignment II: Clustering the Greek Web

A reproducible study of how Greek-web domains can be grouped by the subjects of their collected website text. We compare **lexical TF-IDF**, **multilingual E5-small embeddings**, and **Qwen3-0.6B hidden-state embeddings**, apply documented preprocessing, and benchmark **K-Means, BIRCH, and Leiden** on the same websites.

For the experimental rationale, figures, parameter choices, results, trade-offs, and limitations, see **[Report_Presentation.pdf](Report_Presentation.pdf)**. The report is the main narrative; executed notebooks and scripts retain detailed evidence.

## Status and scope

| Stage | Status |
| --- | --- |
| Corpus collection and exploratory data analysis | Completed |
| TF-IDF and dense embeddings; additional Qwen representation | Completed |
| Preprocessing and aligned feature export | Completed |
| Full-corpus clustering benchmark | Completed |
| Independent human annotation of 200 sites and external validation | **Pending** |
| Separate LLM-assisted cluster naming and human verification | **Pending** |

The shared source inventory contains **214,389 distinct domains** from six team lists. **188,945** have usable collected text; the aligned clustering population is **188,924** after excluding 21 zero-vector TF-IDF sites. All three processed representations and their full-corpus cluster assignments refer to the **same 188,924 hostnames in the same order**. These counts describe the saved study, not a live crawl.

The benchmark explores internal clustering quality and reproducibility. **It does not yet establish which method best matches human website topics.** That requires the reserved, independently annotated 200-site cohort.

## Setup

Target environment: **Linux x86_64, Python 3.12 and [uv](https://docs.astral.sh/uv/)**. A C/C++ toolchain is needed for compiled dependencies such as `hnswlib`. CUDA acceleration is useful for regenerating dense embeddings but is not necessary to read saved notebooks and reports.

```bash
# Ubuntu/Debian, only if a compiler is missing:
sudo apt install build-essential

# From the repository root:
uv sync --locked
uv run python -m ipykernel install --user --name greek-web-partb --display-name "Greek Web Part B (uv)"
uv run jupyter lab
```

Open the notebooks with the registered kernel. **Do not use “Run All” indiscriminately:** rebuilding Qwen embeddings, the corpus, or full-corpus graphs is expensive and some historical experiments require caches that are not in Git.

## Notebooks: what to open

| Notebook | Purpose |
| --- | --- |
| `notebooks/01b_text_corpus_eda_revised.ipynb` | Corpus coverage, page availability, quality and page-selection evidence |
| `notebooks/02_three_representations_deep_evidence.ipynb` | Matched TF-IDF/E5/Qwen representation diagnostics and comparisons |
| `notebooks/02b_llm_representation.ipynb` | Historical Qwen model, prompt, pooling and token-budget experiments; some search caches are external |
| `notebooks/03_preprocessing_full_audit.ipynb` | Duplicates, outliers, dimensionality reduction, sensitivity and processed-feature export |
| `notebooks/04_clustering_benchmark.ipynb` | Main Step 3 full-corpus K-Means/BIRCH/Leiden benchmark and interpretation |
| `notebooks/04a_graph_leiden_benchmark.ipynb` | In-depth Leiden graph construction, tuning, and sensitivity experiments |
| `notebooks/01_corpus_eda.ipynb` | Historical collection-stage notebook; its former `scripts/partb_corpus.py` dependency is no longer tracked |

Core implementations are under `scripts/`: `partb_representations.py`, `partb_llm_representation.py`, `partb_preprocessing.py`, `partb_clustering.py`, and `partb_fetch_text_complete.py`. The `cleanup_greek_web.py` script supports conservative maintenance of local generated artifacts.

## Data, artifacts, and reproducibility

The six original team lists are tracked under `data/Greek-Web-Domains-main/`. Generated databases, embeddings, label arrays and caches are **not tracked in Git**; see `.gitignore`. Do not assume that cloning the repository downloads these large files.

Important local paths, when the relevant outputs have been restored or generated:

```text
output/partb/domains.sqlite3                 # Domain inventory
output/partb/site_text.sqlite3               # Saved extracted webpage text
output/partb/representations/manifest.csv    # Frozen representation row order and splits
output/partb/representations/tfidf/          # Sparse TF-IDF shards
output/partb/representations/dense/          # E5 vectors
output/partb/representations/llm/            # Qwen vectors
output/partb/preprocessing_v2/final/         # Retained manifest, row mapping, processed matrices
output/partb/clustering/                     # Benchmark run records and full-corpus cluster labels
```

Recover released datasets and saved outputs from the repository's [GitHub Releases](https://github.com/georgeVlc/greek-web-analysis/releases) as needed. Releases include the corpus, representation exports and clustering artifacts. `corpus-v1.sha256` is preserved to verify corpus-file integrity; maintain the published manifests and SHA-256 checks before reusing local downloads.

To compare methods or perform the upcoming external validation, **join by hostname or verified row mapping**; do not rely on row numbers across independently generated files. The annotation cohort was reserved before clustering and must not be used to tune parameters.

## Testing

```bash
uv run pytest -q
```

The obsolete collection-stage test `tests/test_phase1.py` was removed because it imported `scripts/partb_corpus.py`, which is no longer in the repository. Remaining tests exercise the supported processing and clustering code. Some notebook smoke checks may produce non-interactive Matplotlib warnings.

## Interpretation and limitations

- Internal silhouette, stability, Davies–Bouldin, modularity, or cluster balance each measure **different properties**; no single one proves human-recognizable topics. Compare values only under appropriate common evaluation protocols.
- TF-IDF can identify distinctive lexical subtopics; E5 encodes related wording; Qwen contributes a different contextual representation, but the representations use different text budgets and geometries.
- Clustering algorithms can return different numbers of groups. Assess fragmentation, merging, stability and representative website text rather than matching cluster ID numbers.
- The full-corpus benchmark is complete; the planned **independent two-person annotation of 200 sites** will supply external ARI/AMI and label-based plots. A later **LLM cluster-naming agent** is a separate task, not the same as generating Qwen embeddings.

See the [analytical report](Report_Presentation.pdf) and the executed notebooks for exact sample sizes, settings, figures, and qualified conclusions.

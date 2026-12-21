# Clustering the Greek Web

MSc Practical Data Science, Assignment II, Part B. Team: Georgios Vlachos and Marios Giannakopoulos.

We group Greek websites by the content of their text. The study compares three representations (**TF-IDF**, **multilingual E5-small embeddings** and **Qwen3-0.6B hidden states**) under three clustering algorithms (**K-Means, BIRCH + Ward and Leiden**), checks the clusters against 200 human-labelled sites, and names them with a small local LLM.

## Start here

- **[notebooks/final_greek_web_partb.ipynb](notebooks/final_greek_web_partb.ipynb)**: the hand-in notebook and full report, saved with all outputs.
- **[Report_Presentation.pdf](Report_Presentation.pdf)**: the written report as a PDF.
- **Slides**: [PDF](docs/final_notebook/Greek_Web_Presentation_v2.pdf) and [PowerPoint](docs/final_notebook/Greek_Web_Presentation_Slides_v2.pptx).

## Status and main results

All steps are complete.

| Step | Result |
| --- | --- |
| 1. Data and EDA | 214,389 distinct domains from six team lists; 188,945 (88.1%) have usable text |
| 2. Representations | TF-IDF, E5-small and Qwen3-0.6B (bonus), on the same sites in the same order |
| 3. Clustering benchmark | All settings run on 188,924 sites (21 sites with an empty TF-IDF vector are excluded). The representation changes the clusters more than the algorithm does |
| 4. Ground truth | 200 random sites labelled independently by both members (Cohen's κ = 0.92). E5 with K-Means agrees best with the human topics among the nine selected clusterings (ARI 0.38) |
| 5. LLM cluster analysis | Qwen3-1.7B proposed names for 103 clusters, and we checked every one. Its subject was kept for 73 |

Internal metrics did not predict topical quality: Qwen with K-Means has the best silhouette (0.15) and the worst ARI (0.05).

## Setup

Requires **Linux x86_64, Python 3.12 and [uv](https://docs.astral.sh/uv/)**, plus a C/C++ compiler for `hnswlib` (`sudo apt install build-essential` on Ubuntu/Debian). A GPU is only needed to regenerate the embeddings or the LLM answers.

```bash
uv sync --locked
uv run python -m ipykernel install --user --name greek-web-partb --display-name "Greek Web Part B (uv)"
uv run jupyter lab
```

## Restore the data

Databases, vectors and cluster labels are too large for Git. They are published as [GitHub Releases](https://github.com/georgeVlc/greek-web-analysis/releases) and belong under `output/partb/`. From the repository root:

```bash
mkdir -p release-assets output/partb/representations output/partb/preprocessing_v2
for tag in corpus-v1 representations-v1 llm-representation-v1 clustering-dataset-v1 \
           clustering-results-v1 llm-cluster-analysis-v2 preprocessing-audit-v1; do
  gh release download "$tag" --dir release-assets --skip-existing
done

mv release-assets/*.sqlite3 output/partb/
sha256sum -c corpus-v1.sha256
tar -xf release-assets/greek-web-tfidf-v1.tar -C output/partb/representations
tar -xf release-assets/greek-web-e5-small-v1.tar -C output/partb/representations
tar -xf release-assets/greek-web-qwen3-0.6b-v1.tar -C output/partb/representations
tar -xf release-assets/greek-web-processed-v1.tar -C output/partb/preprocessing_v2
for f in clustering-v1 llm-analysis-v2 preprocessing-audit-v1; do
  tar -xzf "release-assets/greek-web-$f.tar.gz"
done
```

## Run the final notebook

With the data restored, open the final notebook and choose *Run All*, or rebuild and run it (about 11 minutes):

```bash
uv run python scripts/build_final_notebook.py --execute
```

It reads the saved results of the expensive stages (crawl, embeddings, clustering grid, LLM inference) instead of recomputing them. The notebook is generated from the step notebooks and `docs/final_notebook/*.md`. Edit those and rebuild; do not edit it by hand.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| `final_greek_web_partb.ipynb` | Hand-in notebook, assembled from the notebooks below |
| `01_corpus_eda.ipynb` | Domain inventory. Its root check looks for the removed `scripts/partb_corpus.py`, so it does not rerun on its own; the final notebook contains a working version |
| `01b_text_corpus_eda_revised.ipynb` | Text coverage, page availability and quality |
| `02_three_representations_deep_evidence.ipynb` | Comparison of the three representations |
| `02b_llm_representation.ipynb` | Qwen representation: model, prompt and pooling choices (run on a Colab GPU) |
| `03_preprocessing_full_audit.ipynb` | Duplicates, outliers, dimensionality reduction and feature export |
| `04_clustering_benchmark.ipynb` | Step 3 benchmark |
| `04a_graph_leiden_benchmark.ipynb` | Leiden development study on 6,000 sites; its caches are not released |
| `05_ground_truth_validation.ipynb` | Annotation agreement and external validation |
| `06_llm_cluster_analysis.ipynb` | LLM cluster names and our review of them |

## Scripts

| Script | Purpose |
| --- | --- |
| `partb_fetch_text_complete.py` | Resumable crawl that fills missing pages |
| `partb_representations.py`, `partb_llm_representation.py` | TF-IDF and E5; Qwen |
| `partb_preprocessing.py` | Preprocessing audit and processed matrices |
| `partb_clustering.py` | Clustering grid (several hours from scratch) |
| `partb_annotation_export.py` | Exports the 200-site annotation sample |
| `partb_step5_review_packet.py` | Builds the cluster review page and merges the decisions |
| `build_final_notebook.py` | Assembles the hand-in notebook |
| `cleanup_greek_web.py` | Moves generated files to an archive; does nothing without `--apply` |

## Annotations (Step 4)

Notebook 05 reads all human labels from `annotations/`:

| File | Content |
| --- | --- |
| `annotation_guidelines.md` | Topics and labelling rules |
| `annotation_sample.csv` | Saved texts of the 200 sites, as shown to both annotators |
| `Vlachos.csv`, `Giannakopoulos.csv` | Independent labels. `primary_topic` is the 15-topic label; `specific_subtopic` (Vlachos only) is the finer one |
| `final.csv` | Reconciled labels, used as ground truth |
| `annotation_keys_PRIVATE.csv` | Links each `site_id` to its host and `processed_row`; kept from the annotators while they labelled |
| `annotation_manifest.json` | Fixed mappings from 26 to 15 to 9 topics |

- The 200 sites are a random split (seed `3352606`) reserved before clustering, and were not used to tune it.
- Scores exclude sites labelled `OTHER` or `INSUFFICIENT`, leaving 192. Noise points (`-1`) count as singletons.
- The 26-topic labels are one annotator's opinion, so they only test sensitivity to topic granularity.
- The topics were refined after reading these 200 texts, so the label set is not fully independent of the sample. Cluster results were not used to define them.

## Tests

The smoke tests use synthetic data and are plain scripts. Run them directly, because `pytest` finds no test functions in them:

```bash
uv run python tests/test_preprocessing_smoke.py
uv run python tests/test_clustering_smoke.py
uv run python tests/test_notebook_smoke.py
```

## Limitations

- Results describe the sites we could read: 11.9% of the inventory has no usable text, and many sites are thin or placeholders.
- Clusters overlap, and scores on 200 sites are noisy for small topics.
- Metrics are not directly comparable across representations.
- Join results by hostname or `row_mapping.csv`, not by row number across files.

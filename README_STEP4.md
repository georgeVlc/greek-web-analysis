# Step 4 annotation + external-validation package

## Files you receive

- `output/partb/ground_truth/annotation_guidelines.md` — main **15-topic** codebook, nine broader topics and the original 26 fine topics; instructions, exceptions, evaluation policy, disclosure.
- `output/partb/ground_truth/student_a_main.txt` — 200 Student A topic assignments (tab-delimited TXT), **brief per-site rationales**, confidence, flags; AI-assisted draft to review/adopt.
- `output/partb/ground_truth/student_a_narrow.txt`, `student_a_fine.txt` — same **200 decisions at 9 and 26 topical levels**, respectively; not independently annotated versions.
- Matching `.csv` versions of all three (`student_a_{main,narrow,fine}.csv`) to simplify importing.
- `annotation_manifest.json` — fixed fine→main→narrow category mappings and provenance.
- `student_a_review_matrix.csv` — quick review sheet for Student A showing all three topic codes side by side. **Keep private** so Student B is not influenced.
- `student_b_main_TEMPLATE.csv`, `student_b_fine_TEMPLATE.csv` — blank 200-site topic sheets. The existing original `student_b.csv` can also be used. Do not copy A's decisions to B.
- `notebooks/05_ground_truth_validation.ipynb` — standalone notebook reading the *actual* cached Step 3 full-corpus labels, **without retraining**. When executed on your computer, writes statistics, validation CSVs and figures into `output/partb/ground_truth/analysis/`.
- `student_a_distribution_preview.png` — legitimate Student A label distribution figure (does not use simulated benchmark results).

**Not included:** the existing `annotation_sample.csv`, `annotation_keys_PRIVATE.csv`, Step 3 clustering label arrays and processed matrices. You generated/downloaded those on your workstation already. This package never modifies them.

## Installation: extract at the repository root

```bash
cd /opt/george-data/Documents/projects/school_projects/greek-web-analysis
unzip -o ~/Downloads/greek-web-step4-validation.zip -d .

# Verify original immutable export and saved benchmark:
ls output/partb/ground_truth/annotation_sample.csv \
   output/partb/ground_truth/annotation_keys_PRIVATE.csv \
   output/partb/clustering/final_choices.csv \
   output/partb/clustering/runs.csv

uv run jupyter lab notebooks/05_ground_truth_validation.ipynb
```

You can also use JupyterLab's normal notebook GUI to run all cells. Your `.venv` is managed by `uv sync --locked`.

The notebook uses `pandas`, `numpy`, `matplotlib`, and `scikit-learn` from your existing `pyproject.toml`; it doesn't require downloading new models or running GPU inference. The 2D PCA projections optionally load the existing *processed* vectors from the local disk. To skip them, set `DO_PROJECTION_PLOTS=False` at the top. To run fewer metrics initially, set `ANALYZE_ALL_FROZEN_RUNS=False`; its default is to score all cached runs.

## Student B integration: one file, no notebook code edits

Student B should privately annotate the **same `annotation_sample.csv`** using the written main codebook. His export must contain `site_id,primary_topic` (additional columns such as `confidence` and `notes` are fine). When done, save to:

```text
output/partb/ground_truth/student_b.csv
```

The notebook automatically calculates raw agreement, **Cohen's kappa**, 15-topic confusion matrix, 9-topic mapped kappa and disputed IDs. Blank or incomplete Student B files are accepted and their coverage reported; if he hasn't done it yet, those scores are **not computed**. For 26-topic kappa, Student B must **independently label the finer topics** into `student_b_fine.csv`. Coarse labels cannot be automatically inverted to fine codes.

Once disagreements have been discussed and the group has made a final decision, save:

```text
output/partb/ground_truth/ground_truth_final.csv
```

with 200 rows and columns `site_id,primary_topic`. The notebook then automatically uses the **reconciled consensus** at the main and nine-topic levels. Fine-topic consensus is optional in `ground_truth_final_fine.csv`; otherwise the 26-topic benchmark remains Student A's provisional labels. Preserve both students' original files and document disagreement resolution.

## Evaluations provided

1. All 200 Student A labels: topic counts, class imbalance, confidence, archived-page coverage, quality flags and review exceptions.
2. Student A ↔ Student B: raw exact agreement, Cohen kappa and confusion plot (once available), and optional fine kappa.
3. For **every** cached K-Means/BIRCH/Leiden fit: ARI, AMI, homogeneity, completeness, V-measure, pairwise co-assignment precision/recall/F1, cluster purity, number of clusters represented on the 200, noise rate, full-200 exception sensitivity. Separate selected-nine leaderboard and approximate 95% site-resampling intervals (random half-samples without replacement).
4. Nine vs 15 vs 26-topic sensitivity; no change to any saved clustering hyperparameter.
5. Same-200 and full-corpus-sample cross-method ARI matrices. Formal comparisons of representation while holding algorithm fixed, and vice versa.
6. Topic ↔ cluster contingency heatmaps, per-topic fragmentation, systematically ranked misleading websites, and shared-coordinate PCA visualizations of **the saved full-corpus cluster assignments** with the 200 human-labeled sites overlaid. Figure captions/descriptions explain 2D distortions and sampling limitations.
7. Optional preregistered KMeans k=20 representation comparison, if corresponding cached runs exist.

**Primary external denominator:** 200 minus `OTHER` and `INSUFFICIENT` (the current Student A draft gives **191 evaluable websites**). All model runs use **the identical eligible IDs**. Each clustering's noise label `-1` is treated as independent singletons for external partition metrics; noise rates are reported. Do not directly compare model cluster numbers with human topic IDs or calculate Cohen kappa between arbitrary cluster IDs and topics.

## Methodological reminders

- The AI-assisted Student A annotations should be reviewed and adopted/edited by the student, and their provenance disclosed accurately. This is separate from the independent annotation required of Student B.
- Codebook creation was partially informed by examining the reserved 200 texts; record this limitation in the report. Clustering predictions themselves were not used to develop the taxonomy, and no Step 3 parameters may be retuned using these labels.
- All external score computations depend on the cached full-corpus clustering files on **your workstation**, not on the synthetic test run used to verify this notebook. Do not quote the synthetic smoke-test scores.
- The 26→15→9 label files are hierarchical **versions of the same Student A opinions**, **not three annotators**. Changes in ARI across levels measure taxonomy-granularity sensitivity, not new independent human agreement.
- Interpret 200-site benchmark score differences cautiously, especially the sparse human topics (e.g. education has only three example sites).

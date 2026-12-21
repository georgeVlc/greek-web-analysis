# Proposed analysis cuts for the final notebook

Applied only in the final report, at build time (`scripts/build_final_notebook.py`). The step notebooks keep everything. Nothing the assignment grades is cut: coverage, all hyperparameter settings, the ≥4 metrics and metric-vs-hyperparameter plots, κ and disagreement resolution, ARI for every Step 3 algorithm, and the LLM prompts and outputs all stay.

| # | Where | Cut | Why | Saves |
|---|---|---|---|---|
| 1 | 1.1 (01) §4 | Domain-name near-duplicate candidates (2 tables, 1 figure) | Name similarity only, unconfirmed; 2.3 measures real text near-duplicates | 1 fig |
| 2 | 1.1 (01) §2 | Pairwise team-overlap heatmap | Secondary to the contribution and overlap figures kept above it | 1 fig |
| 3 | 2.1 (02) §4 | Geometry and retrieval diagnostics | Duplicates 2.3 §2, which quotes the numbers | 1 fig |
| 4 | 2.1 (02) §9 | 2-D PCA/SVD picture | Its own text says it is illustrative, not evidence | 1 fig |
| 5 | 2.2 (02b) §7 | Chunk-by-chunk export log (56 lines) | Keep only the verification table of the released vectors | 56 lines |
| 6 | 2.2 (02b) §8 | Condense the 780-word summary to ~300 words | It repeats the tables shown just above it | ~480 words |
| 7 | 2.3 (03) §10 | Cluster-overlap heatmaps and boundary-site tables | Exploratory screen on provisional clusters; Step 3 analyses the final ones | 1 fig, 4 tables |
| 8 | 2.3 (03) §11 | 2-D/t-SNE maps | Its own text says "a map, not a test" | 1 fig |
| 9 | 3.1 (04) Table 6b | Term tables for all nine rule selections (9 tables) | Keep the three k=20 tables and the E5 Leiden table that the text discusses | 9 tables |
| 10 | 4.1 (05) §3 | Narrow-taxonomy confusion matrix | Keep the main-taxonomy matrix; narrow κ stays in the table | 1 fig |
| 11 | 4.1 (05) §7 | Topic × cluster heatmaps for all nine selections | Keep three: best of each representation | 6 figs (~3 MB) |
| 12 | 4.1 (05) §9 | Second co-assignment matrix | Keep one | 1 fig |
| 13 | 4.1 (05) §10 | t-SNE projections (3 figures) | Illustrative only; the native-space neighbour figure carries the evidence | 3 figs |
| 14 | 4.1 (05) end | "How to interpret the visual evidence in the report" | Instructions to the report authors, not findings | 170 words |
| 15 | 5.1 (06) §9 | Second cross-algorithm overlap heatmap | Keep k=20 vs fine Leiden | 1 fig |

**Not cut:** all of Step 3 except item 9 (it carries 30% and the spec requires every setting); Step 4's ARI tables and the metrics-vs-human-labels figure; Step 5's review outcomes, final names, correction categories and the parser fix.

**Expected effect:** about 67 → 48 figures, 18,700 → ~15,500 words of prose, 15 MB → ~10 MB.

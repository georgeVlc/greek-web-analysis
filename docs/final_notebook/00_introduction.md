# Clustering the Greek web by website content

**MSc Practical Data Science · Assignment II, Part B · Team Vlachos–Giannakopoulos**

**Team members:** Georgios Vlachos — f3352606 · Marios Giannakopoulos — f3352616

**GitHub repository:** [github.com/georgeVlc/greek-web-analysis](https://github.com/georgeVlc/greek-web-analysis)

---

**Question.** If we take every Greek website we can reach, read its text and group similar sites together, what does the Greek web contain, and how much does the answer depend on how we represent the text and which clustering algorithm we use?

**What we did, in one paragraph.** We merged the domain lists of all teams into one inventory of **214,389 distinct sites** and scraped the homepage and up to four internal pages of each, keeping only the visible text. **188,945 sites (88.1%)** returned usable text. We represented every site three ways on exactly the same rows: **TF-IDF** (words and word pairs), **dense multilingual embeddings** (`intfloat/multilingual-e5-small`) and, for the bonus, **LLM hidden states** (Qwen3-0.6B). After dropping 21 sites whose TF-IDF vector was empty, we clustered all **188,924** sites with **K-Means, BIRCH + Ward and Leiden**, reporting every hyperparameter setting. Two of us then annotated a random sample of **200 sites** independently (Cohen's κ = 0.92) to score each clustering against human topics. Finally, a small local LLM (Qwen3-1.7B) proposed a name and summary for every cluster of three E5 partitions, and we checked each proposal against the evidence.

**Main findings**

| Step | Finding |
|---|---|
| 1 · Data | 88.1% coverage; many sites are thin, templated or placeholders (parked domains, "under construction" pages), which shapes everything downstream. |
| 2 · Representations | The three views disagree a lot. E5 neighbours are the most topical when read by hand; Qwen vectors are compact but follow style more than subject. |
| 3 · Clustering | The representation changes the result more than the algorithm does. K-Means gives the best broad map, Leiden on E5 the most specific topics; BIRCH is too sensitive to row order. |
| 4 · Ground truth | E5 K-Means agrees best with the human topics among the nine formal selections (ARI 0.38). Qwen K-Means has the best silhouette (0.15) and the worst ARI (0.05): internal metrics do not measure topical correctness. |
| 5 · LLM naming | Qwen3-1.7B's subject was kept for 73 of 103 clusters. Its typical errors were calling coherent clusters "Mixed", generalising from the central sites, inventing subjects for placeholder pages and writing poor Greek. |

**How this notebook is organised.** It follows the assignment's steps. Each step was developed as its own notebook (named under every section heading) and is reproduced here unchanged, so every figure, table and LLM output appears with the code that made it. A short appendix shows how Leiden was tuned. The closing section tells the overall story: what we tried, what we found, what surprised us, the limits and what we would do with more time.

| Section | Assignment step | Weight |
|---|---|---|
| Step 1 | Data collection, coverage and EDA | 15% |
| Step 2 | TF-IDF, dense embeddings, LLM representation (bonus), preprocessing | 10% (+10%) |
| Step 3 | Clustering benchmark: 3 algorithms × 3 representations, ≥4 metrics | 30% |
| Step 4 | 200-site annotation, Cohen's κ, ARI of every Step 3 algorithm | 20% |
| Step 5 | LLM cluster naming and verification | 15% |

**How to run it.** The data is too large for the repository and is published as GitHub releases of the team repository: `corpus-v1`, `representations-v1`, `llm-representation-v1`, `clustering-dataset-v1`, `clustering-results-v1`, `llm-cluster-analysis-v2` and `preprocessing-audit-v1`. Unpack them into `output/partb/`, then run `uv sync`, register the kernel with `uv run python -m ipykernel install --user --name greek-web-partb --display-name "Greek Web Part B (uv)"`, and *Run All*.

The expensive stages read their saved results instead of recomputing them: the crawl (days), the representation exports (GPU hours), the Step 3 grid (several hours) and the Qwen inference (GPU). Their switches are left off, and each step starts from a clean namespace (`%reset`). Random seeds are fixed everywhere (project seed `3352606`). This notebook is assembled from the step notebooks by `scripts/build_final_notebook.py`.

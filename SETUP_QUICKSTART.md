# Quick start

1. Extract the ZIP and open a terminal in its root directory.
2. Put the shared team's `.txt` lists under `data/`.
3. Install a C++ compiler if you have none (`sudo apt install build-essential` on Ubuntu or WSL; `hnswlib` is built from source), then run `uv sync`.
4. Run `uv run python -m ipykernel install --user --name greek-web-partb --display-name "Greek Web Part B (uv)"`.
5. Run `uv run python scripts/partb_corpus.py ingest --shared data`.
6. Optionally import cached Part A homepages with `reuse --part-a-db ...`.
7. Run `uv run python scripts/partb_corpus.py crawl --user-agent 'GreekAcademicResearchBot/0.1 (+mailto:YOUR-EMAIL)' --pages-per-site 5 --workers 8 --min-free-gb 12`.
8. Run `uv run python scripts/partb_corpus.py name-variants`, `near-duplicates` and `report`.
9. Run `uv run jupyter lab` and execute `notebooks/01_corpus_eda.ipynb` using the project kernel.

The crawler and analyses are incremental and disk-backed. For a first check you can run the EDA notebook after step 5, then rerun it after collecting more pages.

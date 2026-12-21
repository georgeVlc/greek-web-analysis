## The story: what we tried, what we found, and what we would do next

**What we tried.** We built the whole pipeline on one fixed set of sites, so that every comparison is on the same rows. One crawl produced one row per site with its scraped internal pages. Three representations were built on those rows, and we preprocessed them without deleting anything except the 21 empty TF-IDF vectors; duplicates, placeholders and outliers were flagged instead. We then ran three algorithms on all 188,924 sites, with every setting reported and a selection rule fixed before the grid ran. The 200 annotation sites were held out from all tuning, so Step 4 is a genuine external check. In Step 5 the LLM only proposed names; we made the decisions.

**What we found.**

- **Representation beats algorithm.** Across K-Means, BIRCH and Leiden, the choice of TF-IDF, E5 or Qwen changed the clusters far more than the choice of algorithm. Step 4 confirmed it: on the 200 human-labelled sites, E5 partitions agree best with our topics, TF-IDF next and Qwen last.
- **Internal metrics and human topics disagree.** Qwen had the most compact clusters (the best silhouette) and the least topical ones (ARI 0.05). Within one representation, silhouette is a partial guide for TF-IDF and E5 and none at all for Qwen. Choosing the representation by silhouette would have picked the worst one.
- **Dense embeddings found something TF-IDF did not.** TF-IDF groups many unrelated sites that share a template or boilerplate (cookie banners, e-shop vocabulary) into large mixed clusters. E5 separates them by subject and splits off small, specific topics such as pets, boats, funeral homes and municipal water utilities.
- **The Greek web, as clustered by E5, is mostly small businesses and services**: construction and renovation, food, fashion and retail, accommodation, health and beauty, professional services, sports, culture and public bodies. Besides these, there is a surprisingly large online-casino segment. A noticeable share of sites carry no real subject at all: parked domains, "under construction" pages, default server pages and minimal company pages.
- **A small LLM is a useful but unreliable analyst.** Qwen3-1.7B named most clusters correctly in English from ten short excerpts. It was over-cautious ("Mixed") more often than it hallucinated, but it invented subjects for placeholder clusters and wrote poor Greek. Its automated self-checks did not predict which names were right.

**What surprised us.** How much of the Greek web is templated or empty, and how strongly that pulls word-based clustering. How many sites promote online casinos. That the most compact representation was the least meaningful. That a 1.7-billion-parameter model reads Greek well enough to name a sector but cannot reliably write one in Greek. And that one of our own bugs, a JSON parser that dropped valid answers, briefly made the LLM look worse than it was.

**Limits.**
- The clusters overlap: the chosen settings have silhouette below 0.15, so they are regions of a continuum rather than separate islands.
- 11.9% of the inventory has no usable text, and many covered sites are thin. Results describe the sites we could read.
- The 200-site sample makes ARI estimates noisy for small topics. Our own 15-topic taxonomy is one reasonable view of the web, not the only one.
- The LLM representation used the cheapest Qwen setting that fit our compute budget, not the best one.
- Each Step 5 judgement rests on 10–14 excerpts per cluster. The validation split was inspected repeatedly, so results on it are exploratory.

**With more time** we would:
- re-crawl the sites that returned no text;
- flag placeholder and boilerplate pages before clustering, instead of letting them form clusters;
- try a larger or Greek-specialised model, both for the representation and for naming;
- annotate more sites, stratified by cluster, so that small topics get reliable scores;
- have both team members name the clusters independently and measure their agreement;
- extend the Step 5 review to the TF-IDF and Qwen partitions.

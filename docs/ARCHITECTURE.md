# Architecture & Design Rationale

A component-by-component walkthrough of the pipeline — what each piece does, what
each tool is generally for, and *why* it was chosen (with the alternatives).

## The big picture

```
[1] COLLECT            [2] STORE           [3] ANALYZE              [4] MODEL
 3 scrapers      →    raw JSON/text   →   explore + NLP + viz  →  predict earnings
 (mkt, board A/B)     files on disk       (notebooks/analysis)    (XGBoost)
```

The goal: gather freelancer/remote-job data from three sites, then mine it to
understand *what the market looks like* (geography, skills, pricing, profile
language) and ultimately *what predicts how much a freelancer earns*.

### Stage 1 — Collection (the three scrapers)

`run.sh` launches both polling daemons in the background; the marketplace scraper is
run on demand with a query.

#### `scrapers/jobboard_a.py` — Job Board A
A tiny **polling daemon**: loop hitting Board A's public `/api` every 15 minutes,
MD5-hashing the response, writing to disk only if that hash is new.

- **`requests`** — *what:* the de-facto Python HTTP library. *Why:* Board A exposes a clean JSON API, so a single GET is all you need. *Alternatives:* `urllib` (stdlib, clunkier), `httpx`/`aiohttp` (async — overkill for one call every 15 min).
- **`hashlib` (MD5)** — *what:* hashing. *Why here:* a cheap **dedup key**, not security — identical payloads hash identically, so you can answer "is this new?" without diffing. *Alternatives:* full-text compare (wasteful), a "last seen" timestamp (misses edits), a DB unique constraint (heavier).

#### `scrapers/jobboard_b.py` — Job Board B
Same daemon pattern, but the source is an **RSS feed** (XML).

- **`BeautifulSoup` + `lxml`** — *what:* an HTML/XML parser (`lxml` is the fast C engine underneath). *Why:* Board B has no JSON API but publishes RSS. *Alternatives:* `feedparser` (purpose-built for RSS), stdlib `xml.etree`. BeautifulSoup keeps it consistent with the HTML scraping elsewhere.

#### `scrapers/marketplace.py` — the freelance marketplace (the serious one)
The marketplace has no open API and actively blocks scrapers, which is why this module is
far more elaborate. Two modes via `argparse`: `talent-search` (paginate
search-result HTML to collect profile IDs/skills/blurbs) and `profile-scrape`
(hit the marketplace's *internal* JSON endpoints for full profiles + work history). Shared
HTTP concerns live in `scrapers/http.py`; the session cookie is read from the
environment via `config.py` (never committed).

- **Browser impersonation** (`scrapers/http.py: build_headers`) — *what:* every request sends real Chrome headers + a logged-in session cookie. *Why:* to pass as a human and slip past bot detection. *Alternatives:* a clean request (instantly blocked); `cloudscraper`/`undetected-chromedriver` (more robust, more setup); rotating proxies (needed at scale).
- **Randomized `time.sleep` + 429 backoff** — *what:* jittered delays and back-off on rate-limit responses. *Why:* fixed-interval requests are an obvious bot signature. *Alternatives:* a rate-limiter library, or `tenacity` for cleaner exponential backoff.
- **`selenium` (Firefox WebDriver) fallback** — *what:* drives a real browser when a plain request fails. *Why:* some responses only materialise after JavaScript runs, and a real browser clears JS bot checks. *Alternatives:* `Playwright` (the modern choice), reverse-engineering the JS (fragile). Used only when the cheap path fails — a full browser is slow and memory-hungry.
- **Checkpointing** (`make_job`/`save_job`) — *what:* each job's progress/errors/partial results are persisted to JSON so a run resumes by `job_id`. *Why:* long scrapes get interrupted; you can't lose hours or re-hammer the site. *Alternatives:* SQLite for atomic state, or a job queue (Celery/RQ) for distributed scraping.
- **`multiprocessing.Pool(4)`** — *what:* fetch 4 profiles concurrently. *Why:* scraping is I/O-bound, so concurrency is a big speedup. *Alternatives:* `threading`/`asyncio` are a lighter fit for I/O-bound work; the cap of 4 also doubles as a politeness limit.
- **Shared `http.py`** — *what:* `build_headers`, `fetch_html`, `fetch_json` and the Selenium fallback in one place. *Why:* the original scraper duplicated a ~70-line header/cookie block across two functions; extracting it removes the duplication and confines the one security-sensitive value (the cookie) to config.

### Stage 2 — Storage
Everything lands as **raw JSON/text files on disk** under `data/raw/` (git-ignored).

- *Why files:* simplest possible store — human-inspectable, trivially resumable, no schema, append-only by hash. *Alternatives:* SQLite (queryable, still single-file — a reasonable upgrade), Postgres/Mongo (overkill for one machine), Parquet (great for analysis, awkward for incremental scraping). Flat files decouple collection from analysis cleanly.

### Stage 3 — Analysis (`notebooks/analysis.py`)

Structured as notebook cells (`# %%`, jupytext percent format). *Why a notebook:*
exploratory analysis is iterative — run a cell, see a plot, adjust. *Alternatives:*
a plain script (worse for exploration), a BI tool like Tableau (less flexible, no
custom ML). The `.py` export is version-controllable; `docs/notebook.html` is the
full rendered run.

The pure, reusable data-shaping helpers (e.g. `flatten`) are factored into
`src/freelance_analytics/analysis/transform.py` so they can be unit-tested.

#### 3a. Load & shape
A custom **`flatten()`** collapses nested JSON (`profile.identity.uid`) into flat
records, fed into **`pandas`**.

- **`pandas`** — *what:* the core in-memory data-table library. *Why:* the universal substrate for tabular data — filter, group, aggregate, join. *Alternatives:* `polars` (faster, newer), `numpy` alone (no labels), SQL (worse ML handoff).

#### 3b. Geography
- **`geopandas`** — *what:* pandas with geometry/CRS support. *Why:* ships a world-countries map and draws a **choropleth** in a few lines. *Alternatives:* `plotly`/`folium` (interactive), `kepler.gl` (heavier).

#### 3c. Title words
- **`NLTK`** — *what:* classic NLP toolkit; here just its **stopword** list. *Alternatives:* spaCy's stopwords (already a dependency), a hardcoded list.
- **`matplotlib` / `seaborn`** — *what:* the foundational plotting library and a statistical wrapper on top. *Alternatives:* `plotly`/`bokeh`/`altair` (interactive/declarative).

#### 3d. Grouping terms by meaning
- **HuggingFace embeddings (`bge-small-en-v1.5`) via LangChain** — *what:* word → meaning vector, so related words sit close. *Why:* raw counts treat "developer" and "engineer" as unrelated. *Alternatives:* TF-IDF (no semantics), Word2Vec/GloVe (weaker), OpenAI embeddings (paid). *Note:* LangChain here is a thin loader — `sentence-transformers` directly would be lighter.
- **`UMAP`** — *what:* dimensionality reduction. *Why:* squash hundreds of dims to 2D for plotting **and** clustering while preserving neighbourhoods. *Alternatives:* `t-SNE` (worse for downstream clustering), PCA (linear).
- **`KMeans` (+ elbow/WCSS) and `AgglomerativeClustering`** — *what:* two clustering algorithms grouping terms into themes. *Why two:* KMeans is fast but needs a preset *k* (hence the WCSS elbow); agglomerative is a cross-check. *Alternatives:* `HDBSCAN` (auto cluster count, handles noise — arguably the best fit for embeddings).

#### 3e. Description content
- **LDA topic modeling** — *what:* discovers latent topics (co-occurring word sets). *Alternatives:* `BERTopic` (embeddings-based, usually better), `NMF`.
- **TF-IDF n-grams** — *what:* scores phrases by how *distinctive* they are vs the corpus. *Alternatives:* raw counts (no distinctiveness), KeyBERT.

#### 3f. Money
Computes `estEarnings = hourlyRate × totalHours`, plots log-scaled distributions
and which n-grams track higher **earnings quantiles**. *Why log scale:* earnings
are heavily skewed (a few huge earners).

#### 3g. LLM experiment
- **HuggingFace Inference API (Mixtral-8x7B)** — *what:* a hosted LLM. *Why:* classify each profile's opening "hook" into ad-hoc categories *without* training a classifier — just prompt it. *Alternatives:* OpenAI GPT (paid, stronger), a fine-tuned local classifier (more control).

### Stage 4 — Modeling: predict earnings

A supervised **regression**: given everything about a freelancer, predict earnings.

#### 4a. Feature engineering
- **One-hot encoded skills** — each skill → a 0/1 column. *Alternatives:* embedding the skill list (the code even leaves a `TODO` about an RNN), multi-hot with frequency.
- **`editdistance` (Levenshtein)** — *what:* string edit distance, to merge near-duplicate skill names ("Javascript" vs "JavaScript"). *Alternatives:* `rapidfuzz` (faster), case/punctuation normalisation first.
- **`spaCy`** — *what:* industrial NLP; used for **lemmatisation** ("running" → "run"). *Alternatives:* NLTK's lemmatiser (needs POS), stemming (cruder).
- **Bag-of-Words (`CountVectorizer`)** — text → word-count columns. *Alternatives:* TF-IDF, embeddings.
- **`LabelEncoder`**, dates → "days ago" ints, bools → 0/1, then **z-score normalisation** so every feature is comparable. *Alternatives:* one-hot for categoricals, min-max scaling.

#### 4b. Dimensionality reduction
- **`PCA`** — *what:* compress thousands of (sparse BoW) columns into a few components. *Why:* fight the curse of dimensionality, speed training, enable 3D viz; the code sweeps 3–10 components. *Alternatives:* `TruncatedSVD` (the right variant for sparse text), feature selection, regularisation. *Caveat:* PCA before trees can hurt — trees handle high dimensionality fine and PCA scrambles interpretable features. The MSE sweep is exactly how you'd check whether it helped; here the variance collapsed onto ~one component, signalling high collinearity.

#### 4c. The model
- **`XGBoost` (`XGBRegressor`)** — *what:* gradient-boosted decision trees. *Why:* the strongest general-purpose model for tabular data — mixed feature types, nonlinearity, interactions, little tuning, built-in regularisation. *Alternatives:* `LightGBM`/`CatBoost` (faster; CatBoost handles categoricals natively), linear/ridge (interpretable baseline), a neural net (needs far more data). Evaluated with train/test **MSE**.

### One-line tech glossary

| Tech | Generally for | Used here to | Likely alternative |
|---|---|---|---|
| requests | HTTP calls | hit APIs & pages | httpx, urllib |
| BeautifulSoup / lxml | parse HTML/XML | RSS + search pages | feedparser |
| Selenium | drive a real browser | bypass anti-bot blocks | Playwright |
| hashlib | hashing | dedupe payloads | DB unique key |
| multiprocessing | parallelism | fetch profiles in parallel | asyncio/threading |
| pandas | tabular data | the central DataFrame | polars |
| GeoPandas | geospatial data | country choropleth | plotly/folium |
| matplotlib / seaborn | plotting | every chart | plotly |
| NLTK / spaCy | NLP | stopwords, lemmatisation | — |
| scikit-learn | classic ML | clustering, LDA, TF-IDF, PCA | — |
| HF embeddings + LangChain | semantic vectors | cluster terms by meaning | sentence-transformers direct |
| UMAP | dimensionality reduction | visualise/cluster embeddings | t-SNE |
| HF Inference (Mixtral) | hosted LLM | classify profile hooks | OpenAI / local classifier |
| XGBoost | gradient-boosted trees | predict earnings | LightGBM, CatBoost |

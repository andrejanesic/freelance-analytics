# Freelance Analytics

![Python](https://img.shields.io/badge/python-3.11-blue)

A **university research project** (non-commercial / academic): an end-to-end data
pipeline that **scrapes the freelancer/remote-job market** (a freelance
marketplace and two remote-job boards) and **mines it** to understand where
freelancers are, what skills they sell, how they price themselves, and what — if
anything — predicts their earnings.

The analysis covers ~**956 freelance-marketplace profiles** distilled from **24,042
scraped JSON records** (12,840 profile + 11,201 work-history files), plus
continuously-polled job feeds from two remote-work boards.

## Pipeline

```mermaid
flowchart LR
    MKT[Marketplace scraper<br/>resumable, Selenium fallback]
    BA[Job Board A<br/>polling daemon]
    BB[Job Board B<br/>polling daemon]
    RAW[(raw JSON / text<br/>content-hashed)]
    NLP[NLP<br/>embeddings · clustering<br/>LDA · TF-IDF]
    ML[Modeling<br/>feature eng · PCA · XGBoost]
    VIZ[Geo & earnings<br/>visualisation]

    MKT --> RAW
    BA --> RAW
    BB --> RAW
    RAW --> NLP
    RAW --> VIZ
    RAW --> ML
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for a component-by-component
walkthrough of *why* each tool was chosen (and the alternatives).

## Key findings

A few highlights below; the full aggregate tables (topics, TF-IDF phrases,
clusters, country counts) live in [`docs/FINDINGS.md`](docs/FINDINGS.md).

> ⚠️ The seed search query was .NET/web-development heavy, so the sample skews
> toward that niche — visible in the term charts below. Findings describe *this
> sample*, not the whole platform.

### Freelancer supply is concentrated in a few countries
India (261), the USA (129), Pakistan (123) and Ukraine (64) account for the bulk
of profiles; everything else is a long tail.

![Profiles by country](docs/figures/profiles-by-country.png)

### Job titles are dominated by a narrow skill vocabulary
After stop-word removal, profile titles cluster tightly around
`developer`, `.net`, `full-stack`, `C#`, `web`, `angular`, and `react`.

![Title term frequency](docs/figures/title-term-frequency.png)

### Skills group into coherent themes
Embedding each term (BAAI `bge-small-en-v1.5`), reducing with UMAP, and
clustering (K-means) recovers sensible skill families — frontend, .NET/Microsoft
stack, cloud, AI, seniority signals — rather than noise.

![UMAP term clusters](docs/figures/umap-term-clusters.png)
![Skill term clusters](docs/figures/skill-term-clusters.png)

### Rates cluster low, with a heavy right tail
Hourly rates (all USD) sit around a low median (red line), with the USA carrying
the highest median and the fattest tail of premium rates.

![Hourly rate by country](docs/figures/hourly-rate-by-country.png)

Estimated earnings (`rate × hours`) are extremely right-skewed — a handful of
freelancers dominate, and the distribution is only legible on log–log axes.

![Earnings distribution](docs/figures/earnings-distribution.png)

### Earnings are hard to predict from profile features
After heavy feature engineering (one-hot skills, lemmatised bag-of-words,
encoded categoricals), PCA shows the variance collapsing onto essentially **one
dominant component** — the features are highly collinear. An XGBoost regressor
trained on the PCA components therefore found limited signal: profile metadata
alone doesn't cleanly explain who earns the most.

![PCA reduced data](docs/figures/pca-3d.png)

## Tech stack

| Area | Tools |
|------|-------|
| Scraping | `requests`, `BeautifulSoup`/`lxml`, `Selenium`, `multiprocessing` |
| Data & viz | `pandas`, `NumPy`, `GeoPandas`, `matplotlib`, `seaborn` |
| NLP | `NLTK`, `spaCy`, `scikit-learn` (LDA, TF-IDF), HuggingFace + `sentence-transformers` embeddings, `UMAP` |
| Modeling | `scikit-learn` (PCA, preprocessing), `XGBoost` |

## Repository layout

```
src/freelance_analytics/
├── config.py                 # env-driven settings — NO secrets in code
├── scrapers/
│   ├── http.py               # shared fetch/headers/back-off + Selenium fallback
│   ├── marketplace.py        # resumable talent-search + profile/work-history
│   ├── jobboard_a.py         # polling daemon
│   └── jobboard_b.py         # polling daemon
└── analysis/transform.py     # pure, tested data-shaping helpers
notebooks/analysis.py         # the exploratory analysis (jupytext percent format)
docs/
├── ARCHITECTURE.md           # design rationale + alternatives
├── FINDINGS.md               # full aggregate results: topics, TF-IDF, clusters
└── figures/                  # charts used above
tests/                        # unit tests for the pure helpers
```

## Getting started

```bash
make install                  # poetry install + spaCy model
cp .env.example .env          # then paste a marketplace session cookie into MARKETPLACE_COOKIE

# Collect
make scrape-mkt Q="python developer" R=1-10   # marketplace talent search
make scrape-daemons                            # Job Board A + B pollers

# Analyse
make notebook                 # open notebooks/analysis.py in Jupyter

# Develop
make test                     # pytest
make lint                     # ruff
```

## Data & ethics

This is a **university research project**, carried out on a non-commercial,
academic basis. The scrapers are rate-limited and polite, no scraped data is
committed or redistributed, and the marketplace scraper requires **your own** logged-in
session supplied at runtime — there are no credentials in this repository. Respect
each platform's Terms of Service before running.

> **Note — this repository has been sanitised.** The real platform names and the
> identifying URLs, API paths, and HTML selectors have been removed: the sources
> are referred to generically (a freelance marketplace and two job boards) and the
> scraper endpoints/selectors are illustrative placeholders, not real services.
> No personally identifiable information from scraped profiles is included
> anywhere in the repo — all published results are aggregate.

## License & use

**All rights reserved.** This repository is published for academic and portfolio
purposes only. No license is granted to use, copy, modify, or distribute the code
or its outputs. Please get in touch if you'd like to reference or build on it.

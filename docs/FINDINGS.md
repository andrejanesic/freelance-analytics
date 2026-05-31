# Findings

Aggregate results from the analysis of ~**956 freelance-marketplace profiles**
(distilled from 24,042 scraped JSON records). All tables below are aggregate —
no personal data. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for how each result
was produced.

> The seed search query was .NET/web-development heavy, so the sample skews
> toward that niche. These describe *this sample*, not the whole platform.

## Geography

Supply is concentrated in a few countries; the rest is a long tail.

| Rank | Country | Profiles |
|---:|---|---:|
| 1 | India (IND) | 261 |
| 2 | United States (USA) | 129 |
| 3 | Pakistan (PAK) | 123 |
| 4 | Ukraine (UKR) | 64 |
| 5 | United Kingdom (GBR) | 25 |
| 6 | Egypt (EGY) | 24 |
| 7 | Turkey (TUR) | 22 |
| 8 | Philippines (PHL) | 19 |
| 9 | Canada (CAN) | 16 |
| 10 | Vietnam (VNM) | 15 |

![Profiles by country](figures/profiles-by-country.png)

## The skill landscape

Embedding each title/skill term (BAAI `bge-small-en-v1.5`) and projecting with
UMAP lays out the whole vocabulary by meaning — related skills sit together.

![Skill landscape](figures/skill-landscape.png)

Clustering that space (K-means) yields coherent skill families. Representative
(highest-count) term per major cluster:

`developer` · `net` · `angular` · `software` · `expert` · `web` · `full` ·
`azure` · `stack` · `c` · `asp` · `senior` · `certified` · `ai` · `cloud`

## Description topics (LDA, 15 topics)

| # | Top words |
|---:|---|
| 1 | net, development, experience, years, asp |
| 2 | development, web, solutions, expertise, developer |
| 3 | software, development, years, experience, team |
| 4 | blockchain, software, smart, business, decentralized |
| 5 | development, moodle, experience, game, mobile |
| 6 | salesforce, zendesk, experience, developer, work |
| 7 | net, web, asp, experience, sql |
| 8 | theme, data, analytics, wordpress, look |
| 9 | js, react, aws, api, mongodb |
| 10 | azure, data, epicor, power, cloud |
| 11 | project, development, js, get, team |
| 12 | development, wordpress, web, work, php |
| 13 | development, experience, web, software, python |
| 14 | power, microsoft, dynamics, business, sharepoint |
| 15 | aws, solutions, experience, data, project |

## Distinctive phrases (TF-IDF)

What sets profiles apart, by n-gram order (top terms by summed TF-IDF):

| 1-gram | 2-gram | 3-gram | 4-gram |
|---|---|---|---|
| net | asp net | asp net mvc | net mvc asp net |
| development | net core | asp net core | asp net mvc asp |
| web | years experience | developer years experience | net core asp net |
| experience | sql server | net asp net | asp net asp net |
| asp | html css | mvc asp net | net asp net mvc |
| software | net mvc | html css javascript | core asp net mvc |
| sql | software development | net net core | mvc asp net core |
| years | web applications | asp net web | net developer years experience |
| developer | developer years | ms sql server | asp net core mvc |
| applications | web api | sql server mysql | asp net web api |
| end | web development | net mvc asp | asp net mvc web |
| js | entity framework | core asp net | small medium sized businesses |

The vocabulary is dominated by the Microsoft/.NET web stack (ASP.NET, MVC,
Entity Framework, SQL Server), with a secondary JS/React/AWS cluster.

## Pricing & earnings

- Hourly rates are all quoted in **USD**; the median is low, with the **USA**
  carrying the highest median and the fattest tail of premium rates.

  ![Hourly rate by country](figures/hourly-rate-by-country.png)

- Estimated earnings (`hourly rate × total hours`) are **extremely
  right-skewed** — a handful of freelancers dominate; only legible on log–log axes.

  ![Earnings distribution](figures/earnings-distribution.png)

- Profile **description length has no visible relationship** with earnings —
  longer self-descriptions don't track higher earners.

  ![Description length vs earnings](figures/description-length-vs-earnings.png)

## Why earnings resist prediction

After feature engineering (one-hot skills, lemmatised bag-of-words, encoded
categoricals, z-scored), PCA shows the variance collapsing onto essentially
**one dominant component** — the features are highly collinear, with a couple of
extreme outliers. An XGBoost regressor on the PCA components therefore found
limited signal: profile metadata alone doesn't cleanly explain who earns most.

![PCA 2D pairs](figures/pca-2d-pairs.png)

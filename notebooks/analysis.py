# %% [markdown]
# # Freelance Marketplace Analysis
# 

# %% [markdown]
# ## Setup
# 

# %%
import os
import re
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import geopandas as gpd
import nltk
from transformers import pipeline
import requests
import time
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import editdistance
import spacy

load_dotenv()

# %% [markdown]
# ## Data Exploration
# 

# %%
# Total number of data files
len(os.listdir("./in/marketplace"))

# %%
# Get typical file naming
for i in range(10):
    d = os.listdir("./in/marketplace")
    random.shuffle(d)
    print(d[i])

# %%
# Number of different types of data files
d = os.listdir("./in/marketplace")
print(len([f for f in d if "profile" in f]))
print(len([f for f in d if "work" in f]))

# %%
# Sample profile
d = os.listdir("./in/marketplace")
d = [f for f in d if "profile" in f]
random.shuffle(d)
with open(f"./in/marketplace/{d[0]}", "r", encoding="utf-8") as f:
    print(f.read())

# %%
# Number of base profiles (non-specialized)
d = os.listdir("./in/marketplace")
d = [f for f in d if "profile" in f]
c = 0
for fp in d:
    with open(f"./in/marketplace/{fp}", "r", encoding="utf-8") as f:
        if "selectedOccupation" not in f.read():
            c += 1
print(c)

# %%
# Load base profiles
profiles = []
d = os.listdir("./in/marketplace")
d = [f for f in d if "profile" in f]
for fp in d:
    with open(f"./in/marketplace/{fp}", "r", encoding="utf-8") as f:
        data = f.read()
        if "selectedOccupation" not in data:
            profiles.append(json.loads(data))
random.shuffle(profiles)
print(json.dumps(profiles[0], indent=4))

# %%
# Some jobs not completed
print(len([x for x in profiles if not x["results"]]))
profiles = [x for x in profiles if x["results"]]
for p in profiles:
    assert len(p["results"]) == 1

# %%
# Extract only job result
profiles = [x["results"][0] for x in profiles]
print(profiles[0])

# %%
# Keep only fancy skill names from skills list
for p in profiles:
    p["profile"]["profile"]["skills"] = [
        x["prettyName"] for x in p["profile"]["profile"]["skills"]
    ]

# %%
# Helper function for flattiing nested dictionaries
def flatten(d: dict[str, any], parent_key="") -> dict[str, any]:
    items = []
    for k, v in d.items():
        if parent_key:
            k = k[0].upper() + k[1:]
        new_key = f"{parent_key}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten(v, new_key).items())
        else:
            items.append((new_key, v))
    assert len(set(x[0] for x in items)) == len(items)
    return dict(items)

# %%
# Prepare for DF
profiles = [
    {
        **flatten(p["profile"]["identity"]),
        **flatten(p["profile"]["profile"]),
        **flatten(p["profile"]["stats"]),
    }
    for p in profiles
]
print(json.dumps(profiles[0], indent=4))

# %%
# Create DF
pd.set_option("display.max_columns", None)
df = pd.DataFrame(profiles)
df.describe()

# %%
# Create geo map of countries with color based on profile count
countries = df["locationCountryCodeIso3"].value_counts().reset_index()
world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
world = world.merge(
    countries, how="left", left_on="iso_a3", right_on="locationCountryCodeIso3"
)
world.fillna(0, inplace=True)

# Step 5: Plot the map
fig, ax = plt.subplots(1, 1)
world.plot(
    column="count",
    ax=ax,
    legend=True,
    legend_kwds={"label": "Number of profiles by country", "orientation": "horizontal"},
    cmap="OrRd",
)
plt.show()

display(countries.sort_values("count", ascending=False)[:10])

# %%


# %%
nltk.download("stopwords")
stopwords = set(nltk.corpus.stopwords.words("english"))

# Title: get most common terms
terms = (
    df["title"]
    .str.replace(r"[^\w\s]+", " ", regex=True)
    .str.replace(r"\d+", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.lower()
    .str.split(" ")
    .explode()
    .value_counts()
    .reset_index()
)
terms.columns = ["term", "count"]
terms = terms[~terms["term"].isin(stopwords)]
terms = terms[terms["term"].str.len() > 0]

# Get terms by limiting max one per title
terms_lim = (
    df["title"]
    .str.replace(r"[^\w\s]+", " ", regex=True)
    .str.replace(r"\d+", "", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.lower()
    .str.split(" ")
    .apply(set)
    .explode()
    .value_counts()
    .reset_index()
)
terms_lim.columns = ["term", "count"]
terms_lim = terms[~terms["term"].isin(stopwords)]
terms_lim = terms[terms["term"].str.len() > 0]

pd.set_option("display.max_colwidth", None)
display(df["title"].sample(10).to_frame())

# Plot side by side on two figures
fig, axs = plt.subplots(1, 2, figsize=(15, 5))
sns.barplot(
    data=terms[:20], x="count", y="term", ax=axs[0], palette="viridis", hue="term"
)
sns.barplot(
    data=terms_lim[:20], x="count", y="term", ax=axs[1], palette="viridis", hue="term"
)
axs[0].set_title("Title term count")
axs[1].set_title("Title term count (max one per title)")
plt.show()

# %%
from sklearn.cluster import AgglomerativeClustering
import numpy as np

# Get tail end of title terms -> top 75% have 3 or less occurences
terms.describe()

# Get most common terms
terms_cmn = terms.iloc[: int(len(terms) * 0.25)]
display(terms_cmn)

# Load embedder from langchain and huggingface
from langchain_huggingface import HuggingFaceEmbeddings

model_name = "BAAI/bge-small-en-v1.5"
embed = HuggingFaceEmbeddings(model_name=model_name)
_ = embed.embed_query("Hello, world!")

# Get the embeddings for the terms
terms = terms.sort_values("term", ascending=True)
term_embeddings = []
for term in terms["term"]:
    embedding = embed.embed_query(term)
    term_embeddings.append(embedding)

term_embeddings = np.array(term_embeddings)

# %%
# Reduce dimensions of embeddings
from sklearn.cluster import KMeans
import umap.umap_ as umap

# n_neighbors tested experimentally
reducer = umap.UMAP(n_neighbors=50, min_dist=0.1, n_components=2, random_state=42)
umap_embeddings = reducer.fit_transform(term_embeddings)

# Plot the UMAP embeddings with the associated word on the legend
plt.figure(figsize=(20, 20))
plt.scatter(umap_embeddings[:, 0], umap_embeddings[:, 1], s=5)
for i, term in enumerate(terms["term"]):
    plt.text(umap_embeddings[i, 0], umap_embeddings[i, 1], term)
plt.show()

# %%
# Attempt cluster with k-means
from sklearn.cluster import KMeans

wcss = []
clusters_range = range(1, 32)
for i in clusters_range:
    kmeans = KMeans(
        n_clusters=i,
        init="k-means++",
        max_iter=500,
        n_init=16,
        random_state=42,
    )
    kmeans.fit(umap_embeddings)
    wcss.append(kmeans.inertia_)

# Plot the WCSS values
plt.figure(figsize=(10, 5))
plt.plot(clusters_range, wcss)
plt.title("Identify optimal number of clusters")
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.show()

# %%
# Use optimal clusters count
optimal_clusters = 16
kmeans_optimal = KMeans(
    n_clusters=optimal_clusters,
    init="k-means++",
    max_iter=300,
    n_init=10,
    random_state=42,
)
kmeans_optimal.fit(umap_embeddings)
cluster_labels_optimal = kmeans_optimal.labels_

# Plot the results with optimal clusters
plt.figure(figsize=(10, 8))
plt.scatter(
    umap_embeddings[:, 0],
    umap_embeddings[:, 1],
    c=cluster_labels_optimal,
    cmap="Spectral",
    s=5,
)
plt.title("UMAP projection with optimal clusters", fontsize=20)
plt.show()

# %%
# Get term closest to cluster center for each cluster
terms_clustered = terms.copy()
terms_clustered["cluster"] = kmeans_optimal.labels_
for c in kmeans_optimal.labels_:
    # Get 10 sample terms for each cluster
    print(
        terms_clustered.loc[terms_clustered["cluster"] == c]
        .sample(10)["term"]
        .tolist(),
    )
terms_clustered["total"] = terms_clustered.groupby("cluster")["count"].transform("sum")
terms_clustered = terms_clustered.groupby("cluster").apply(
    lambda x: x.loc[x["count"].idxmax()]
)
terms_clustered = terms_clustered.reset_index(drop=True)
terms_clustered = terms_clustered.sort_values("total", ascending=False)
terms_clustered = terms_clustered.reset_index(drop=True)
display(terms_clustered)

# Plot the results on bar chart with color map, ascending from top to bottom count
plt.figure(figsize=(10, 8))
sns.barplot(
    data=terms_clustered,
    x="total",
    y="term",
    palette="viridis",
    hue="cluster",
    dodge=False,
)
plt.title("Clustered terms by count", fontsize=20)
plt.show()

# %%
from sklearn.cluster import AgglomerativeClustering

# Hierarchical agglomerative group-average clustering
cluster = AgglomerativeClustering(n_clusters=16, linkage="average")
cluster_labels = cluster.fit_predict(term_embeddings)
terms_clustered = terms.copy()
terms_clustered["cluster"] = cluster_labels
terms_clustered["total"] = terms_clustered.groupby("cluster")["count"].transform("sum")
terms_clustered = terms_clustered.groupby("cluster").apply(
    lambda x: x.loc[x["count"].idxmax()]
)
terms_clustered = terms_clustered.reset_index(drop=True)
terms_clustered = terms_clustered.sort_values("total", ascending=False)
terms_clustered = terms_clustered.reset_index(drop=True)
display(terms_clustered)

# %%
# Apply K-means but make groups of n_terms or less; number determined experimentally
n_terms = 5
n_clusters = int(len(terms) / n_terms)
kmeans_optimal = KMeans(
    n_clusters=n_clusters,
    init="k-means++",
    max_iter=500,
    n_init=10,
    random_state=42,
)
kmeans_optimal.fit(umap_embeddings)
cluster_labels_optimal = kmeans_optimal.labels_

# Plot the results with optimal clusters
plt.figure(figsize=(10, 8))
plt.scatter(
    umap_embeddings[:, 0],
    umap_embeddings[:, 1],
    c=cluster_labels_optimal,
    cmap="Spectral",
    s=5,
)
plt.title("UMAP projection with optimal clusters", fontsize=20)

# Aggregate terms into clusters so that term=term0,term1,term2,... and count =sum(counts)
terms_clustered = terms.copy()
terms_clustered["cluster"] = cluster_labels_optimal
terms_clustered = (
    terms_clustered.groupby("cluster")
    .agg(
        terms=pd.NamedAgg(column="term", aggfunc=lambda x: ", ".join(x)),
        counts=pd.NamedAgg(column="count", aggfunc="sum"),
    )
    .sort_values("counts", ascending=False)
    .reset_index(drop=True)
)
display(terms_clustered[:15])

# Plot the results on bar chart with color map, ascending from top to bottom count
plt.figure(figsize=(10, 8))
sns.barplot(
    data=terms_clustered[:15],
    x="counts",
    y="terms",
    palette="viridis",
    hue="terms",
    dodge=False,
)
plt.title("Clustered terms by count", fontsize=20)
plt.show()

# %%
# Draw heat map of top terms and top countries
terms_countries = df[["title", "locationCountryCodeIso3"]].copy()
terms_countries["term"] = (
    terms_countries["title"]
    .str.replace(r"[^\w\s]+", " ", regex=True)
    .str.replace(r"\d+", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.lower()
    .str.split(" ")
)
terms_countries = terms_countries.explode("term").drop(columns=["title"])
terms_countries = terms_countries[~terms_countries["term"].isin(stopwords)]
terms_countries = terms_countries[terms_countries["term"].str.len() > 0]
terms_countries = (
    terms_countries.groupby(["term", "locationCountryCodeIso3"])
    .size()
    .unstack()
    .fillna(0)
    .sort_values("term", ascending=True)
)

# Add cluster labels
terms_countries["cluster"] = cluster_labels_optimal

# Group by country and by cluster into sum
terms_countries_clustered = terms_countries.groupby("cluster").sum()
terms_countries_clustered["total"] = terms_countries_clustered.sum(axis=1)
terms_countries_clustered.sort_values("total", ascending=False, inplace=True)
terms_countries_clustered = terms_countries_clustered[:15]
terms_countries_clustered["terms"] = terms_clustered["terms"]

# Pivot table
terms_countries_clustered = terms_countries_clustered.drop(columns="total")
terms_countries_clustered = terms_countries_clustered.T
display(terms_countries_clustered)

# Remove countries with all zero values
terms_countries_clustered = terms_countries_clustered.loc[
    :, (terms_countries_clustered != 0).any(axis=0)
]

# Make the top index be the terms, not the term index
terms_countries_clustered.columns = terms_countries_clustered.iloc[-1].values
terms_countries_clustered = terms_countries_clustered.iloc[:-1]

# Normalize values with stdev; watch out for div by zero:
terms_countries_clustered = terms_countries_clustered.apply(
    lambda x: (x - x.mean()) / x.std() if x.std() != 0 else x
)

# Create the heatmap plot
fig, ax = plt.subplots(figsize=(32, 24))
heatmap = ax.imshow(
    terms_countries_clustered.to_numpy(dtype=int).T,
    cmap="OrRd",
)

ax.set_xticks(range(len(terms_countries_clustered.index)))
ax.set_xticklabels(terms_countries_clustered.index)
ax.set_yticks(range(len(terms_countries_clustered.columns)))
ax.set_yticklabels(terms_countries_clustered.columns)
ax.grid(which="both", color="k", linestyle="--", linewidth=0.5)
plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor")
cbar = plt.colorbar(heatmap, ax=ax, shrink=0.15)
ax.set_title("Heatmap Plot: Top terms standardized by country")
ax.set_xlabel("Country")
ax.set_ylabel("Term")

# Show the plot
plt.show()

# %%
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Description analysis: clean
descriptions = (
    (
        df["description"]
        .str.lower()
        .str.replace(r"[^\w\s]+", " ", regex=True)
        .str.replace(r"\d+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )
    .apply(lambda x: " ".join([w for w in x.split() if w not in stopwords]))
    .tolist()
)

vectorizer = CountVectorizer()
dtm = vectorizer.fit_transform(descriptions)

n_topics = 15
lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
lda.fit(dtm)

feature_names = vectorizer.get_feature_names_out()
topics = []
for topic_idx, topic in enumerate(lda.components_):
    topic_words = [feature_names[i] for i in topic.argsort()[: -5 - 1 : -1]]
    topics.append(topic_words)

# Print the topics
for topic_idx, topic in enumerate(topics):
    print(f"Topic #{topic_idx+1}:")
    print(", ".join(topic))
    print()

# %%
# TF-IDF: what are the things that set each profile apart?
from sklearn.feature_extraction.text import TfidfVectorizer

# Description analysis: clean
descriptions = (
    df["description"]
    .str.lower()
    .str.replace(r"[^\w\s]+", " ", regex=True)
    .str.replace(r"[\_]+", " ", regex=True)
    .str.replace(r"\d+", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
).tolist()

# TF-IDF on n-grams
for i in range(1, 5):
    vectorizer = TfidfVectorizer(
        analyzer="word", stop_words="english", ngram_range=(i, i)
    )
    tfidf_mat = vectorizer.fit_transform(descriptions)
    tfidf_tok = vectorizer.get_feature_names_out()
    df_tfidf_vec = pd.DataFrame(tfidf_mat.toarray(), columns=tfidf_tok)

    # Filter out zero-values
    df_tfidf_vec = df_tfidf_vec.loc[:, (df_tfidf_vec != 0).any(axis=0)]
    df_tfidf_vec = df_tfidf_vec.sum(axis=0)
    df_tfidf_vec.sort_values(ascending=False, inplace=True)
    print(f"TF-IDF: {i}-grams")
    display(df_tfidf_vec[:25].to_frame("tfidf"))

    print("Group by identical word sets")
    df_tfidf_vec = df_tfidf_vec.reset_index()
    df_tfidf_vec["wordset"] = df_tfidf_vec["index"].apply(
        lambda x: " ".join(sorted(x.split()))
    )
    df_tfidf_vec.rename(columns={0: "tfidf"}, inplace=True)
    df_tfidf_vec = (
        df_tfidf_vec.groupby("wordset")
        .agg(tfidf=("tfidf", "sum"))
        .reset_index()
        .sort_values("tfidf", ascending=False)
    )
    display(df_tfidf_vec[:25])

# %%
# Analysis of profiles with high hours and rates
import math


# Plot by country
assert (df["hourlyRateCurrencyCode"] == "USD").all()
fig, ax = plt.subplots(figsize=(48, 8))
sns.boxplot(
    data=df.sort_values("locationCountryCodeIso3", ascending=True),
    x="locationCountryCodeIso3",
    y="hourlyRateAmount",
    ax=ax,
)
plt.axhline(df["hourlyRateAmount"].median(), color="r", linestyle="--")
plt.yticks(range(0, int(math.ceil(df["hourlyRateAmount"].max())), 10))
plt.show()

# %%
# Estimate earnings roughly
df["estEarnings"] = df["hourlyRateAmount"] * df["totalHours"]
display(
    df[["firstName", "estEarnings", "locationCountryCodeIso3"]]
    .sort_values("estEarnings", ascending=False)
    .head(10)
)

# Plot the earnings distribution
fig, ax = plt.subplots(figsize=(12, 4))
sns.histplot(
    df[df["estEarnings"] < df["estEarnings"].quantile(0.99)]["estEarnings"],
    bins=100,
    ax=ax,
    kde=True,
    color="b",
)
plt.yscale("log")
plt.xscale("log")
plt.axhline(100, color="g", linestyle="--")
plt.axhline(10, color="g", linestyle="--")
plt.axhline(1, color="g", linestyle="--")
plt.axvline(df["estEarnings"].median(), color="r", linestyle="--")
plt.axvline(10e4, color="r", linestyle="--")
plt.axvline(10e5, color="r", linestyle="--")
plt.show()

# %%
# Profile description length with earnings
fig, ax = plt.subplots(figsize=(12, 4))
# Add description length, standardized
df["descriptionLength"] = df["description"].str.len()
df["descriptionLengthNormalized"] = (
    df["descriptionLength"] - df["descriptionLength"].mean()
) / df["descriptionLength"].std()
sns.scatterplot(
    data=df,
    x="estEarnings",
    y="descriptionLengthNormalized",
    ax=ax,
    alpha=0.5,
    color="b",
)
plt.xscale("log")
plt.axvline(df["estEarnings"].median(), color="r", linestyle="--")
plt.show()

# %%
# Find frequency of words in comparison with earnings
ngrams = 2
ngrams_earnings = df[["uid", "description", "estEarnings"]].copy()
ngrams_earnings["description"] = (
    ngrams_earnings["description"]
    .str.lower()
    .str.replace(r"[^\w\s]+", " ", regex=True)
    .str.replace(r"[\-\_]+", " ", regex=True)
    .str.replace(r"\d+", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .apply(lambda x: " ".join([w for w in x.split() if w not in stopwords]))
)
ngrams_earnings["ngrams"] = ngrams_earnings["description"].apply(
    lambda x: list(nltk.ngrams(x.split(), n=ngrams))
)
ngrams_earnings = ngrams_earnings[ngrams_earnings["ngrams"].str.len() > 0]
ngrams_earnings.drop(columns="description", inplace=True)

# Get TF
ngrams_earnings["tf"] = ngrams_earnings["ngrams"].apply(lambda xs: 1 / len(xs))
ngrams_earnings = ngrams_earnings.explode("ngrams")
ngrams_earnings = ngrams_earnings.groupby(["uid", "ngrams"])["tf"].sum().unstack()

# Get IDF and multiply
ngrams_earnings = ngrams_earnings.fillna(0) * (
    -np.log(ngrams_earnings.count() / ngrams_earnings.shape[0])
)
ngrams_earnings = pd.DataFrame(ngrams_earnings.to_records())
ngrams_earnings = ngrams_earnings.join(df.set_index("uid")["estEarnings"], on="uid")

# Reformat table so uid, ngram is col
ngrams_earnings = ngrams_earnings.melt(
    id_vars=["uid", "estEarnings"], var_name="ngram", value_name="tfidf"
)

# %%
display(ngrams_earnings.sort_values("tfidf", ascending=False).head(10))

# %%
# Get top n ngrams in each earnings quantile:
top_ngrams = 10
quantiles = [0.5, 0.75, 0.9, 1]
with pd.option_context("display.max_rows", len(quantiles) * top_ngrams):
    ngrams_earnings["quantile"] = pd.qcut(ngrams_earnings["estEarnings"], quantiles)
    display(
        ngrams_earnings.groupby("quantile", observed=False)
        .apply(lambda x: x.sort_values("tfidf", ascending=False).head(top_ngrams))
        .melt(id_vars=["quantile", "uid", "estEarnings", "ngram"], var_name="tfidf")
        .reset_index(drop=True)
        .sort_values(["quantile", "tfidf"], ascending=False)
        .reset_index(drop=True)
    )

# %%
# Get the first sentence ("the hook")
hooks = df[["description"]].copy()
hooks["hook"] = (
    df["description"]
    .str.strip()
    .str.replace(r"\s+", " ")
    .apply(lambda x: x[: min(len(x), 120)])
)
display(hooks.sample(3))

# %%
# See what we can classify hooks as; proposed by an LLM
hooks["hook"] = hooks["hook"].str.replace(r"\s+", " ", regex=True)


def infer_text(x: str, len_: int = 500) -> str:
    client = InferenceClient(
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
        token=os.getenv("HUGGINGFACE_API_KEY"),
    )

    res = ""
    try:
        for message in client.chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": x,
                }
            ],
            max_tokens=len_,
            stream=True,
        ):
            res += message.choices[0].delta.content
    except Exception as e:
        print(f"Error during inference, sleeping 30s: {e}")
        time.sleep(30)
        return None

    time.sleep(1)
    return res


instr = (
    lambda x: f"You are a text classification agent. Output 3 classes, separated by commas that the below text can be classified as. Do NOT output anything else.\n\nTEXT:\n{x}"
)
hooks_classes = (
    hooks.sample(50)["hook"].apply(instr).apply(lambda x: infer_text(x, len_=10))
)
display(hooks_classes)

# %% [markdown]
# ## Train Model

# %%
# Feature prep for regression: attempt to estimate hourly rate based on all given params
data = df.copy()
data.drop(
    [
        "userId",
        "ciphertext",
        "recno",
        "locationCountry",
        "locationCity",
        "legacyCiphertext",
        "uid",
        "edcUserId",
        "name",
        "shortName",
        "locationCountryTimezone",
        "locationWorldRegion",
        "locationState",
        "locationCountryCodeIso2",
        "locationCountryCode",
        "portraitPortrait",
        "portraitBigPortrait",
        "portraitSmallPortrait",
        "portraitOriginalPortrait",
        "portraitPortrait500",
        "pciAction",
        "pciActionCredit",
        "pciActual",
        "pciTs",
    ],
    axis=1,
    inplace=True,
)

display(data.sample(1))

# %%
# Unpack skills
skills = data["skills"].apply(lambda x: set(x))
skills = skills.explode().unique()
skills = set(skills)
display(list(skills)[:5])
display(len(skills))

# %%
# Attempt condense skills; match similar skills with Levenshtein dist
skills = list({x.lower() for x in skills})
skills_lev = {
    x: {y: None for y in list(skills[i + 1 : len(skills)])}
    for i, x in enumerate(skills)
}
display(len(skills_lev[skills[0]]))
display(skills[-3])
display(skills_lev[skills[-3]])

# Get lev dist
for k, v in skills_lev.items():
    for k_ in v.keys():
        skills_lev[k][k_] = editdistance.eval(k, k_)

# Lots of skills with just one char diff, can't condense further
skills_lev_low = [
    (k, k_) for k, v in skills_lev.items() for k_, v_ in v.items() if v_ <= 1
]
display(skills_lev_low)

# %%
# Add unpacked skills to data
from warnings import simplefilter

simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

data["skills"] = data["skills"].apply(lambda xs: {x.lower() for x in xs})
for s in skills:
    data["skill_" + s] = data["skills"].apply(lambda xs: s in xs)
data = data.copy()  # Defrag df
data.drop("skills", axis=1, inplace=True)
display(data.sample(1))

# TODO skills may be better off being pre-processed with an RNN into a param

# %%
!python -m spacy download en_core_web_sm

# %%
# Tokenize & lemmatize titles & descriptions
nlp = spacy.load("en_core_web_sm")
data["title"] = data["title"].apply(lambda x: [t.lemma_ for t in nlp(x)])
data["description"] = data["description"].apply(lambda x: [t.lemma_ for t in nlp(x)])

# Remove stopwords and punctuation
pat = r"^[\s\d\.,;:/\\?\|~!@#\$%\^&\*\(\)\{\}\[\]_\-+='\"]+$"
for col_ in ["title", "description"]:
    data[col_] = (
        data[col_]
        .apply(lambda xs: [x.lower() for x in xs])
        .apply(lambda xs: [x for x in xs if not re.match(pat, x)])
        .apply(lambda xs: [x for x in xs if x not in stopwords])
    )
display(data.sample(1))

# %%
# Apply BoW model to title and desc
for col_ in ["title", "description"]:
    cv = CountVectorizer(stop_words="english")
    x = cv.fit_transform(data[col_].apply(lambda xs: " ".join(xs)).tolist())
    x = pd.DataFrame(
        x.toarray(), columns=[col_ + "_" + s for s in cv.get_feature_names_out()]
    )
    assert len(x) == len(data)
    data = pd.concat([data, x], axis=1)

display(data.sample(1))
display(len(data.columns))

# %%
# Transform string values to ints
from sklearn.preprocessing import LabelEncoder

strcols = [
    x
    for x in data.columns
    if data[x].fillna("NA").apply(lambda y: type(y) == type("")).all()
]
print("String cols:", strcols)
display(data[strcols].sample(5))

# %%
# First name not needed
data = data.drop(columns=["firstName"])

# %%
# ID not needed, just whether exists or not
display(
    data[data["agencyRef"].apply(lambda x: x is None or not re.match(r"^\d+$", x))][
        "agencyRef"
    ].unique()
)
display(
    data[data["agencyUid"].apply(lambda x: x is None or not re.match(r"^\d+$", x))][
        "agencyUid"
    ].unique()
)

data["agencyRef"] = data["agencyRef"].apply(lambda x: 0 if x is None else 1).astype(int)
data["agencyUid"] = data["agencyUid"].apply(lambda x: 0 if x is None else 1).astype(int)

# %%
for col_ in ["responsiveState", "topRatedStatus", "topRatedPlusStatus", "idBadgeStatus"]:
    display(data[col_].unique())
    data[col_] = data[col_].apply(lambda x: "" if x == None else x)
    display(data[col_].unique())

# %%
# Map dates to ints
display(len(data[data["memberSince"].apply(lambda x: not x)]["memberSince"]))
display(len(data[data["lastWorkedOn"].apply(lambda x: not x)]["lastWorkedOn"]))

data["memberSince"] = pd.to_datetime(
    data["memberSince"].apply(lambda x: x[:19]), format="%Y-%m-%dT%H:%M:%S"
)
data["lastWorkedOn"] = pd.to_datetime(
    data["lastWorkedOn"]
    .apply(lambda x: x or "2000-01-01T00:00:00Z")
    .apply(lambda x: x[:19]),
    format="%Y-%m-%dT%H:%M:%S",
)

display(len(data[data["memberSince"].apply(lambda x: not x)]["memberSince"]))
display(len(data[data["lastWorkedOn"].apply(lambda x: not x)]["lastWorkedOn"]))

# Round to day
data["memberSince"] = data["memberSince"].dt.floor("d")
data["lastWorkedOn"] = data["lastWorkedOn"].dt.floor("d")

# Transform to int
data["lastWorkedOn"] = (data["lastWorkedOn"] - data["lastWorkedOn"].max()).dt.days
data["memberSince"] = (data["memberSince"].max() - data["memberSince"]).dt.days

data.sample(1)[["lastWorkedOn", "memberSince"]]

# %%
# All USD, drop
display(data["hourlyRateCurrencyCode"].unique())
data = data.drop(columns=["hourlyRateCurrencyCode"])

# %%
# Map strings to int labels
label_encoders = {}
for col_ in data.columns:
    if data[col_].apply(lambda x: type(x) == type("")).all():
        le = LabelEncoder()
        data[col_] = le.fit_transform(data[col_])
        label_encoders[col_] = le
        print(col_)
display(data.sample(1)[label_encoders.keys()])

# %%
# Map bool cols
for col_ in data.columns:
    if data[col_].apply(lambda x: type(x) == type(True)).all():
        data[col_] = data[col_].apply(lambda x: 1 if x else 0)
        print(col_)

# %%
# Drop title and desc
data_ = df.copy()
data = data.drop(columns=["title", "description"])
display(data.sample(1))

# %%
# All columns should now be int or float vals
for col_ in data.columns:
    assert data[col_].apply(lambda x: type(x) in {type(1), type(1.1)}).all()

# %%
# Fill NAs and nulls
from tqdm import tqdm

for col_ in tqdm(data.columns):
    idx = data[col_].isna() | data[col_].isnull()
    if len(data[idx][col_]) > 0:
        print(col_)
        display(data[col_].min())
        display(data[col_].max())

# %%
# Just one NA/null, remove for simplicity
data = data.drop(columns=["totalDraftPortfolioItems"])

# %%
while True:
    t = [x for x in data.columns if x.endswith("Norm")]
    if not t:
        break
    data.drop(columns=t, inplace=True)

# %%
# Define y-values
y_cols = ["hourlyRateAmount", "totalHours"]

y = pd.DataFrame(np.prod(data_[y_cols].values, axis=1))

fig, ax = plt.subplots(figsize=(12, 4))
sns.histplot(y, ax=ax, color="b", kde=True)
plt.title("y")
plt.show()

# Normalize
y = (y - y.mean()) / y.std()

fig, ax = plt.subplots(figsize=(12, 4))
sns.histplot(y, ax=ax, color="b", kde=True)
plt.title("y (norm)")
plt.show()

# Remove from data
data.drop(columns=y_cols, inplace=True)

# %%
# Transform each column into z-score; add "norm" suffix
data_ = data.copy()

cols_to_norm = [
    col_ for col_ in data.columns if not set(data[col_].unique()).issubset({0, 1})
]
other_cols = set(data.columns).difference(cols_to_norm)
assert len(cols_to_norm) + len(other_cols) == len(data.columns)

for col_ in tqdm(cols_to_norm):
    data[col_] = (data[col_] - data[col_].mean()) / data[col_].std()

# Add suffix
data.columns = [f"{x}Norm" for x in data.columns]
data = data.drop(columns=[x for x in data.columns if not x.endswith("Norm")])
assert len(data.columns) == len(cols_to_norm)  + len(other_cols)
display(data.sample(1))

# %%
# Check that features are in about the same range
print(data.min().min())
print(data.mean().mean())
print(data.median().median())
print(data.max().max())

# Plot mins and maxes
fig, ax = plt.subplots(figsize=(12, 4))
sns.histplot(data.min(), ax=ax, color="b", kde=True)
sns.histplot(data.max(), ax=ax, color="r", kde=True)
plt.show()

display(data.min().sort_values(ascending=True).head(3))
display(data.max().sort_values(ascending=False).head(3))

# %%
# Way too many points, apply PCA to reduce; attempt only 3 dims (easy to visualize)
from sklearn.decomposition import PCA
import mpl_toolkits.mplot3d
from itertools import combinations

display(data.shape)

n_components = 3
X = data.copy()
X = PCA(n_components).fit_transform(X, y)

# Plot 3D
fig = plt.figure(1, figsize=(12, 6))
ax = fig.add_subplot(1, 1, 1, projection="3d", elev=-150, azim=110)

ax.scatter(
    X[:, 0],
    X[:, 1],
    X[:, 2],
    c=y,
    s=40,
)

ax.set_title("PCA reduced data")
ax.set_xlabel("1st Eigenvector")
ax.xaxis.set_ticklabels([])
ax.set_ylabel("2nd Eigenvector")
ax.yaxis.set_ticklabels([])
ax.set_zlabel("3rd Eigenvector")
ax.zaxis.set_ticklabels([])
plt.show()

# Plot each two dimensions
fig = plt.figure(1, figsize=(16, 4))
for k, dims in enumerate(combinations(range(n_components), 2)):
    i, j = dims

    ax = fig.add_subplot(1, 3, k + 1)
    ax.scatter(X[:, i], X[:, j], c=y, s=40)
    ax.set_xlabel(f"{i}th Eigenvector")
    ax.set_ylabel(f"{j}th Eigenvector")

ax.set_title(f"PCA reduced data")
plt.show()

# %%
# Attempt regression with XGBoost
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedKFold

# Split train-test
n_train = int(len(X) * 0.8)
X_train, X_test = X[:n_train], X[n_train:]
y_train, y_test = y[:n_train], y[n_train:]

# Define model
model: XGBRegressor = XGBRegressor(
    n_estimators=1000,
    max_depth=7,
    eta=0.1,
    subsample=0.7,
    colsample_bytree=0.8,
)
model.fit(X_train, y_train)

# Evaluate train and test
sets = {"train": (X_train, y_train), "test": (X_test, y_test)}
for k, (X_, y_) in sets.items():
    y_pred = model.predict(X_).reshape(y_.shape)
    mse = np.mean((y_ - y_pred) ** 2)
    print(f"{k.capitalize()} MSE: {mse}")

# Plot error against each dim
y_pred = model.predict(X_test).reshape(y_test.shape)
fig = plt.figure(1, figsize=(3 * 5, 5))
for i in range(X_test.shape[1]):
    ax = fig.add_subplot(1, X_test.shape[1], i + 1)
    ax.scatter(X_test[:, i], y_test, c="red", s=15, marker="o")
    ax.scatter(X_test[:, i], y_pred, c="blue", s=15, marker="+")
    ax.set_title(f"Error vs {i}th Eigenvector")
    ax.set_xlabel(f"{i}th Eigenvector")
    ax.set_ylabel("Prediction & error")
plt.show()

# %%
# Increase dimensionality for possibly better results:
for n_components in range(3, 10):
    print(f"Using n = {n_components} dimensions")
    X = data.copy()
    X = PCA(n_components).fit_transform(X, y)

    # Split train-test
    n_train = int(len(X) * 0.8)
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    # Define model
    model: XGBRegressor = XGBRegressor(
        n_estimators=1000,
        max_depth=7,
        eta=0.1,
        subsample=0.7,
        colsample_bytree=0.8,
    )
    model.fit(X_train, y_train)

    # Evaluate train and test
    sets = {"train": (X_train, y_train), "test": (X_test, y_test)}
    for k, (X_, y_) in sets.items():
        y_pred = model.predict(X_).reshape(y_.shape)
        mse = np.mean((y_ - y_pred) ** 2)
        print(f"{k.capitalize()} MSE: {mse}")

    # Plot error against each dim
    y_pred = model.predict(X_test).reshape(y_test.shape)
    fig = plt.figure(1, figsize=(n_components * 5, 5))
    for i in range(X_test.shape[1]):
        ax = fig.add_subplot(1, X_test.shape[1], i + 1)
        ax.scatter(X_test[:, i], y_test, c="red", s=15, marker="o")
        ax.scatter(X_test[:, i], y_pred, c="blue", s=15, marker="+")
        ax.set_title(f"Error vs {i}th Eigenvector")
        ax.set_xlabel(f"{i}th Eigenvector")
        ax.set_ylabel("Prediction & error")
    plt.show()



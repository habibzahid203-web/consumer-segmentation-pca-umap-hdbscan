# Consumer Segmentation Pipeline — PCA + UMAP + HDBSCAN

An automated, fully unsupervised pipeline that takes high-dimensional customer transaction data and discovers distinct customer archetypes — without ever being told how many segments exist or what they look like.

## What This Project Does

- Generates a synthetic transaction dataset: 2,000 customers × 20 spending categories (groceries, travel, jewelry, electronics, etc.) — a high-dimensional dataset
- Applies **Principal Component Analysis (PCA)** to compress the data while retaining **95% of the variance**
- Projects the reduced data into a **2D space using UMAP**, preserving global structure for visualization
- Runs **HDBSCAN**, a density-based clustering algorithm, to automatically discover the number of clusters (no need to specify it in advance) and isolate outliers/noise
- Interprets the resulting clusters by their dominant spending categories and validates them against known ground-truth customer archetypes
- Includes a custom function to segment any new customer based on their spending profile

## Why PCA *then* UMAP (not just one)?

PCA is fast and good at capturing global linear variance, but with 20 dimensions it's still hard to visualize meaningfully. Running UMAP on the PCA-reduced data (rather than the raw 20 dimensions) is both faster and more stable, while UMAP itself captures non-linear relationships PCA would miss when compressing to just 2 dimensions.

## Why HDBSCAN Instead of K-Means?

K-Means requires specifying the number of clusters in advance and assumes roughly spherical, evenly-sized clusters. HDBSCAN discovers the number of clusters automatically based on data density, and naturally identifies outliers that don't belong to any clear group — a more realistic assumption for real customer behavior data.

## Results

| Metric | Value |
|---|---|
| Original dimensions | 20 spending categories |
| Dimensions after PCA (95% variance) | 14 |
| Dimensions after UMAP | 2 |
| Clusters discovered by HDBSCAN | 5 |
| Match with true customer archetypes | 100% purity across all 5 clusters |

Discovered archetypes: Luxury Spender, Young Professional, Retiree/Health Focused, Frequent Traveler, Budget Conscious Family.

## Tech Stack

- Python
- Scikit-Learn (StandardScaler, PCA)
- UMAP-learn
- HDBSCAN
- Matplotlib (visualization)

## Setup

```bash
pip install numpy pandas matplotlib scikit-learn umap-learn hdbscan
python day4_consumer_segmentation.py
```

## Output

Running the script prints the full pipeline breakdown (PCA variance analysis, component loadings, UMAP dimension interpretation, discovered cluster profiles) to the console, and saves a side-by-side visualization (`consumer_segments.png`) comparing the discovered clusters against the ground-truth archetypes.

---

*Part of a self-driven 60-day AI/ML Engineering learning journey, focused on understanding the high-dimensional vector space geometry that also underlies modern retrieval systems (e.g., RAG, vector databases).*

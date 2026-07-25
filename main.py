"""
DAY 4 PROJECT — Automated Consumer Segmentation Pipeline
Goal: High-dimensional transaction data lo -> PCA se 95% variance
      capture karo -> UMAP se low-dimensional space mein project
      karo -> HDBSCAN se density-based clustering kar ke unique
      customer archetypes isolate karo.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
import hdbscan

np.random.seed(42)

# ============================================================
# STEP 1: High-Dimensional Transaction Dataset banate hain
# ============================================================
# Har customer ki 20 categories mein spending hai (bohat sari
# "dimensions" -- isi liye "high-dimensional" kehlata hai).
# Hum 5 CHUPE HUE (hidden) customer archetypes bana rahe hain,
# taake baad mein dekh sakein ke HDBSCAN unhein khud dhoond pata
# hai ya nahi.

categories = [
    'groceries', 'electronics', 'dining_out', 'travel', 'entertainment',
    'apparel', 'health_wellness', 'utilities', 'home_goods', 'fuel',
    'subscriptions', 'education', 'insurance', 'jewelry', 'furniture',
    'books', 'sports_fitness', 'beauty', 'pets', 'charity'
]

n_features = len(categories)
n_per_archetype = 400

# 5 hidden archetypes -- har ek ka apna spending "signature" hai
archetype_profiles = {
    'Budget Conscious Family':   np.array([700, 100, 80, 50, 60, 120, 90, 300, 200, 250, 40, 150, 180, 10, 90, 30, 50, 40, 60, 20]),
    'Luxury Spender':            np.array([300, 800, 600, 1500, 400, 900, 300, 250, 700, 150, 200, 50, 400, 900, 800, 60, 200, 500, 100, 150]),
    'Young Professional':        np.array([250, 400, 500, 300, 450, 350, 150, 180, 150, 200, 350, 100, 120, 50, 100, 80, 300, 250, 50, 30]),
    'Frequent Traveler':         np.array([200, 250, 350, 2000, 300, 200, 100, 150, 80, 400, 150, 30, 300, 100, 60, 40, 150, 150, 20, 40]),
    'Retiree / Health Focused':  np.array([400, 100, 150, 200, 100, 150, 600, 350, 250, 150, 60, 20, 500, 60, 150, 100, 200, 150, 150, 100]),
}

rows = []
true_labels = []
for name, profile in archetype_profiles.items():
    # Har archetype ke around random noise ke sath customers generate karo
    noise = np.random.normal(0, profile * 0.25 + 20, size=(n_per_archetype, n_features))
    cluster_data = profile + noise
    cluster_data = np.clip(cluster_data, 0, None)  # negative spending nahi ho sakti
    rows.append(cluster_data)
    true_labels.extend([name] * n_per_archetype)

X_raw = np.vstack(rows)
df = pd.DataFrame(X_raw, columns=categories)
df['true_archetype'] = true_labels  # yeh sirf baad mein verify karne ke liye rakha hai

print("===== TRANSACTION DATASET (pehle 5 rows) =====")
print(df.head())
print(f"\nDataset shape: {df.shape[0]} customers, {n_features} spending categories (dimensions)")


# ============================================================
# STEP 2: Feature Scaling (Standardization)
# ============================================================
# PCA aur distance-based algorithms scale-sensitive hote hain --
# agar 'travel' mein log 2000 spend karte hain aur 'books' mein
# sirf 30, to bina scaling ke 'travel' hi hawi ho jayega.

feature_data = df[categories].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(feature_data)

print(f"\nScaled data mean (approx 0): {X_scaled.mean():.4f}")
print(f"Scaled data std (approx 1): {X_scaled.std():.4f}")


# ============================================================
# STEP 3: PCA -- 95% variance capture karo
# ============================================================
# Pehle sab components rakh kar dekhte hain ke kitne components
# se 95% variance cover ho jati hai.

pca_full = PCA()
pca_full.fit(X_scaled)
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
print(f"\n===== PCA: 95% Variance Analysis =====")
print(f"Total original dimensions: {n_features}")
print(f"Components needed for 95% variance: {n_components_95}")
print(f"Variance captured by first {n_components_95} components: {cumulative_variance[n_components_95-1]*100:.2f}%")

# Ab sirf utne components rakho jitne 95% variance ke liye chahiye
pca = PCA(n_components=n_components_95)
X_pca = pca.fit_transform(X_scaled)
print(f"Data compressed: {n_features} dimensions -> {n_components_95} dimensions")

# ============================================================
# STEP 3B: PCA COMPONENTS SAMJHEIN -- kaunse original features
# ============================================================
# ZAROORI BAAT: PCA "14 features ko select" nahi karta -- har
# component 20 original features ka MIX/COMBINATION hota hai.
# Yahan hum dikha rahe hain ke har naye component mein kaunse
# original features ka sabse zyada "weight/contribution" (loading) hai.

print("\n===== PCA COMPONENTS: har component mein top contributing features =====")
loadings = pd.DataFrame(
    pca.components_.T,          # shape: (20 original features, 14 components)
    index=categories,
    columns=[f'PC{i+1}' for i in range(n_components_95)]
)

for i in range(n_components_95):
    pc_name = f'PC{i+1}'
    top_features = loadings[pc_name].abs().sort_values(ascending=False).head(3)
    variance_pct = pca.explained_variance_ratio_[i] * 100
    feature_desc = ', '.join([f"{feat} ({loadings[pc_name][feat]:+.2f})" for feat in top_features.index])
    print(f"{pc_name} ({variance_pct:.1f}% variance): {feature_desc}")


# ============================================================
# STEP 4: UMAP -- Low-dimensional space mein project karo (2D)
# ============================================================
# UMAP PCA-reduced data leta hai aur usay 2D mein le aata hai,
# taake hum visualize kar sakein -- aur global structure
# (clusters ka overall shape) bhi maintain rehta hai.

print("\n===== UMAP: 2D projection ban raha hai... =====")
umap_reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
X_umap = umap_reducer.fit_transform(X_pca)
print(f"UMAP projection complete: {X_pca.shape[1]} dimensions -> 2 dimensions")

# ============================================================
# STEP 4B: UMAP DIMENSIONS SAMJHEIN -- kaunse features se correlated hain
# ============================================================
# ZAROORI BAAT: UMAP dimensions ka bhi koi "fix naam" nahi hota
# (jaise PCA), ye bhi abstract coordinates hain. Yahan hum
# CORRELATION nikaal rahe hain -- taake pata chale UMAP ke har
# dimension mein kaunse ORIGINAL features (najdeeki) zyada
# influence rakhte hain.

print("\n===== UMAP DIMENSIONS: original features se correlation =====")
umap_df = pd.DataFrame(X_umap, columns=['UMAP_Dim1', 'UMAP_Dim2'])
original_df = pd.DataFrame(X_scaled, columns=categories)

for dim in ['UMAP_Dim1', 'UMAP_Dim2']:
    correlations = original_df.corrwith(umap_df[dim]).abs().sort_values(ascending=False).head(4)
    corr_desc = ', '.join([f"{feat} (corr={original_df[feat].corr(umap_df[dim]):+.2f})" for feat in correlations.index])
    print(f"{dim}: sabse zyada correlated features -> {corr_desc}")


# ============================================================
# STEP 5: HDBSCAN -- Density-based clustering
# ============================================================
# HDBSCAN khud decide karta hai kitne clusters hain -- humein
# pehle se batana nahi parta (K-Means ke ulat).

print("\n===== HDBSCAN: Clustering shuru ho raha hai... =====")
clusterer = hdbscan.HDBSCAN(min_cluster_size=50, min_samples=10, prediction_data=True)
cluster_labels = clusterer.fit_predict(X_umap)

df['cluster'] = cluster_labels
n_clusters_found = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
n_noise = (cluster_labels == -1).sum()

print(f"Clusters found: {n_clusters_found}")
print(f"Noise points (outliers, koi cluster mein fit nahi hue): {n_noise} ({n_noise/len(df)*100:.1f}%)")


# ============================================================
# STEP 6: Har cluster ka "archetype signature" nikalo
# ============================================================
print("\n===== CLUSTER PROFILES (customer archetypes) =====")
for cluster_id in sorted(df['cluster'].unique()):
    if cluster_id == -1:
        label = "NOISE/Outliers"
    else:
        label = f"Cluster {cluster_id}"

    cluster_df = df[df['cluster'] == cluster_id]
    top_categories = cluster_df[categories].mean().sort_values(ascending=False).head(3)

    print(f"\n{label} ({len(cluster_df)} customers):")
    print(f"  Sabse zyada spending: {', '.join([f'{cat} (PKR {val:.0f})' for cat, val in top_categories.items()])}")

    # Verify karo ke ye kis "asal" archetype se match karta hai
    if cluster_id != -1:
        most_common_true = cluster_df['true_archetype'].mode()[0]
        match_pct = (cluster_df['true_archetype'] == most_common_true).mean() * 100
        print(f"  Asal archetype match: '{most_common_true}' ({match_pct:.1f}% purity)")


# ============================================================
# STEP 7: Visualization -- UMAP 2D space mein clusters dikhao
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left plot: HDBSCAN ne jo clusters dhoonde
scatter1 = axes[0].scatter(X_umap[:, 0], X_umap[:, 1], c=cluster_labels, cmap='tab10', s=8, alpha=0.6)
axes[0].set_title('HDBSCAN Discovered Clusters (UMAP space)')
axes[0].set_xlabel('UMAP Dimension 1')
axes[0].set_ylabel('UMAP Dimension 2')
plt.colorbar(scatter1, ax=axes[0], label='Cluster ID')

# Right plot: Asal (ground truth) archetypes -- comparison ke liye
true_label_codes = pd.Categorical(df['true_archetype']).codes
scatter2 = axes[1].scatter(X_umap[:, 0], X_umap[:, 1], c=true_label_codes, cmap='tab10', s=8, alpha=0.6)
axes[1].set_title('TRUE Archetypes (ground truth, comparison ke liye)')
axes[1].set_xlabel('UMAP Dimension 1')
axes[1].set_ylabel('UMAP Dimension 2')

plt.tight_layout()
plt.savefig('consumer_segments.png', dpi=150)
print("\nPlot saved: consumer_segments.png")


# ============================================================
# STEP 8: Naye customer ko predict karne ka function
# ============================================================
def segment_new_customer(spending_dict, confidence_threshold=0.5):
    """
    spending_dict -> {'groceries': 500, 'electronics': 300, ...}
    (sab 20 categories deni zaroori hain)

    Ye function explicitly NOISE / LOW-CONFIDENCE cases ko handle
    karta hai -- agar naya customer kisi cluster ke qareeb nahi hai,
    to ise blindly "nearest cluster" mein force-assign nahi karta.
    """
    input_vector = np.array([[spending_dict.get(cat, 0) for cat in categories]])
    input_scaled = scaler.transform(input_vector)
    input_pca = pca.transform(input_scaled)
    input_umap = umap_reducer.transform(input_pca)

    # HDBSCAN naye point ka cluster approximate karta hai. Ye -1
    # (noise) bhi return kar sakta hai agar point kisi bhi dense
    # region ke qareeb na ho.
    predicted_cluster, strength = hdbscan.approximate_predict(clusterer, input_umap)
    cluster_id = predicted_cluster[0]
    confidence = strength[0]

    if cluster_id == -1 or confidence < confidence_threshold:
        status = "UNCATEGORIZED -- Manual review chahiye (koi cluster ke qareeb nahi hai)"
    else:
        status = f"Assigned to Cluster {cluster_id}"

    return cluster_id, confidence, status


print("\n===== CUSTOM CUSTOMER SEGMENTATION TEST =====")

# Test 1: Normal customer -- clearly matches an existing archetype
test_customer = {cat: 0 for cat in categories}
test_customer.update({'travel': 1800, 'jewelry': 850, 'dining_out': 550, 'electronics': 700})
cluster_id, confidence, status = segment_new_customer(test_customer)
print(f"Test 1 (heavy travel/luxury spending): {status} (confidence: {confidence:.2f})")

# Test 2: EDGE CASE -- weird/mixed spending pattern that doesn't match
# any of the 5 known archetypes -- taake dikha sakein noise handling
# kaam kar raha hai ya nahi
weird_customer = {cat: 50 for cat in categories}  # sab categories mein thoda-thoda, koi clear pattern nahi
weird_customer.update({'charity': 900, 'insurance': 5, 'groceries': 5})
cluster_id2, confidence2, status2 = segment_new_customer(weird_customer)
print(f"Test 2 (unusual/mixed spending pattern): {status2} (confidence: {confidence2:.2f})")

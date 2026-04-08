import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib


df = pd.read_csv('Cleaned-Data.csv')
print(f"Dataset: {df.shape}")

# Use only symptom columns
symptom_cols = ['Fever','Tiredness','Dry-Cough','Difficulty-in-Breathing',
                'Sore-Throat','Pains','Nasal-Congestion','Runny-Nose','Diarrhea']

X = df[symptom_cols].values

# Elbow
inertias = []
K_range = range(2, 8)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)

# K=3
K = 3
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
kmeans.fit(X)
labels = kmeans.labels_
df['Cluster'] = labels

joblib.dump(kmeans, 'kmeans_model.pkl')
joblib.dump(symptom_cols, 'features.pkl')

# Name clusters by symptom burden
centroids = kmeans.cluster_centers_
burden = centroids.sum(axis=1)
order = np.argsort(burden)

cluster_names = {}
cluster_colors = {}
name_map = ['Mild / Asymptomatic', 'Moderate Symptoms', 'Severe Symptoms']
color_map = ['#2ecc71', '#f39c12', '#e74c3c']
for rank, orig in enumerate(order):
    cluster_names[orig] = name_map[rank]
    cluster_colors[orig] = color_map[rank]

joblib.dump(cluster_names, 'cluster_names.pkl')
joblib.dump(cluster_colors, 'cluster_colors.pkl')
print("Model and metadata saved!")

# ---- Elbow Plot ----
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(K_range), inertias, 'o-', color='#e74c3c', linewidth=2, markersize=8)
ax.axvline(x=3, color='#3498db', linestyle='--', linewidth=2, label='Optimal K=3')
ax.set_xlabel('Number of Clusters (K)', fontsize=13)
ax.set_ylabel('Inertia', fontsize=13)
ax.set_title('Elbow Method — Optimal K', fontsize=14, fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('static/elbow.png', dpi=150)
plt.close()

# ---- Centroid Heatmap ----
centroid_df = pd.DataFrame(centroids, columns=symptom_cols)
centroid_df.index = [cluster_names[i] for i in range(K)]

fig, ax = plt.subplots(figsize=(11, 4))
im = ax.imshow(centroid_df.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(len(symptom_cols)))
ax.set_xticklabels(symptom_cols, rotation=30, ha='right', fontsize=11)
ax.set_yticks(range(K))
ax.set_yticklabels(centroid_df.index, fontsize=12)
ax.set_title('Cluster Centroids — Average Symptom Presence', fontsize=13, fontweight='bold')
plt.colorbar(im, ax=ax, shrink=0.8)
for i in range(K):
    for j in range(len(symptom_cols)):
        val = centroid_df.values[i, j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                fontsize=9, color='white' if val > 0.6 else 'black')
plt.tight_layout()
plt.savefig('static/clusters.png', dpi=150)
plt.close()

# ---- PCA Scatter ----
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
joblib.dump(pca, 'pca.pkl')

fig, ax = plt.subplots(figsize=(9, 6))
idx = np.random.choice(len(X_pca), 4000, replace=False)
for i in range(K):
    mask = labels[idx] == i
    ax.scatter(X_pca[idx][mask, 0], X_pca[idx][mask, 1],
               c=cluster_colors[i], label=cluster_names[i], alpha=0.5, s=18, edgecolors='none')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
ax.set_title('K-Means Clusters (PCA 2D)\nCOVID-19 Symptom Dataset', fontsize=13, fontweight='bold')
ax.legend(fontsize=11); ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig('static/pca.png', dpi=150)
plt.close()

print("\n=== Cluster Summary ===")
for i in range(K):
    print(f"Cluster {i} — {cluster_names[i]}: {(labels==i).sum()} patients")

print("\nTraining complete!")

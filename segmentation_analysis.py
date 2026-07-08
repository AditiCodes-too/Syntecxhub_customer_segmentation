import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

plt.rcParams['figure.dpi'] = 120

# ---------------------------------------------------------
# 1. LOAD & CLEAN DATA
# ---------------------------------------------------------
df = pd.read_csv('mall_customers.csv')
print("Initial shape:", df.shape)
print("Missing values before cleaning:\n", df.isna().sum())

# Fill missing numeric values with column median (robust to outliers)
for col in ['Age', 'Annual Income (k$)']:
    df[col] = df[col].fillna(df[col].median())

# Drop exact duplicate rows if any
df = df.drop_duplicates()

print("\nMissing values after cleaning:\n", df.isna().sum())
print("Shape after cleaning:", df.shape)

# ---------------------------------------------------------
# 2. FEATURE SELECTION & SCALING
# ---------------------------------------------------------
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------
# 3. ELBOW METHOD TO CHOOSE K
# ---------------------------------------------------------
inertias = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(list(K_range), inertias, marker='o', linewidth=2)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.title('Elbow Method for Optimal k')
plt.xticks(list(K_range))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('elbow_plot.png')
plt.close()

# Based on the elbow curve, k=5 is the standard choice for this kind of data
# (income/spending-score elbow flattens noticeably after 5 clusters).
optimal_k = 5

# ---------------------------------------------------------
# 4. APPLY K-MEANS
# ---------------------------------------------------------
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# ---------------------------------------------------------
# 5. VISUALIZE CLUSTERS
# ---------------------------------------------------------
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']

# (a) Income vs Spending Score -- the classic view
plt.figure(figsize=(8, 6))
for c in sorted(df['Cluster'].unique()):
    sub = df[df['Cluster'] == c]
    plt.scatter(sub['Annual Income (k$)'], sub['Spending Score (1-100)'],
                s=60, c=colors[c % len(colors)], label=f'Cluster {c}', alpha=0.8)

centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers_original[:, 1], centers_original[:, 2],
            s=250, c='black', marker='X', label='Centroids')

plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments: Income vs Spending Score')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('cluster_plot_income_spending.png')
plt.close()

# (b) Age vs Spending Score -- secondary view
plt.figure(figsize=(8, 6))
for c in sorted(df['Cluster'].unique()):
    sub = df[df['Cluster'] == c]
    plt.scatter(sub['Age'], sub['Spending Score (1-100)'],
                s=60, c=colors[c % len(colors)], label=f'Cluster {c}', alpha=0.8)
plt.xlabel('Age')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments: Age vs Spending Score')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('cluster_plot_age_spending.png')
plt.close()

# ---------------------------------------------------------
# 6. PROFILE CLUSTERS
# ---------------------------------------------------------
profile = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean().round(1)
profile['Count'] = df.groupby('Cluster').size()
profile = profile.sort_index()
print("\nCluster Profiles:\n", profile)

# ---------------------------------------------------------
# 7. SAVE LABELED DATA
# ---------------------------------------------------------
df.to_csv('clustered_customers.csv', index=False)
profile.to_csv('cluster_profile_summary.csv')

print("\nDone. Files written: clustered_customers.csv, cluster_profile_summary.csv, elbow_plot.png, cluster_plot_income_spending.png, cluster_plot_age_spending.png")

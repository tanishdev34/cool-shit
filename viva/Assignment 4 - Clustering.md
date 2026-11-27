---
tags: [ml, viva, assignment-4]
---
# Assignment 4 — Clustering

[[Assignment 3 - HMM CNN RNN|← Assignment 3]] · [[Assignment 1 - Naive Bayes and Decision Trees|Back to Assignment 1]]

> [!important] Clustering has no class labels during training
> Cluster IDs are arbitrary: cluster 0 is not necessarily class 0. Do not compare them directly with `accuracy_score`. Use label-invariant scores such as ARI; mapped accuracy requires a separate matching step.

## 1. Complete K-means program

```python
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

data = load_wine()                         # Load data with known labels for evaluation.
X = data.data                              # Features used to build clusters.
y = data.target                            # Labels used only for evaluation.

scaler = StandardScaler()                  # Distance-based clustering needs comparable scales.
X_scaled = scaler.fit_transform(X)         # Scale the features.

model = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
labels = model.fit_predict(X_scaled)        # Fit clusters and return each cluster ID.

print("Cluster labels:", labels)
print("SSE:", model.inertia_)              # Sum of squared distances to assigned centroids.
print("Adjusted Rand index:", adjusted_rand_score(y, labels))
print("Silhouette:", silhouette_score(X_scaled, labels))
```

`n_clusters=3` reflects three known wine classes for this exercise. `k-means++` picks spread-out initial centers; `n_init=10` tries ten initializations and retains the best SSE. `random_state=42` makes initialization repeatable. For Iris, change the import to `load_iris` and `data = load_iris()`; it also has three classes.

This clustering uses the entire dataset, with no supervised train/test accuracy claim. Your existing assignment reports **96.63% mapped accuracy** and **0.8975 ARI** for scaled wine K-means on its own setup; its Iris result is 83.33% mapped accuracy. These are not universal guarantees, and mapping clusters using all true labels is an external evaluation, not held-out predictive accuracy.

## 2. Switch algorithms

In the program above, replace the `KMeans` import and model line, then retain `labels = model.fit_predict(X_scaled)`. Remove the `model.inertia_` line for methods without that attribute.

### Hierarchical: agglomerative clustering

```python
from sklearn.cluster import AgglomerativeClustering
model = AgglomerativeClustering(n_clusters=3, linkage="ward")
```

Starts with individual points and repeatedly merges groups. Ward merges groups to minimize the increase in within-cluster squared error.

### Density-based: DBSCAN

```python
from sklearn.cluster import DBSCAN
model = DBSCAN(eps=0.8, min_samples=5)
```

`eps` is the neighborhood radius and `min_samples` is the minimum number of points, including the point itself, for a core point. Label `-1` means noise. The settings are **starting points**, not guaranteed to produce three groups or high accuracy; scale and dataset matter.

### Density-based: OPTICS

```python
from sklearn.cluster import OPTICS
model = OPTICS(min_samples=5, xi=0.05, min_cluster_size=0.05)
```

OPTICS orders points by density reachability and can extract clusters at varying density. It can also label noise as `-1`.

### Bisecting K-means

```python
from sklearn.cluster import BisectingKMeans
model = BisectingKMeans(n_clusters=3, n_init=10, random_state=42)
```

Begins with one cluster and repeatedly splits a cluster in two. `KMeans(init="k-means++")` in the complete example is already K-means with K-means++ initialization, not a separate clustering algorithm.

### K-medoids / PAM

A **medoid** is an actual example chosen to represent its group. For the points `1, 3, 9`, the medoid is `3` because it has the smallest total distance to the others. The centroid is their average, about `4.33`.

K-medoids assigns each point to its closest medoid. The function in section 6 updates each group's representative using candidates from that group. In classical **PAM** (Partitioning Around Medoids), a swap can replace a center with any point that is currently unselected. PAM reassigns all points for the trial and keeps a swap if it lowers the total distance. See the worked example in [[ML Viva Questions#Assignment 4 — Clustering|Clustering viva Q9]]. [PAM reference](https://stat.ethz.ch/R-manual/R-devel/library/cluster/html/pam.html)

To use your submitted function, run its definition in section 6, then replace `model.fit_predict(...)` with `labels = pam(X_scaled, 3)`.

## 3. Dendrogram

Run after creating `X_scaled`. A dendrogram shows the order and distances at which groups merge; cutting it at a height gives clusters.

```python
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

Z = linkage(X_scaled, method="ward")      # Calculate the hierarchy.
dendrogram(Z)                              # Draw the merge tree.
plt.xlabel("Samples")
plt.ylabel("Merge distance")
plt.show()
```

## 4. Evaluation: know what each score means

```python
from sklearn.metrics import rand_score, adjusted_rand_score
from sklearn.metrics import mutual_info_score, adjusted_mutual_info_score, normalized_mutual_info_score
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

print("Rand:", rand_score(y, labels))
print("Adjusted Rand:", adjusted_rand_score(y, labels))
print("Mutual information:", mutual_info_score(y, labels))
print("Adjusted MI:", adjusted_mutual_info_score(y, labels))
print("Normalized MI:", normalized_mutual_info_score(y, labels))
print("Silhouette:", silhouette_score(X_scaled, labels))
print("Calinski-Harabasz:", calinski_harabasz_score(X_scaled, labels))
print("Davies-Bouldin:", davies_bouldin_score(X_scaled, labels))
```

- Rand and MI variants compare against known class labels without requiring cluster IDs to match class IDs; adjusted scores correct for chance.
- Silhouette, Calinski-Harabasz and Davies-Bouldin need only features and cluster labels. Higher silhouette and Calinski-Harabasz are generally better; lower Davies-Bouldin is better.
- The three internal scores require at least two clusters and fewer clusters than samples. For DBSCAN/OPTICS, decide and report how noise is handled; these functions otherwise treat `-1` as another label. Scores are not meaningful if there are too few non-noise clusters.
- SSE measures within-cluster spread; SSB measures separation of cluster means from the overall mean. For the same data and labels, total sum of squares = SSE + SSB. Both depend on scaling and cluster count.

### SSE and SSB for any non-noise clustering

Use this after fitting; it uses means even if the method uses medoids. Exclude noise explicitly before calling it, and report that exclusion.

```python
import numpy as np

center = X_scaled.mean(axis=0)             # Mean of all points.
sse = 0.0
ssb = 0.0
for group in np.unique(labels):
    points = X_scaled[labels == group]     # Select points in this cluster.
    mean = points.mean(axis=0)             # Cluster mean.
    sse = sse + np.sum((points - mean) ** 2)
    ssb = ssb + len(points) * np.sum((mean - center) ** 2)
print("SSE:", sse)
print("SSB:", ssb)
```

## 5. Viva quick answers

- **Classification vs clustering?** Classification learns from labeled examples; clustering groups samples without class labels.
- **K-means steps?** Initialize centers, assign each point to its closest center, recompute means, repeat until convergence.
- **K-means vs DBSCAN?** K-means needs k and favors compact clusters; DBSCAN uses density and can mark noise.
- **What does `-1` mean?** Noise in DBSCAN and OPTICS, not an ordinary named class.
- **Do we need labels?** Not to fit clustering; known labels can be used afterward for external evaluation.
- **Why not demand 90%?** Clusters may not correspond to classes, and IDs can be permuted. Report the metric and method, not a raw label comparison.

## 6. Reproduce your full clustering comparison

Run the three blocks in this section in order. They reproduce the assignment's two-dataset comparison, including plain K-means initialized randomly, K-means++ initialization, the submitted K-medoids update, and silhouette-based choice of density settings. Set `seed=77` as in the submission.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, BisectingKMeans, DBSCAN, KMeans, OPTICS
from sklearn.datasets import load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score, adjusted_rand_score, calinski_harabasz_score,
    cluster as cluster_metrics, davies_bouldin_score, mutual_info_score,
    normalized_mutual_info_score, rand_score, silhouette_score
)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

def pam(X, k):
    distances = euclidean_distances(X)
    medoids = np.linspace(0, len(X) - 1, k, dtype=int)
    for _ in range(100):
        labels = distances[:, medoids].argmin(axis=1)
        updated = medoids.copy()
        for group in range(k):
            members = np.flatnonzero(labels == group)
            if len(members) > 0:
                within = distances[np.ix_(members, members)]
                updated[group] = members[within.sum(axis=1).argmin()]
        if np.array_equal(medoids, updated):
            break
        medoids = updated
    return distances[:, medoids].argmin(axis=1)

def mapped_accuracy(y, labels):
    counts = cluster_metrics.contingency_matrix(y, labels)  # Class × cluster counts.
    rows, cols = linear_sum_assignment(-counts)             # Maximize matched counts.
    return counts[rows, cols].sum() / len(y)

def density_labels(X, name):
    best_score = -np.inf
    best_labels = np.full(len(X), -1)
    for eps in [0.35, 0.5, 0.7, 0.9, 1.1, 1.4, 1.8, 2.2, 2.6, 3.0]:
        if name == "DBSCAN":
            model = DBSCAN(eps=eps, min_samples=5)
        else:
            model = OPTICS(max_eps=eps, min_samples=5, cluster_method="dbscan")
        labels = model.fit_predict(X)
        if 1 < len(np.unique(labels)) < len(X):
            score = silhouette_score(X, labels)
            if score > best_score:
                best_score = score
                best_labels = labels
    return best_labels
```

`distances[:, medoids]` gives the distances to the current centers. For each cluster, the chosen medoid has the smallest sum of distances to its members. Matching maximizes the total number of correct pairings. Unmatched points still count in the denominator. This reproduces the report's convention of including `-1` as a label in scoring and matching. Report the convention if you apply it.

```python
def measure(X, y, labels):
    groups = np.unique(labels)
    silhouette, ch, db = np.nan, np.nan, np.nan
    if 1 < len(groups) < len(X):
        silhouette = silhouette_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
        db = davies_bouldin_score(X, labels)
    center = X.mean(axis=0)
    sse, ssb = 0.0, 0.0
    for group in groups:
        points = X[labels == group]
        mean = points.mean(axis=0)
        sse += ((points - mean) ** 2).sum()
        ssb += len(points) * ((mean - center) ** 2).sum()
    return {
        "Clusters": len(groups), "Mapped accuracy": mapped_accuracy(y, labels),
        "Rand": rand_score(y, labels), "ARI": adjusted_rand_score(y, labels),
        "MI": mutual_info_score(y, labels), "AMI": adjusted_mutual_info_score(y, labels),
        "NMI": normalized_mutual_info_score(y, labels), "Silhouette": silhouette,
        "Calinski-Harabasz": ch, "Davies-Bouldin": db, "SSE": sse, "SSB": ssb,
    }
```

`np.nan` means the internal index is undefined for that grouping. `SSE` uses deviations from each group's mean and `SSB` uses the group size times its squared distance from the grand mean.

```python
seed = 77
category = {
    "K-means": "Partition", "K-means++": "Partition",
    "K-medoids": "Partition", "Bisecting": "Partition",
    "Ward": "Hierarchical", "DBSCAN": "Density", "OPTICS": "Density",
}
rows = []
for name, data in [("Iris", load_iris()), ("Wine", load_wine())]:
    X = StandardScaler().fit_transform(data.data)
    y = data.target
    k = len(np.unique(y))                       # Known class count for this assignment.
    algorithms = {
        "K-means": KMeans(k, init="random", n_init=20, random_state=seed).fit_predict(X),
        "K-means++": KMeans(k, init="k-means++", n_init=20, random_state=seed).fit_predict(X),
        "K-medoids": pam(X, k),
        "Bisecting": BisectingKMeans(k, random_state=seed).fit_predict(X),
        "Ward": AgglomerativeClustering(k, linkage="ward").fit_predict(X),
        "DBSCAN": density_labels(X, "DBSCAN"),
        "OPTICS": density_labels(X, "OPTICS"),
    }
    projection = PCA(n_components=2).fit_transform(X)  # For plotting the fitted labels.
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for axis, (algorithm, labels) in zip(axes.flat, algorithms.items()):
        result = measure(X, y, labels)
        rows.append({"Dataset": name, "Category": category[algorithm],
                     "Algorithm": algorithm, **result})
        axis.scatter(projection[:, 0], projection[:, 1], c=labels, cmap="tab10", s=15)
        axis.set_title(algorithm)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(f"clusters_{name}.png")
    plt.close(fig)

    plt.figure()
    dendrogram(linkage(X, method="ward"), no_labels=True)
    plt.ylabel("Ward distance")
    plt.savefig(f"dendrogram_{name}.png")
    plt.close()

table = pd.DataFrame(rows)
for (dataset, group), results in table.groupby(["Dataset", "Category"], sort=False):
    print(dataset, group)
    print(results.round(4).to_string(index=False))
table.to_csv("clustering_results.csv", index=False)
```

For CSV input with string labels, `y, names = pd.factorize(df["target"], sort=True)` gives integer IDs starting from zero. Keep the target out of `X`. Iris and Wine already supply integer IDs. Your question sheet targets **80% mapped accuracy**. The submitted Wine K-means and Ward runs reached 96.63% and 92.70%. Iris K-medoids reached 86.67%. The matched labels describe agreement with the provided classes on the data clustered.

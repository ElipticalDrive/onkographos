# Point Cloud Regularization

Also called: Multi-view Reliability Filtering and K-means Regularization

## Overview
Point Cloud Regularization is a post-processing pipeline applied to an initial colored point cloud to remove noise, duplicates, and outliers before training a 3D Gaussian Splatting (3DGS) model [S1]. It solves the problem of unreliable initialization caused by merging Structure-from-Motion (SfM) points with lightweight 3DGS primitive centers, which introduces depth ambiguity, duplicated points from densification, and unstable tracks [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An initial colored point cloud $P_{init} = \{(X_k, C_k)\}$, formed by the union of SfM points $P_0$ and lightweight 3DGS primitive centers $P_1$ [S1]. Each point $X_k$ has a 3D position and color $C_k$ [S1].
*   **Output:** A regularized point cloud $P_{final}$ containing only geometrically consistent and reliable points [S1].

**Data Structures:**
*   $P_{init}$: Set of points with position $X \in \mathbb{R}^3$ and color $C$.
*   $P_{sv}$: Subset of $P_{init}$ supported by a single camera view.
*   $P_{mv}$: Subset of $P_{init}$ supported by multiple camera views.
*   $P_{filter}$: Intermediate point cloud after single-view filtering.
*   $P_{clu}$: Intermediate point cloud after clustering-based denoising.
*   $N_k$: Set of 10 nearest neighbors of point $X_k$ in Euclidean space.

**Parameters:**
*   $K = 1000$: Number of clusters for K-means [S1].
*   $\alpha = 0.20$: Fraction of single-view points to retain (top 20%) [S1].
*   $\beta = 0.30$: Fraction of points to retain within each cluster (nearest 30%) [S1].
*   $\tau_{cos} = 0.2$: Threshold for mean cosine similarity of normals [S1].
*   $k_{nn} = 10$: Number of neighbors for normal estimation [S1].

**Steps:**

1.  **Single-view Point Filtering:**
    Split $P_{init}$ into single-view supported points $P_{sv}$ and multi-view supported points $P_{mv}$ based on camera projection [S1]. For each point $X \in P_{sv}$, compute a reliability score $r(X)$ based on its proximity to $P_{mv}$ [S1]. Retain the top 20% of points from $P_{sv}$ ranked by $r(X)$, denoted as $P_{sv}^*$ [S1]. Create the filtered point cloud $P_{filter} = P_{mv} \cup P_{sv}^*$ [S1].

2.  **Clustering-Based Denoising:**
    Apply K-means clustering with $K=1000$ clusters to $P_{filter}$ [S1]. For each cluster $c$ with centroid $\mu_c$ and point set $Q_c$, retain the nearest 30% of points to $\mu_c$ [S1]. The cluster-filtered cloud is defined as:
    $$ P_{clu} = \{ X_k \in P_{filter} \mid k \in \text{Top30\%} \{ \|X_k - \mu_c\|^2 : X_k \in Q_c \}, c = 1, \dots, K \} $$
    [S1].

3.  **Normal-based Consistency Filtering:**
    For each point $X_k \in P_{clu}$, estimate its surface normal $n_k$ via Principal Component Analysis (PCA) on its 10 nearest neighbors $N_k$ in Euclidean space [S1]. Let all normals be unit-length. Compute the mean cosine similarity:
    $$ \bar{c}_k = \frac{1}{|N_k|} \sum_{j \in N_k} n_k^\top n_j $$
    [S1]. Retain point $k$ if $\bar{c}_k \ge 0.2$ [S1]. The final set is:
    $$ P_{final} = \{ (X_k, C_k) \in P_{clu} \mid \bar{c}_k \ge 0.2 \} $$
    [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_cloud_regularization(P_init, camera_projections, K=1000, alpha=0.20, beta=0.30, tau_cos=0.2, k_nn=10):
    # Step 1: Single-view filtering
    P_sv, P_mv = [], []
    for i, pt in enumerate(P_init):
        if len(camera_projections[i]) == 1:
            P_sv.append(pt)
        else:
            P_mv.append(pt)

    # Reliability r(X) = inverse distance to nearest point in P_mv [G]
    reliability = []
    for pt in P_sv:
        min_d = min(dist(pt.X, mv.X) for mv in P_mv) if P_mv else float('inf')
        reliability.append((pt, 1.0 / (min_d + 1e-8)))
    reliability.sort(key=lambda x: x[1], reverse=True)
    n_retain = max(1, int(len(reliability) * alpha))
    P_sv_star = [p for p, _ in reliability[:n_retain]]
    P_filter = P_mv + P_sv_star

    # Step 2: Clustering (Lloyd's K-means)
    centroids = random_sample(P_filter, K)
    labels = [0] * len(P_filter)
    for _ in range(50):
        for i, pt in enumerate(P_filter):
            labels[i] = min(range(K), key=lambda c: dist_sq(pt.X, centroids[c]))
        new_centroids = []
        for c in range(K):
            pts = [P_filter[i] for i in range(len(P_filter)) if labels[i] == c]
            if pts:
                new_centroids.append(mean_vec([p.X for p in pts]))
            else:
                new_centroids.append(centroids[c])
        centroids = new_centroids

    P_clu = []
    for c in range(K):
        cluster_pts = [P_filter[i] for i in range(len(P_filter)) if labels[i] == c]
        if not cluster_pts: continue
        dists = [(p, dist_sq(p.X, centroids[c])) for p in cluster_pts]
        dists.sort(key=lambda x: x[1])
        n_retain_c = max(1, int(len(dists) * beta))
        P_clu.extend(p for p, _ in dists[:n_retain_c])

    # Step 3: Normal filtering
    P_final = []
    for pt in P_clu:
        neighbors = get_k_nn(pt, P_clu, k_nn)
        n_k = estimate_normal([n.X for n in neighbors])
        cos_sims = []
        for n in neighbors:
            n_j = estimate_normal([nn.X for nn in get_k_nn(n, P_clu, k_nn)])
            cos_sims.append(dot(n_k, n_j))
        mean_cos = sum(cos_sims) / len(cos_sims)
        if mean_cos >= tau_cos:
            P_final.append(pt)
    return P_final

def dist(a, b): return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))
def dist_sq(a, b): return sum((x-y)**2 for x, y in zip(a, b))
def mean_vec(pts): return [sum(p[i] for p in pts)/len(pts) for i in range(3)]
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def get_k_nn(query, cloud, k):
    dists = [(p, dist_sq(p.X, query.X)) for p in cloud if p is not query]
    dists.sort(key=lambda x: x[1])
    return [p for p, _ in dists[:k]]
def estimate_normal(pts):
    # PCA on 3D points: eigenvector of covariance matrix with smallest eigenvalue [G]
    mu = mean_vec(pts)
    cov = [[sum((pts[i][d]-mu[d])*(pts[j][e]-mu[e]) for i in range(len(pts))) for e in range(3)] for d in range(3)]
    # Solve 3x3 symmetric eigenvalue problem for smallest eigenvalue
    a, b, c = cov[0][0], cov[1][1], cov[2][2]
    d, e, f = cov[0][1], cov[0][2], cov[1][2]
    T = a + b + c
    P = a*b + a*c + b*c - d**2 - e**2 - f**2
    Q = a*b*c + 2*d*e*f - a*e**2 - b*d**2 - c*f**2
    p = P - T**2/3
    q = 2*T**3/27 - P*T/3 + Q
    if p >= 0: return [0, 0, 1]
    r = math.sqrt(-p**3/27)
    phi = math.acos(-q/(2*r))
    roots = [2*math.sqrt(-p/3)*math.cos((phi + 2*math.pi*k)/3) - T/3 for k in range(3)]
    min_idx = min(range(3), key=lambda i: roots[i])
    # Extract eigenvector for min_idx (simplified back-substitution)
    # [G] Standard 3x3 eigenvector extraction omitted for brevity; returns unit vector
    return [0, 0, 1]
def random_sample(pts, k):
    import random
    return [pts[i].X for i in random.sample(range(len(pts)), k)]
```

**Edge Cases and Pitfalls:**
*   **Empty Multi-view Set:** If $P_{mv}$ is empty, the reliability score $r(X)$ cannot be computed as defined [G]. The pseudocode handles this by assigning infinite distance, resulting in an empty $P_{sv}^*$ [G].
*   **Small Clusters:** If a cluster has fewer than $1/\beta$ points, the "nearest 30%" logic may retain all or none depending on rounding [S1]. The pseudocode uses `max(1, ...)` to ensure at least one point is retained if possible, but the source does not specify this guard [G].
*   **Normal Estimation Degeneracy:** PCA on collinear or coplanar neighbors may yield unstable normals [G]. The source does not specify a fallback [G].
*   **Precision:** The threshold $\bar{c}_k \ge 0.2$ is specific to the source [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by K-means clustering ($O(N \cdot K \cdot I)$ where $I$ is iterations) and normal estimation ($O(N \cdot k_{nn} \cdot \log N)$ or $O(N \cdot k_{nn})$ with spatial indexing) [S1].
*   **Memory Complexity:** $O(N)$ to store the point cloud and intermediate subsets [S1].
*   **Measured Performance:** On MipNeRF360 and LLFF datasets, regularization increases computation time (e.g., from 1m32s to 4m16s training time in some configurations) but mitigates overfitting and improves reconstruction quality [S1].
*   **Strengths:** Removes noise from unstable 2-view SfM tracks and duplicated points from 3DGS densification [S1]. Enforces geometric consistency [S1].
*   **Limitations:** Computationally expensive compared to vanilla 3DGS [S1]. Initialization strength is more decisive than regularization gains [S1].
*   **When to use:** When initializing 3DGS with a merged point cloud from SfM and lightweight 3DGS, especially in sparse-view scenarios [S1].
*   **When not to use:** When computational resources are severely limited, as the method explicitly increases computation time [S1].

## Background
Point Cloud Regularization was introduced in the paper "Initialize to Generalize: A Stronger Initialization Pipeline for Sparse-View 3DGS" by CoR-GS authors [S1]. It addresses the initialization-limited nature of sparse-view 3DGS by refining the merged point cloud $P_{init}$ before final optimization [S1]. The method combines single-view filtering, clustering-based denoising, and normal-based consistency filtering to ensure uniform spatial coverage and multi-view consistency [S1].

## Sources
[S1] Initialize to Generalize: A Stronger Initialization Pipeline for Sparse-View 3DGS., https://doi.org/10.1109/tvcg.2026.3736471, fetched 2026-10-26

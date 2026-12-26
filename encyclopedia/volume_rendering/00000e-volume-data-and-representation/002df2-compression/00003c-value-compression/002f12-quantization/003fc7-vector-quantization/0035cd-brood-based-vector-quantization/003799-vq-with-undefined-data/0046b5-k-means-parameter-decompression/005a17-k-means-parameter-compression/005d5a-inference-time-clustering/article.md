# Inference-Time Clustering

Also called: K-Means Token Merging, Token Clustering, Spherical K-Means Clustering, complexity-weighted initialization clustering, k-means on geometry tokens, k-means token clustering, strided initialization clustering

## Overview
Inference-Time Clustering is a token compression technique that groups geometry tokens into clusters via spherical k-means and merges each cluster into a single scene token, reducing the Gaussian budget while preserving cross-view consistency [S1, unofficial]. It solves the problem of redundant information in multi-view inputs by allowing adjustable compression at inference without retraining [S1, unofficial]. It differs from nearest-seed merging by using iterative refinement in cosine space, though nearest-seed assignment incurs only a 0.1–0.2 dB quality loss [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A set of $\nviews$ views, each containing $T$ patches. Each patch $i$ has an associated geometry token $g_i \in \mathbb{R}^d$ [S1, unofficial].
- **Output:** $K$ scene tokens (centroids) $z_k$ and their associated supporting observations (member patches) [S1, unofficial].

**Data Structures:**
- **Geometry Tokens:** A list of vectors $g_i$ [S1, unofficial].
- **Clusters:** A mapping from cluster index $k \in \{0, \dots, K-1\}$ to a set of member indices $C_k$ [S1, unofficial].
- **Centroids:** Vectors $z_k$ representing the mean geometry of cluster $C_k$ [S1, unofficial].

**Parameters:**
- **Compression Ratio ($r$):** Determines the target number of clusters $K$ [S1, unofficial].
- **Patches per View ($T$):** Number of patches per view [S1, unofficial].
- **Max Iterations:** Capped at 50 [S1, unofficial].

**Formulas:**
The number of clusters $K$ is derived from the compression ratio:
$$ r = \frac{K}{\nviews T}, \quad r \in (0,1] \quad \text{[S1, unofficial]} $$
During training, $r$ is sampled uniformly from $[0.2/\nviews, 1]$, which gives at least about 65 scene tokens at any view count [S1, unofficial]. A fixed Gaussian budget $B$ corresponds to $r = B/(G \nviews T)$ [S1, unofficial].

**Algorithm Steps:**

1. **Initialization:**
    - Compute a complexity score $c_i$ for each patch $i$ as its per-scene rank by mean image-gradient energy, normalized to $[0, 1]$ [S1, unofficial].
    - Sample $K$ initial seeds without replacement with probability proportional to $(0.05 + c_i)^2$ [S1, unofficial].
    - *Alternative:* Use a strided grid pattern for initialization [S1, unofficial].
    - Initialize each scene token as the mean of its cluster members: $z_{0,k} = |C_k|^{-1} \sum_{i \in C_k} g_i$, retaining them as supporting observations [S1, unofficial].

2. **Spherical K-Means Iteration:**
    - Run spherical k-means on $\ell_2$-normalized geometry tokens using cosine assignments [S1, unofficial].
    - For each token $g_i$, assign it to the cluster $k$ whose centroid $z_k$ has the highest cosine similarity [S1, unofficial].
    - Recompute each centroid $z_k$ as the mean of its assigned members: $z_k = \frac{1}{|C_k|} \sum_{i \in C_k} g_i$ [S1, unofficial].
    - Renormalize $z_k$ to unit length after each update [S1, unofficial].
    - Assignments remain discrete, while gradients propagate through the cluster means during training [S1, unofficial].
    - Repeat until convergence or max iterations (50) reached [S1, unofficial]. Convergence typically takes 2–3 iterations at $r=0.5$ and 7–9 at $r=0.1$ [S1, unofficial].

3. **Token Fusion (Merging):**
    - Merge all tokens assigned to cluster $C_k$ into a single scene token $z_k$ [S1, unofficial].
    - The merged scene token inherits the patches of all its members as supporting observations [S1, unofficial].
    - The cone loss takes the minimum over them: $\min_{i \in C_k} \|\pi_i (\mu_{kj}) - u_i\|$, so each Gaussian must fall into the full capacity (union of member cones) [S1, unofficial].
    - Skipping the merge step and keeping only the seed tokens degrades quality significantly (loss of 1.8 dB at $r=0.25$ and 5.7 dB at $r=0.1$) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def inference_time_clustering(geometry_tokens, num_views, patches_per_view, compression_ratio):
    """
    geometry_tokens: np.ndarray of shape (N * T, D)
    num_views: int N
    patches_per_view: int T
    compression_ratio: float r
    """
    N = num_views
    T = patches_per_view
    total_tokens = N * T
    K = int(np.ceil(compression_ratio * total_tokens))
    
    # Step 1: Initialization
    # Compute complexity score c_i as per-scene rank by mean image-gradient energy [S1, unofficial].
    # Gradient energy is approximated by token magnitude [G].
    gradient_energy = np.linalg.norm(geometry_tokens, axis=1)
    # Rank values to [0, 1]
    ranks = np.argsort(np.argsort(gradient_energy))
    c = ranks / (total_tokens - 1)
    
    # Sample K seeds without replacement with probability proportional to (0.05 + c_i)^2 [S1, unofficial].
    probs = (0.05 + c) ** 2
    probs = probs / probs.sum()
    seed_indices = np.random.choice(total_tokens, size=K, replace=False, p=probs)
    centroids = geometry_tokens[seed_indices].copy()
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)
    
    # Normalize input tokens for cosine similarity [S1, unofficial].
    tokens_norm = geometry_tokens / (np.linalg.norm(geometry_tokens, axis=1, keepdims=True) + 1e-8)
    
    # Step 2: Spherical K-Means Iteration
    assignments = np.zeros(total_tokens, dtype=int)
    max_iter = 50
    
    for iteration in range(max_iter):
        # Assignment: Cosine similarity on normalized vectors [S1, unofficial].
        similarities = np.dot(tokens_norm, centroids.T)
        new_assignments = np.argmax(similarities, axis=1)
        
        # Update: Recompute centroids as mean of members [S1, unofficial].
        new_centroids = np.zeros_like(centroids)
        for k in range(K):
            members = tokens_norm[new_assignments == k]
            if len(members) > 0:
                new_centroids[k] = members.mean(axis=0)
            else:
                new_centroids[k] = centroids[k]
        
        # Renormalize centroids after each update [S1, unofficial].
        norms = np.linalg.norm(new_centroids, axis=1, keepdims=True)
        centroids = new_centroids / (norms + 1e-8)
        
        assignments = new_assignments
        
        # Check convergence
        if np.array_equal(assignments, new_assignments):
            break
            
    # Step 3: Token Fusion
    # The final centroids z_k are the scene tokens [S1, unofficial].
    # The assignments define the clusters C_k [S1, unofficial].
    # Assignments remain discrete, while gradients propagate through the cluster means during training [G].
    # The merged scene token inherits the patches of all its members as supporting observations [S1, unofficial].
    # The cone loss takes the minimum over member patches: min_{i in C_k} ||pi(mu_kj) - ui|| [S1, unofficial].
    return centroids, assignments
```

**Pitfalls:**
- High compression (e.g., 20×, $r=0.05$) fails to fully recover thin structures and grass, which require over 8K Gaussians even with TokenBA refinement [S1, unofficial].
- The clustering space choice dominates quality: geometry tokens outperform backbone tokens (−0.7 dB), patch colors (−3.7 dB), image positions (−1.0 dB), and even ground-truth 3D points (−0.1 dB) at $r=0.1$ [S1, unofficial].

## Subtopics

### [K-Means++ Initialization](18746-k-means-initialization.md)
K-Means++ Initialization is a strategy for selecting initial cluster centers in k-means clustering that ensures the centers are relatively spread out across the data space. It addresses the problem that standard random initialization can lead to exponential runtime and locally optimal solutions far from the global optimum. By selecting subsequent centers with probability proportional to their squared distance from existing centers, it improves theoretical guarantees for both efficiency and clustering quality.

## Operating characteristics
- **Time Complexity:** The cost of k-means scales with $Tokens \times Clusters \times Iterations$ [S1, unofficial]. At 192 views with $r=0.5$, k-means iterations add 4.2 s over full capacity, making it the dominant overhead at high view counts [S1, unofficial]. At 128 views, k-means needs 17–45 iterations to converge, costing 1.9 s at 524K Gaussians [S1, unofficial].
- **Memory Complexity:** Reduces Gaussian memory footprint by storing only $K$ centroids and labels instead of $N \cdot T$ tokens [S1, unofficial]. At $r=0.5$, the token count is halved relative to full capacity [S1, unofficial].
- **Performance:** At $r=0.1$ and 6 views, 91% of geometry token clusters span at least two input views, matching the cross-view consistency of clustering ground-truth 3D points directly [S1, unofficial].
- **Strengths:** Allows adjustable compression at inference without retraining [S1, unofficial]. Preserves cross-view consistency better than clustering in other spaces [S1, unofficial].
- **Limitations:** High compression fails to fully recover thin structures and grass [S1, unofficial]. The clustering space choice dominates quality [S1, unofficial].

## Background
Inference-Time Clustering was introduced in the ZipSplat paper [S1, unofficial]. It builds on the idea that many patches observe the same surface from different viewpoints, carrying redundant information that can be merged [S1, unofficial]. The method was evaluated on DL3DV and RealEstate10K datasets [S1, unofficial].

## Sources
[S1] ZipSplat: Fewer Gaussians, Better Splats, https://doi.org/10.48550/arXiv.2606.05102, fetched 2026-10-29 (unofficial)

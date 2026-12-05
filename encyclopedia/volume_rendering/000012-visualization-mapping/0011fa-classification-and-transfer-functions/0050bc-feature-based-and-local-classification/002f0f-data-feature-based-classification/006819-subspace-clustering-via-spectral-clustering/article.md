# Subspace Clustering via Spectral Clustering

Also called: Spectral Subspace Clustering, Subspace Clustering

## Overview
Subspace Clustering via Spectral Clustering is a feature-based classification method that identifies low-dimensional linear subspaces within high-dimensional attribute spaces to group volume samples [S1]. It segments multivariate data by representing each sample as a linear combination of other samples to reveal underlying subspace structure [S1]. Unlike [Similarity-based Classification](12242-similarity-based-classification.md) which relies on pairwise distances, this method exploits the geometric property that samples from the same subspace can be linearly reconstructed from one another, revealing cluster structure through algebraic relationships [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $T$ data samples $\{\mathbf{x}_i \in \mathbb{R}^D\}_{i=1}^T$, where each $\mathbf{x}_i$ is a feature vector associated with a spatial position in the volume [S1].
*   **Output:** A clustering assignment for each sample, identifying which linear subspace it belongs to [S1]. This assignment drives the transfer function design, mapping subspace labels to opacity and color values [S1].

**Data Structures:**
1.  **Data Matrix $X$:** A $D \times T$ matrix where each column is a sample $\mathbf{x}_i$ [S1].
2.  **Coefficient Matrix $W$:** A $T \times T$ matrix where $W_{ij}$ represents the weight of sample $\mathbf{x}_j$ in the reconstruction of sample $\mathbf{x}_i$ [S1].
3.  **Affinity Matrix $A$:** A symmetric $T \times T$ matrix used for spectral clustering, derived from $W$ [S1].

**Algorithm Steps:**

1.  **Assumption:** Assume the data samples are drawn from a union of $n \ge 1$ linear subspaces $\{S_j\}_{j=1}^n$ with unknown dimensions $0 < d_j < D$ [S1].

2.  **Coefficient Matrix Construction:**
    Construct the coefficient matrix $W$ such that the data is approximately reconstructed by itself:
    $$ X \approx XW $$
    Subject to the constraint:
    $$ W_{ii} = 0 \quad \text{for } i = 1, \dots, T $$
    This constraint ensures that a sample is not used for its own reconstruction [S1]. The problem is highly ill-posed; therefore, an appropriate regularization penalty must be applied to $W$ [S1]. Common choices include sparsity, low-rank constraint, and L2 norm regularization [S1].

3.  **Affinity Matrix Construction:**
    Compute the adjacency (affinity) matrix $A$ from $W$:
    $$ A = |W| + |W^T| $$
    Here, $|W|$ denotes the element-wise absolute value of $W$ [S1]. This step creates a symmetric graph where edges represent the linear dependency between samples [S1].

4.  **Spectral Clustering:**
    Perform spectral clustering on the graph defined by $A$ to segment the data into distinct subspaces [S1].

5.  **Subspace Fitting (Post-Clustering):**
    Once samples are segmented into clusters, fit a linear model (e.g., via PCA) to each subspace to estimate its dimension and basis [S1]. This step is crucial for understanding the transitions between subspace views in dynamic projections [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def subspace_clustering_spectral(X, n_clusters=3000, reg_type='L2'):
    """
    X: numpy array of shape (D, T), D features, T samples [S1]
    n_clusters: number of clusters to segment [S1]
    reg_type: regularization type ('L2', 'sparsity', 'low_rank') [S1]
    Returns: cluster_labels array of shape (T,)
    """
    T = X.shape[1]
    D = X.shape[0]

    # Step 1 & 2: Construct Coefficient Matrix W
    # Solve X ≈ XW subject to W_ii = 0 with regularization [S1]
    # The source lists sparsity, low-rank, and L2 as regularization choices [S1]
    # but does not specify the exact optimization solver [S1].
    # For L2 regularization, a standard closed-form solution with zero diagonal is:
    if reg_type == 'L2':
        W = np.linalg.lstsq(X, X, rcond=None)[0]
        np.fill_diagonal(W, 0)
    else:
        raise NotImplementedError("Solver for sparsity/low-rank not specified in source [S1]")

    # Step 3: Construct Affinity Matrix A
    # A = |W| + |W^T| [S1]
    A = np.abs(W) + np.abs(W.T)

    # Step 4: Spectral Clustering
    # Compute normalized Laplacian L = I - D^{-1/2} A D^{-1/2} [G]
    degree = np.sum(A, axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
    L = np.eye(T) - D_inv_sqrt @ A @ D_inv_sqrt

    # Compute eigenvectors corresponding to the smallest eigenvalues [G]
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    U = eigenvectors[:, :n_clusters]

    # Normalize rows of eigenvector matrix [G]
    row_norms = np.linalg.norm(U, axis=1, keepdims=True)
    U_normalized = U / row_norms

    # Cluster rows using k-means [G]
    # Initialize centroids randomly
    np.random.seed(42)
    centroids = U_normalized[np.random.choice(T, n_clusters, replace=False)]
    labels = np.zeros(T, dtype=int)
    for _ in range(100):
        # Assign points to nearest centroid
        dists = np.linalg.norm(U_normalized[:, np.newaxis] - centroids[np.newaxis, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.all(new_labels == labels):
            break
        labels = new_labels
        # Update centroids
        for k in range(n_clusters):
            mask = labels == k
            if np.any(mask):
                centroids[k] = U_normalized[mask].mean(axis=0)

    return labels
```

**Parameters:**
*   **Regularization Type:** Determines how the ill-posed reconstruction problem is solved. Options cited: Sparsity, Low-rank, L2 [S1].
*   **Number of Clusters:** The source example uses 3000 clusters for a hyperspectral dataset, and this value is used consistently across datasets [S1].

**Edge Cases and Pitfalls:**
*   **Ill-posedness:** The reconstruction $X \approx XW$ has multiple solutions without regularization [S1].
*   **Scalability:** The method requires constructing an $m \times m$ affinity matrix, leading to high memory and time costs for large datasets [S1].
*   **Subspace Dimension:** The dimensions of the subspaces are unknown and must be estimated post-clustering (e.g., via PCA), which may not fully exploit relationships between subspaces [S1].

## Operating characteristics
*   **Time Complexity:** $O(m^2 d)$ to construct the affinity matrix, where $m$ is the number of samples and $d$ is the data dimension [S1].
*   **Memory Complexity:** $O(m^2)$ to store the affinity matrix [S1].
*   **Strengths:** Effectively handles high-dimensional attribute spaces by exploiting linear dependencies; suitable for dynamic projections and transfer function design in multivariate visualization [S1].
*   **Limitations:** High computational cost limits the number of samples that can be processed; requires data reduction (sampling) for large volumetric datasets to terminate in reasonable time [S1].
*   **When to Use:** When data exhibits distinct linear structures in feature space and scalar-based classification fails [S1].
*   **When Not to Use:** For very large datasets where $O(m^2)$ memory is prohibitive, or when the data does not conform to linear subspace assumptions [S1].

## Background
*   **Origin:** The method is described in the context of multivariate volume visualization through dynamic projections [S1].
*   **History:** It adapts techniques from machine learning literature on subspace clustering, specifically spectral clustering methods, to the domain of volume rendering and transfer function design [S1].
*   **Usage:** Used to find low-dimensional linear subspaces in the attribute space for dynamic projections and transfer function design [S1].

## Sources
[S1] Multivariate volume visualization through dynamic projections, https://doi.org/10.1109/ldav.2014.7013202, fetched 2026-10-26

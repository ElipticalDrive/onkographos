# Subspace Clustering via Spectral Clustering
Also called: Spectral Subspace Clustering, Subspace Clustering

## Overview
Subspace Clustering via Spectral Clustering is a feature-based classification method that identifies low-dimensional linear subspaces within high-dimensional attribute spaces by representing each data sample as a linear combination of others [S1]. It distinguishes itself from sibling methods like [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) and [Shape-based Transfer Function Generation](5941-shape-based-transfer-function-generation.md) by explicitly modeling the data as a union of non-uniform dimensional subspaces rather than relying on geometric derivatives or predefined shape priors [S1]. This approach is particularly suited for dynamic projection and transfer function design in multivariate volume visualization where attribute relationships are complex and non-linear [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A data matrix $X \in \mathbb{R}^{D \times T}$, where $T$ is the number of samples and $D$ is the data dimension (attribute space) [S1].
*   **Output:** An affinity matrix $A$ representing the subspace structure, and cluster labels identifying which subspace each sample belongs to [S1].

**Data Structures**
*   **Coefficient Matrix $W$:** A $T \times T$ matrix where $W_{ij}$ represents the coefficient of sample $j$ in the reconstruction of sample $i$ [S1].
*   **Affinity Matrix $A$:** A symmetric $T \times T$ matrix derived from $W$ [S1].

**Steps**
1.  **Assumption:** Assume the $T$ samples $\{x_i \in \mathbb{R}^D\}_{i=1}^T$ are drawn from a union of $n \ge 1$ linear subspaces $\{S_j\}_{j=1}^n$ with unknown dimensions $0 < d_j < D$ [S1].
2.  **Coefficient Matrix Construction:** Solve for $W$ such that $X \approx XW$ subject to $W_{ii} = 0$ for all $i = 1 \cdots T$ [S1]. The condition $W_{ii}=0$ ensures a sample is not used for its own reconstruction [S1].
    *   *Regularization:* Because the reconstruction problem is highly ill-posed with multiple solutions, an appropriate regularization penalty must be applied to $W$ [S1]. Common choices include sparsity, low-rank, or $L^2$ regularization [S1].
3.  **Affinity Matrix Computation:** Compute the adjacency matrix $A$ for spectral clustering using the coefficient matrix:
    $$ A = |W| + |W^T| $$
    where $|W|$ denotes the element-wise absolute value of $W$ [S1].
4.  **Clustering:** Apply a spectral clustering algorithm to the affinity matrix $A$ to segment the data into distinct subspaces [S1]. Any suitable clustering method (e.g., $k$-means) can be used [S1].
5.  **Subspace Fitting (Optional):** For each identified subspace, fit a linear model (e.g., using PCA) to estimate the dimension and basis [S1]. Note that independent PCA does not exploit relationships among subspaces [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def subspace_clustering_spectral(X, num_clusters, reg_type='L2'):
    """
    Performs subspace clustering via spectral clustering.
    
    Args:
        X: Data matrix of shape (D, T), where D is dimension and T is samples.
        num_clusters: Number of clusters to find.
        reg_type: String specifying the penalty on W ('sparsity', 'low-rank', 'L2').
        
    Returns:
        A: Affinity matrix of shape (T, T).
        labels: Cluster labels for each sample.
    """
    D, T = X.shape
    
    # Step 1 & 2: Construct coefficient matrix W
    # [G] Solve min_W ||X - XW||_F^2 + lambda * R(W) subject to W_ii = 0.
    # R(W) is the regularization penalty (L1 for sparsity, nuclear norm for low-rank, L2 for ridge).
    # This is a standard convex optimization problem solved via ADMM or projected gradient descent.
    W = solve_constrained_optimization(X, reg_type)
    
    # Enforce W_ii = 0 explicitly if not handled by solver
    for i in range(T):
        W[i, i] = 0.0
        
    # Step 3: Compute Affinity Matrix
    # A = |W| + |W^T|
    A = abs(W) + abs(W.T)
    
    # Step 4: Spectral Clustering
    # 1. Compute degree matrix and normalized Laplacian
    degrees = sum(A, axis=1)
    D_inv_sqrt = diag(1.0 / sqrt(degrees + 1e-8))
    L = eye(T) - D_inv_sqrt @ A @ D_inv_sqrt
    
    # 2. Compute k eigenvectors corresponding to smallest eigenvalues
    eigenvalues, eigenvectors = eigh(L)
    U = eigenvectors[:, :num_clusters]
    
    # 3. Normalize rows of U
    row_norms = norm(U, axis=1, keepdims=True)
    U_norm = U / row_norms
    
    # 4. Run k-means on rows of U_norm
    labels = kmeans(U_norm, num_clusters) # [G] Standard k-means clustering implementation
    
    return A, labels

def solve_constrained_optimization(X, reg_type):
    """
    [G] Standard convex optimization routine for subspace representation.
    Implements projected gradient or ADMM to minimize reconstruction error
    with the specified regularization penalty while enforcing W_ii = 0.
    """
    # Implementation depends on reg_type; returns T x T matrix W
    pass
```

**Parameters**
*   **Number of clusters:** The number of subspaces to identify. In the source implementation, 3000 clusters were used consistently across datasets [S1].
*   **Regularization Penalty:** The type of penalty applied to $W$ (sparsity, low-rank, or $L^2$) [S1]. The specific lambda value is not given in the sources [S1].

**Edge Cases and Pitfalls**
*   **Ill-posedness:** The reconstruction problem $X \approx XW$ is highly ill-posed with several possible solutions, necessitating careful regularization [S1].
*   **Scalability:** The method incurs significant computational cost. Time complexity is $O(m^2 d)$ and memory complexity is $O(m^2)$, where $m$ is the number of samples and $d$ is the data dimension [S1]. This limits the size of raw volumetric data that can be processed directly [S1].
*   **Data Reduction:** Due to hardware and complexity limits, data reduction via sampling and clustering is primarily relied upon to process large datasets [S1]. The sampling rate should be maximized as long as the algorithm terminates in reasonable time [S1].

## Operating characteristics
*   **Time Complexity:** $O(m^2 d)$, where $m$ is the number of samples and $d$ is the data dimension [S1].
*   **Memory Complexity:** $O(m^2)$ to construct the affinity matrix [S1].
*   **Strengths:** Effectively describes data using a collection of low-dimensional linear subspaces of unknown, non-uniform dimensions [S1]. It reveals underlying subspace structure by leveraging the fact that samples in the same subspace share a common basis [S1].
*   **Limitations:** The high memory and time complexity restricts application to large-scale raw volumetric data without prior sampling [S1]. The problem is ill-posed without regularization [S1].
*   **When to use:** When the attribute space contains distinct linear structures (subspaces) that define meaningful semantic regions (e.g., water, urban, vegetation) and dynamic projections are desired [S1].
*   **When not to use:** When the dataset is too large for $O(m^2)$ memory constraints and data reduction is not acceptable [S1].

## Background
The method originates from work on multivariate volume visualization through dynamic projections [S1]. It builds on the mathematical formulation of dynamic projections used in GGobi [S1]. The approach adapts subspace clustering techniques from machine learning literature [S1], specifically those based on spectral clustering [S1]. It was applied to hyperspectral image datasets (e.g., AVIRIS Standard Data) to demonstrate its versatility in identifying distinct regions such as water, urban environments, and vegetation [S1]. While primarily demonstrated on hyperspectral data, the framework is intended for multivariate volume visualization [S1].

## Sources
[S1] Multivariate volume visualization through dynamic projections, https://doi.org/10.1109/ldav.2014.7013202, fetched 2026-10-26

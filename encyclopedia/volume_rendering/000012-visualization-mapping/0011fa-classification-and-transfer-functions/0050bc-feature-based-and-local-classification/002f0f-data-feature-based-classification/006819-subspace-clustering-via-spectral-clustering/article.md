# Subspace Clustering via Spectral Clustering

Also called: Spectral Subspace Clustering, Subspace Clustering

## Overview
This method identifies low-dimensional linear subspaces within high-dimensional attribute spaces by representing each data sample as a linear combination of other samples, thereby revealing underlying subspace structures [S1]. It distinguishes itself from sibling methods like [Similarity-based Classification](12242-similarity-based-classification.md) by explicitly modeling data as a union of non-uniform dimensional subspaces rather than relying on pairwise distance metrics or fixed-dimensional clusters [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of $T$ data samples $\{x_i \in \mathbb{R}^D\}_{i=1}^T$, where $D$ is the dimensionality of the attribute space (e.g., multi-variate volume data features) [S1].
*   **Output:** An affinity matrix $A$ representing the subspace structure, which serves as the input for spectral clustering to segment data into distinct subspaces [S1].

**Data Structures**
*   **Data Matrix $X$:** A $D \times T$ matrix where each column $x_i$ is a sample [S1].
*   **Coefficient Matrix $W$:** A $T \times T$ matrix where $W_{ij}$ represents the coefficient of sample $x_j$ in the reconstruction of sample $x_i$ [S1].
*   **Affinity Matrix $A$:** A $T \times T$ symmetric matrix constructed from $W$ [S1].

**Steps**
1.  **Assumption:** Assume the data samples are drawn from a union of $n \ge 1$ linear subspaces $\{S_j\}_{j=1}^n$ with unknown dimensions $0 < d_j < D$ [S1].
2.  **Reconstruction:** Solve for the coefficient matrix $W$ such that $X \approx XW$, subject to the constraint $W_{ii} = 0$ for all $i = 1 \cdots T$ [S1]. This ensures a sample is not used for its own reconstruction [S1].
    *   *Note:* The reconstruction problem is highly ill-posed with multiple solutions [S1]. Regularization is required. Common penalties include sparsity, low-rank, or $L_2$ norms [S1].
3.  **Affinity Construction:** Compute the adjacency (affinity) matrix $A$ using the absolute values of the coefficients:
    $$ A = |W| + |W^T| $$
    where $|W|$ denotes the element-wise absolute value of $W$ [S1].
4.  **Clustering:** Apply spectral clustering to the affinity matrix $A$ to segment the data into distinct subspaces [S1].
5.  **Model Fitting (Optional):** Fit a linear model (e.g., via PCA) to each identified subspace to estimate its dimension and basis [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def subspace_clustering_spectral(X, regularization_type='sparsity'):
    """
    X: Data matrix of shape (D, T), where D is dimension and T is number of samples.
    regularization_type: String specifying the penalty on W ('sparsity', 'low-rank', 'L2').
    Returns: Affinity matrix A of shape (T, T).
    """
    T = X.shape[1]
    
    # Step 2: Solve for W such that X ≈ XW and W_ii = 0
    # This is an ill-posed problem requiring regularization.
    # The specific optimization solver depends on the regularization type.
    # [G] Placeholder for the specific optimization routine (e.g., Lasso for sparsity, 
    # nuclear norm minimization for low-rank, Ridge for L2).
    W = solve_reconstruction_problem(X, regularization_type)
    
    # Ensure diagonal is zero (self-reconstruction exclusion)
    for i in range(T):
        W[i, i] = 0
        
    # Step 3: Construct Affinity Matrix
    # A = |W| + |W^T|
    A = abs(W) + abs(W.T)
    
    return A
```

**Parameters**
*   **Number of clusters:** The number of subspaces to identify. In the source implementation, 3000 clusters were used consistently across datasets [S1].
*   **Regularization:** Choice of penalty on $W$ (sparsity, low-rank, or $L_2$) [S1].

**Edge Cases and Pitfalls**
*   **Ill-posedness:** The reconstruction $X \approx XW$ has several possible solutions without regularization [S1].
*   **Scalability:** The method is computationally expensive for large datasets. The construction of the affinity matrix requires $O(m^2 d)$ time and $O(m^2)$ memory, where $m$ is the number of samples and $d$ is the data dimension [S1]. Hardware capacities limit the size of raw volumetric data that can be processed [S1].
*   **Data Reduction:** To handle large datasets, sampling and clustering are used to maximize the sampling rate while ensuring the algorithm terminates in reasonable time [S1].

## Operating characteristics
*   **Time Complexity:** $O(m^2 d)$ to construct the affinity matrix, where $m$ is the number of samples and $d$ is the data dimension [S1].
*   **Memory Complexity:** $O(m^2)$ to store the affinity matrix [S1].
*   **Strengths:** Capable of decomposing data into distinct subspaces of varying dimensions (e.g., 2D, 3D, 4D) [S1]. It effectively finds low-dimensional linear subspaces in the attribute space for dynamic projections and transfer function design [S1].
*   **Limitations:** High computational cost limits direct application to very large volumetric datasets without prior data reduction (sampling) [S1]. The problem of finding $W$ is ill-posed [S1].
*   **When to use:** When the attribute space is high-dimensional and data is believed to lie on a union of low-dimensional linear subspaces of unknown, non-uniform dimensions [S1].
*   **When not to use:** When computational resources are limited and data reduction is not feasible, or when the data does not exhibit linear subspace structure [S1].

## Background
The method was introduced in the context of multivariate volume visualization through dynamic projections [S1]. It builds on the mathematical formulation of dynamic projections used in GGobi [S1]. The approach leverages subspace clustering algorithms from machine learning literature, specifically those based on spectral clustering, which have been shown to be effective for this task [S1]. It was applied to datasets such as hyperspectral images (AVIRIS Standard Data) to demonstrate its versatility in identifying meaningful regions (e.g., water, urban environments, vegetation) based on subspace labels [S1].

## Sources
[S1] Multivariate volume visualization through dynamic projections, https://doi.org/10.1109/ldav.2014.7013202, fetched 2026-10-26

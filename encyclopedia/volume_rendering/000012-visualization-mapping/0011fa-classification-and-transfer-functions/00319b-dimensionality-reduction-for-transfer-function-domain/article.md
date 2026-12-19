# Dimensionality Reduction for Transfer Function Domain

Also called: Isomap, LLE for Transfer Function Design, Local Linear Embedding (LLE), Local Linear Embedding (LLE) for Dimension Reduction, Locally Linear Embedding (LLE), Locally Linear Embedding (LLE) for Transfer Function Design

## Overview
Dimensionality reduction for transfer function (TF) design maps high-dimensional voxel feature vectors into a low-dimensional (typically 2D or 3D) global coordinate system to simplify the interactive classification of volume data [S1, S2]. It solves the problem that high-dimensional feature spaces are unintuitive for direct visual exploration, enabling users to separate and segment distinct volumetric structures based on voxel similarity in a 2D plot [S1, S2]. Unlike linear methods such as PCA, nonlinear algorithms like Isomap and LLE are preferred because TF domain points are often distributed in nonlinear manifolds, allowing these methods to preserve local neighborhood structures or geodesic distances that linear projections distort [S2].

## How it works
The method reduces the dimensionality of a feature vector space derived from volume data [S2]. The specific algorithm (Isomap or LLE) determines how distances are preserved, but the general pipeline involves feature extraction, dimensionality reduction, and classification [S1, S2].

### Inputs and Outputs
*   **Input:** A set of $N$ high-dimensional feature vectors $\mathbf{X} = \{\mathbf{X}_1, \dots, \mathbf{X}_N\}$, where each $\mathbf{X}_i \in \mathbb{R}^D$ [S1, S2]. The feature vectors typically include intensity, gradient magnitude, gradient components, Laplacian, and first-order statistics (mean, variance) [S2], or intensity, gradient, variance, entropy, and angular second moment [S1].
*   **Output:** A set of low-dimensional embedding vectors $\mathbf{Y} = \{\mathbf{Y}_1, \dots, \mathbf{Y}_N\}$, where $\mathbf{Y}_i \in \mathbb{R}^d$ (typically $d=2$ or $3$) [S1, S2].

### Data Structures
*   **Feature Matrix:** $N \times D$ matrix storing input vectors [S1, S2].
*   **Weight Matrix (LLE):** $N \times N$ sparse matrix $W$, where $W_{ij}$ is the reconstruction weight of neighbor $j$ for point $i$ [S1, S2].
*   **Graph Adjacency (Isomap):** Implicit or explicit graph storing $K$-nearest neighbors and edge weights (Euclidean distances) [S2].
*   **Embedding Matrix:** $N \times d$ matrix storing the final coordinates [S1, S2].

### Parameters
*   **$K$:** Number of nearest neighbors for graph construction. Determines graph sparsity [S2].
*   **$d$:** Target dimensionality of the embedding. Default is 2D [S1].
*   **Subsample Size:** For large volumes, a subset of voxels is used for the initial reduction (e.g., $128 \times 128 \times 24$ for 24D data, $50 \times 50 \times 24$ for 6D data) [S2].

### Algorithm Steps
The implementation depends on the chosen variant [S1, S2]. Below are the steps for the two primary nonlinear methods cited [S1, S2].

#### 1. Isomap (Isometric Mapping)
Isomap preserves geodesic distances on the manifold [S2].

1.  **Construct Neighborhood Graph:** For each point $\mathbf{X}_i$, compute Euclidean distances to all other points [S2]. Select the $K$ closest points as neighbors [S2]. Set edge weights to the Euclidean distance $\|\mathbf{X}_i - \mathbf{X}_j\|^2$ [S2]. No edge exists if points are not $K$-nearest neighbors [S2].
2.  **Compute Geodesic Distances:** Compute the shortest path between all pairs of nodes in the graph using Dijkstra's algorithm [S2]. This encodes the geodesic distance, approximating the distance on the manifold [S2].
3.  **Classical MDS:** Run Classical Multidimensional Scaling (MDS) on the geodesic distance matrix to find a low-dimensional representation $\{\mathbf{Y}_i\}$ where the Euclidean distance between points in $\mathbf{Y}$ is closest to the geodesic distance [S2].

#### 2. LLE (Locally Linear Embedding)
LLE preserves locally linear structures by reconstructing each point from its neighbors [S1, S2].

1.  **Find Neighbors:** For each point $\mathbf{X}_i$, find its $K$ nearest neighbors in high-dimensional space based on Euclidean distance [S2].
2.  **Compute Reconstruction Weights:** Compute weights $W_{ij}$ that minimize the reconstruction error $\epsilon(W)$ subject to constraints:
    $$ \epsilon(W) = \sum_i \left\| \mathbf{X}_i - \sum_j W_{ij} \mathbf{X}_j \right\|^2 $$
    Constraints:
    *   $W_{ij} = 0$ if $\mathbf{X}_j$ is not a $K$-nearest neighbor of $\mathbf{X}_i$ [S2].
    *   $\sum_j W_{ij} = 1$ for all $i$ [S1, S2].
3.  **Compute Embedding:** Find low-dimensional coordinates $\mathbf{Y}_i$ by minimizing the embedding cost function $\phi(Y)$:
    $$ \phi(Y) = \sum_i \left\| \mathbf{Y}_i - \sum_j W_{ij} \mathbf{Y}_j \right\|^2 $$
    This is solved by finding the $d+1$ eigenvectors of the matrix $(I - W)^T (I - W)$ corresponding to the smallest positive eigenvalues [S1, S2]. The eigenvector with the smallest eigenvalue (zero) is discarded to prevent trivial solutions [S1, S2].

#### 3. Classification and Rendering
1.  **Cluster:** Apply a clustering algorithm (e.g., k-means) to the low-dimensional embeddings $\mathbf{Y}$ to group voxels into classes [S1].
2.  **Assign Properties:** Assign color and opacity to each class [S1].
3.  **Render:** Use the assigned properties to generate the final volume rendering [S1].

### Interpolation for New Data (Scalability)
To apply the TF to a large volume without re-running LLE on all points, use the weights derived from the reference subset [S2]:
1.  For a new point $\mathbf{X}$ in the large volume, find its 3 nearest neighbors $\{\mathbf{X}_{(1)}, \mathbf{X}_{(2)}, \mathbf{X}_{(3)}\}$ from the reference data used for TF design [S2].
2.  Solve for weights $w_i$ by minimizing:
    $$ \left\| \mathbf{X} - \sum_{i=1}^3 w_i \mathbf{X}_{(i)} \right\|^2 $$
    subject to $\sum_{i=1}^3 w_i = 1$ [S2].
3.  Estimate the low-dimensional embedding $\mathbf{Y}$ of $\mathbf{X}$ by linearly interpolating the embeddings of the neighbors:
    $$ \mathbf{Y} = \sum_{i=1}^3 w_i \mathbf{Y}_{(i)} $$
    [S2].

### Pseudocode (LLE Core)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lle_reduce(X, k, d):
    """
    X: list of N vectors, each of length D
    k: number of neighbors
    d: target dimensionality
    Returns: Y, list of N vectors of length d
    """
    N = len(X)
    D = len(X[0])

    # Step 1: Find K-nearest neighbors
    neighbors = []
    for i in range(N):
        dists = []
        for j in range(N):
            if i == j:
                dists.append((float('inf'), j))
            else:
                dist = 0.0
                for dim in range(D):
                    diff = X[i][dim] - X[j][dim]
                    dist += diff * diff
                dists.append((dist, j))
        dists.sort(key=lambda x: x[0])
        neighbors.append([idx for _, idx in dists[:k]])

    # Step 2: Compute reconstruction weights W
    W = [[0.0] * N for _ in range(N)]
    for i in range(N):
        n_indices = neighbors[i]
        # Compute local covariance matrix C
        C = [[0.0] * k for _ in range(k)]
        for p in range(k):
            for q in range(k):
                val = 0.0
                for dim in range(D):
                    diff_p = X[n_indices[p]][dim] - X[i][dim]
                    diff_q = X[n_indices[q]][dim] - X[i][dim]
                    val += diff_p * diff_q
                C[p][q] = val

        # Solve constrained system: [C 1; 1^T 0] [w; lambda] = [0; 1]
        A = [row[:] for row in C]
        for p in range(k):
            A[p].append(1.0)
        A.append([1.0] * k + [0.0])
        b = [0.0] * (k + 1)
        b[-1] = 1.0

        w = solve_linear_system(A, b)

        for p in range(k):
            W[i][n_indices[p]] = w[p]

    # Step 3: Compute low-dimensional embedding Y
    # M = (I - W)^T (I - W)
    I_W = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            I_W[i][j] = (1.0 if i == j else 0.0) - W[i][j]

    M = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            val = 0.0
            for p in range(N):
                val += I_W[p][i] * I_W[p][j]
            M[i][j] = val

    # Compute eigenvalues and eigenvectors of M using a standard symmetric solver [G]
    eigenvalues, eigenvectors = standard_eigen_solver(M)

    # Select d eigenvectors corresponding to smallest non-zero eigenvalues
    indices = sorted(range(N), key=lambda i: eigenvalues[i])
    Y = []
    for idx in indices[1:d+1]:
        Y.append(eigenvectors[idx])

    return Y

def solve_linear_system(A, b):
    """Gaussian elimination with partial pivoting for Ax = b."""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        max_row = i
        for k in range(i+1, n):
            if abs(M[k][i]) > abs(M[max_row][i]):
                max_row = k
        M[i], M[max_row] = M[max_row], M[i]
        for k in range(i+1, n):
            factor = M[k][i] / M[i][i]
            for j in range(i, n+1):
                M[k][j] -= factor * M[i][j]
    x = [0.0] * n
    for i in range(n-1, -1, -1):
        x[i] = M[i][n]
        for j in range(i+1, n):
            x[i] -= M[i][j] * x[j]
        x[i] /= M[i][i]
    return x

def standard_eigen_solver(M):
    """Returns (eigenvalues, eigenvectors) for symmetric matrix M [G].
    Implements a simple Jacobi eigenvalue algorithm for symmetric matrices."""
    n = len(M)
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    D = [row[:] for row in M]
    for _ in range(100):
        max_val = 0.0
        p, q = 0, 1
        for i in range(n):
            for j in range(i+1, n):
                if abs(D[i][j]) > max_val:
                    max_val = abs(D[i][j])
                    p, q = i, j
        if max_val < 1e-10:
            break
        theta = 0.5 * math.atan2(2 * D[p][q], D[q][q] - D[p][p])
        c, s = math.cos(theta), math.sin(theta)
        for i in range(n):
            if i != p and i != q:
                D[i][p] -= s * (D[i][q] + c * D[i][p])
                D[i][q] += c * (D[i][q] - s * D[i][p])
                D[p][i] = D[i][p]
                D[q][i] = D[i][q]
        D[p][p] -= s * (2 * c * D[p][q] + s * (D[q][q] - D[p][p]))
        D[q][q] += c * (2 * c * D[p][q] - s * (D[q][q] - D[p][p]))
        D[p][q] = D[q][p] = 0.0
        for i in range(n):
            if i != p and i != q:
                V[i][p] -= s * (V[i][q] + c * V[i][p])
                V[i][q] += c * (V[i][q] - s * V[i][p])
            V[p][i] -= s * (V[q][i] + c * V[p][i])
            V[q][i] += c * (V[q][i] - s * V[p][i])
    return D, V
```

## Subtopics

### [Feature Vector Construction for Multi-Channel Transfer Functions](6563-feature-vector-construction-for-multi-channel-transfer-funct.md)
Generates a high-dimensional signature for each voxel to encode areas of interest in multi-channel volume data, enabling the application of dimensionality reduction algorithms. It differs from its siblings by defining the explicit feature space (intensity, gradient, Laplacian, statistics) that serves as the input to those reduction algorithms, rather than defining the reduction algorithm itself. Choose this when dealing with multi-channel data (e.g., confocal microscopy) where correlations between channels must be captured.

### [t-SNE for Transfer Function Design](7098-t-sne-for-transfer-function-design.md)
Applies dimensionality reduction to multivariate voxel data to create a 2D similarity plot, enabling separation of phases based on voxel similarity. Unlike its siblings, it specifically employs a Fast Semi-Supervised t-SNE (FSS.t-SNE) variant that combines semi-supervised learning constraints with a Barnes-Hut approximation, reducing computational complexity from $O(N^2)$ to $O(N \log^2 N)$ for HD similarity and $O(N \log N)$ for optimization. Choose this when preserving both local and global structures with class label guidance is required.

### [LLE-based Transfer Function Design](8549-lle-based-transfer-function-design.md)
Maps high-dimensional volume parameters into a low-dimensional (typically 2D) global coordinate system to simplify interactive TF design. Unlike PCA or metric MDS, LLE eliminates the need to estimate pairwise distances between widely separated points, making it superior for identifying underlying nonlinear manifold structures. Choose this when the data lies on a nonlinear manifold and local linear structures are important.

### [Pivot MDS](9500-pivot-mds.md)
A linear-time variant of Multidimensional Scaling (MDS) used to project high-dimensional voxel data into a low-dimensional space (typically 2D or 3D) while preserving relative distances between points. It solves the computational bottleneck of classical MDS ($O(n^3)$) by using a heuristic to select only two pivot points per dimension and projecting all other points via interpolation. Choose this when a linear approximation of MDS is needed for speed.

### [SNETF](20017-snetf.md)
Constructs transfer functions by mapping high-dimensional voxel feature vectors into a 2D latent space using Stochastic Neighbor Embedding (SNE). Unlike PCA or SOM-based methods which often merge objects or cause boundary intersections, SNETF preserves neighborhood identities to separate objects and their boundaries without overlap. Choose this when distinct object separation without boundary overlap is critical.

### Scalability via Subsampling for Dimensionality Reduction
To handle large volumes, a small cube containing interesting parts is cut out from the entire data volume (e.g., $128 \times 128 \times 24$ voxels for 24D data, $50 \times 50 \times 24$ voxels for 6D data) [S2]. The transfer function is calculated on this small subset, and the result is extended to the rest of the volume using LLE interpolation (finding nearest neighbors in the reference data and interpolating the low-dimensional embedding) [S2]. Choose this when the full volume is too large for direct LLE computation (e.g., >60,000 points) [S2].

## Operating characteristics
*   **Time Complexity:**
    *   **Isomap:** Step 1 (K-NN) is $O(N^2 D)$ naively, optimizable. Step 2 (Dijkstra) is $O(N^2)$ naively, or $O(N \log N + E)$ with Fibonacci heap. Step 3 (MDS) is $O(N^3)$ [S2].
    *   **LLE:** Step 1 (K-NN) is $O(N^2 D)$. Step 2 (Weights) is $O(N \cdot K^3)$ or $O(N \cdot K^2)$ depending on solver. Step 3 (Eigenvectors) is $O(N^3)$ for dense matrix, but $W$ is sparse, allowing iterative solvers. However, finding eigenvectors of the smallest eigenvalues is more expensive than finding largest eigenvalues (as in PCA) [S2].
*   **Memory Complexity:**
    *   **Isomap:** Produces a dense distance matrix, consuming more memory [S2].
    *   **LLE:** The weight matrix $W$ is sparse, consuming less memory than Isomap's dense matrix [S2].
*   **Performance:** LLE computation of eigenvectors for a $400,000 \times 400,000$ matrix is prohibitively expensive, but feasible for $60,000 \times 60,000$ with efficient numerical methods [S2].
*   **Strengths:** Preserves global nonlinear structure from locally linear fits (LLE) or geodesic distances (Isomap). Eliminates need to estimate pairwise distances between widely separated points (LLE) [S1].
*   **Limitations:** LLE causes loss and distortion of information, so it cannot provide quantitative information as accurate as PCbTF, but is suitable for revealing qualitative aspects like shape and dissimilarity [S1]. Computational cost is higher than PCA [S2].
*   **When to Use:** When TF domain points are distributed in a nonlinear way and linear methods (PCA) fail to preserve structure [S2]. When qualitative separation of regions is more important than quantitative accuracy [S1].
*   **When Not to Use:** When quantitative accuracy is required (use PCbTF) [S1]. When the volume is extremely large and direct computation exceeds available memory or time limits [S2].

## Background
Originated from the application of nonlinear dimensionality reduction techniques (Isomap, LLE) to multi-dimensional transfer function design in volume rendering [S1, S2]. LLE was introduced by Roweis and Saul [RS00] as an unsupervised learning algorithm for dimension reduction [S1]. Isomap was introduced by Tenenbaum et al. [S2]. These methods were adopted to address the limitations of linear methods (PCA) in capturing the nonlinear manifold structures inherent in high-dimensional feature spaces of volume data [S1, S2]. They are used in conjunction with parallel coordinates based transfer function (PCbTF) design and other multi-channel visualization techniques [S1, S2].

## Sources
[S1] Multi-dimensional Reduction and Transfer Function Design using Parallel ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC4536824/, fetched 2026-10-27
[S2] PDF Dimensionality reduction on multi-dimensional transfer functions for ..., https://cseweb.ucsd.edu/~hskim/files/IVS_ivs20106.pdf, fetched 2026-10-27

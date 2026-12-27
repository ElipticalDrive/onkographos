# Continuous Indexed Points for Multivariate Volume Visualization

Also called: Indexed Points Computation, Indexed points calculation, Parallel coordinates indexed points

## Overview
Continuous Indexed Points is a technique for visualizing local linear correlations in multivariate volume data by encoding spatial neighborhood information into a density representation within parallel coordinates [S1, S2]. It transforms spatial data points into a 2D image domain using point-line duality, allowing users to identify correlations between two or three variables via 1-flat and 2-flat indexed points [S1]. Unlike standard indexed points which are unbounded and asymmetric, this method uses an angle-uniform transformation and Kernel Density Estimation (KDE) to create a continuous, bounded density model that facilitates interactive exploration and occlusion shading [S1].

## How it works
The method operates in two stages: a precomputation stage that calculates spatial correlations and transforms them to continuous indexed points, and an interactive stage for visualization and interaction [S1].

### Inputs and Outputs
*   **Input:** A multivariate volume dataset defined by a mapping $\tau: \mathbb{R}^n \to \mathbb{R}^m$, where $n=3$ is the spatial dimensionality and $m$ is the number of data attributes (dimensions) [S1].
*   **Output:** A 2D density representation in the parallel coordinates image domain, where each pixel value $\rho(\boldsymbol{\tau})$ represents the density of indexed points [S1].

### Data Structures
1.  **Saliency Map ($S_f$):** A scalar volume of the same resolution as the input, used to guide octree construction [S1].
2.  **Octree:** A hierarchical spatial structure where nodes are subdivided based on the value range of $S_f$ [S1].
3.  **Local Linear Information Volume:** A multivariate volume storing the reconstructed local linear features $(\xi, \mathbf{e}_1, \mathbf{e}_2)$ for each sample [S1].
    *   $\xi \in \mathbb{R}^m$: The data value vector at the sample location.
    *   $\mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^m$: The first and second principal eigenvectors of the local neighborhood [S1].

### Parameters
*   $m$: Dimensionality of the data value vector $\tau(\mathbf{x})$ [S1].
*   $n$: Dimensionality of the spatial domain ($n=3$ for volumes) [S1].
*   $p$: Dimensionality of indexed points (1-flat for $p=1$, 2-flat for $p=2$) [S1].
*   $t_s$: Subdivision threshold for the octree. A node is subdivided if the difference between the minimum and maximum values of $S_f$ in the region is greater than $t_s$ [S1].
*   $t_e$: Variance threshold for leaf nodes. If a leaf node's variance is smaller than $t_e$, the linear fit computed for the node is used for every sample within it [S1].

### Algorithm Steps

#### 1. Precomputation: Hierarchical Spatial Structure Construction
To accelerate local PCA, an octree is constructed considering all $m$ dimensions [S1].

1.  **Compute Gradient Magnitude:** For each volume attribute, compute the gradient magnitude $S(\mathbf{x})$ [S1].
2.  **Filter Saliency:** Convolve $S(\mathbf{x})$ with a low-pass filter $\zeta$ to obtain the filtered saliency map $S_f(\mathbf{x})$:
    $$ S_f(\mathbf{x}) = \zeta(\mathbf{x}) * S(\mathbf{x}) $$
    [S1]
3.  **Build Octree:**
    *   Start with a root node covering the entire volume [G].
    *   For each node, calculate the minimum and maximum values of $S_f$ within its region [G].
    *   If $\max(S_f) - \min(S_f) > t_s$, subdivide the node into 8 children [S1].
    *   Repeat until all leaf nodes satisfy the condition or a maximum depth is reached [S1].

#### 2. Precomputation: Local Linear Fitting
For each sample $\mathbf{x}$, compute the local linear information $(\xi, \mathbf{X})$ where $\xi = \tau(\mathbf{x})$ and $\mathbf{X} \in \mathbb{R}^{p \times m}$ contains $p$ eigenvectors [S1].

1.  **Identify Neighborhood:** Determine the spatial neighborhood of $\mathbf{x}$. If $\mathbf{x}$ is in a leaf node of the octree, use the samples within that leaf node [S1].
2.  **Monte Carlo Sampling:** Sample points within the spatial neighborhood of $\mathbf{x}$ [S1].
3.  **Principal Component Analysis (PCA):**
    *   Collect the multivariate data values $\tau(\mathbf{x}_i)$ for all sampled points $\mathbf{x}_i$ in the neighborhood [S1].
    *   Compute the covariance matrix of these values [G].
    *   Extract the top $p$ eigenvectors $\mathbf{e}_1, \dots, \mathbf{e}_p$ corresponding to the largest eigenvalues [G].
4.  **Store Results:**
    *   If the sample $\mathbf{x}$ is in a leaf node with variance $< t_e$, reuse the eigenvectors computed for the leaf node's representative sample [S1].
    *   Otherwise, store $\xi$ and $\mathbf{e}_1, \dots, \mathbf{e}_p$ in the Local Linear Information Volume [S1].

#### 3. Transformation: Indexed Points Calculation
Convert the local linear information $(\xi, \mathbf{X})$ to indexed points in parallel coordinates [S1].

**For 1-flat indexed points ($p=1$, correlations between two variables):**
1.  Let $\mathbf{e}_1$ be the first eigenvector [S1].
2.  For each pair of adjacent attributes $(j, j+1)$ in the parallel coordinates axes ($j = 1 \dots m-1$):
    *   Project the point $\xi$ and the vector endpoint $\xi + \mathbf{e}_1$ onto the 2D subspace spanned by axes $j$ and $j+1$ [S1].
    *   This results in a line segment or point representation in the 2D parallel coordinate plot for that axis pair [S1].

**For 2-flat indexed points ($p=2$, correlations between three variables):**
1.  Let $\mathbf{e}_1, \mathbf{e}_2$ be the first two eigenvectors [S1].
2.  Compute the normal vector $\mathbf{n}$ to the plane spanned by $\mathbf{e}_1$ and $\mathbf{e}_2$:
    $$ \mathbf{n} = \mathbf{e}_1 \times \mathbf{e}_2 $$
    [S1]
3.  For each triplet of attributes $(j, j+1, j+2)$ ($j = 1 \dots m-2$):
    *   Project the point $\xi$ and the point $\xi + \mathbf{n}$ onto the 3D subspace spanned by axes $j, j+1, j+2$ [S1].
    *   Visualize this projection as a point on the 2D image plane associated with these three axes [S1].

#### 4. Transformation: Angle-Uniform Transformation
Standard indexed points are unbounded and asymmetric. Apply an angle-uniform transformation to bound and symmetrize the representation for visualization [S1].
*   [G] Map the unbounded coordinates of the indexed points to a bounded domain (e.g., $[-1, 1]$ or $[0, 1]$) using a tangent or sigmoid-like function that preserves angular relationships in the parallel coordinates space.

#### 5. Density Estimation: Kernel Density Estimation (KDE)
Generate a continuous density representation $\rho$ in the image domain [S1].

1.  For each pixel $\boldsymbol{\tau}$ in the 2D image domain:
2.  Compute the density using geometric measure theory:
    $$ \rho(\boldsymbol{\tau}) = \int_{h^{-1}(\boldsymbol{\tau})} \frac{s(\mathbf{x})}{|\text{Vol}(Dh)(\mathbf{x})|} d^{(n-2)}\mathbf{x} $$
    Where $h = g \circ f$ is the combined mapping from spatial domain to image domain, and $s(\mathbf{x})$ is a weighting factor [S1].
3.  [G] In practice, this integral is approximated by summing contributions from all indexed points within a dynamic bandwidth kernel centered at $\boldsymbol{\tau}$.

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_continuous_indexed_points(volume_data, m, n=3, p=1, t_s=0.1, t_e=1e-6):
    # volume_data: numpy array of shape (D, H, W, m)
    # m: number of attributes
    # p: dimensionality of indexed points (1 or 2)
    # t_s: octree subdivision threshold
    # t_e: leaf node variance threshold

    # Step 1: Compute Saliency Map
    gradients = np.gradient(volume_data, axis=(0, 1, 2))
    S = np.max(np.sqrt(sum(g**2 for g in gradients)), axis=-1)
    S_f = scipy.ndimage.gaussian_filter(S, sigma=1.0)

    # Step 2: Build Octree
    def build_octree(data, threshold):
        # Standard recursive octree subdivision based on value range
        pass
    octree = build_octree(S_f, t_s)

    # Step 3: Local Linear Fitting
    local_linear_volume = np.zeros((D, H, W, m + 2*p))
    for x in np.ndindex(D, H, W):
        leaf_node = octree.get_leaf_node(x)
        if leaf_node.is_homogeneous(variance_threshold=t_e):
            xi, eigenvectors = leaf_node.precomputed_fit
        else:
            neighbors = sample_spatial_neighbors(x, leaf_node.samples)
            neighbor_values = volume_data[neighbors]
            mean_val = np.mean(neighbor_values, axis=0)
            covariance = np.cov(neighbor_values - mean_val, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            idx = np.argsort(eigenvalues)[::-1]
            eigenvectors = eigenvectors[:, idx]
            xi = volume_data[x]
            eigenvectors = eigenvectors[:, :p]
        local_linear_volume[x] = np.concatenate([xi, eigenvectors.flatten()])

    # Step 4: Compute Indexed Points
    indexed_points_2d = []
    if p == 1:
        for j in range(m - 1):
            for x in np.ndindex(D, H, W):
                xi = local_linear_volume[x, :m]
                e1 = local_linear_volume[x, m:m+1].flatten()
                xi_proj = np.array([xi[j], xi[j+1]])
                e1_proj = np.array([e1[j], e1[j+1]])
                xi_proj_t = angle_uniform_transform(xi_proj)
                e1_proj_t = angle_uniform_transform(e1_proj)
                indexed_points_2d.append((xi_proj_t, e1_proj_t, j))
    elif p == 2:
        for j in range(m - 2):
            for x in np.ndindex(D, H, W):
                xi = local_linear_volume[x, :m]
                e1 = local_linear_volume[x, m:m+1].flatten()
                e2 = local_linear_volume[x, m+1:m+2].flatten()
                n = np.cross(e1, e2)
                xi_proj = np.array([xi[j], xi[j+1], xi[j+2]])
                n_proj = np.array([n[0], n[1], n[2]])
                xi_plus_n_proj = xi_proj + n_proj
                point_2d = project_3d_to_2d_parallel(xi_proj, xi_plus_n_proj)
                indexed_points_2d.append((point_2d, j))

    # Step 5: Kernel Density Estimation
    image_domain = np.zeros((H, W))
    for point in indexed_points_2d:
        add_kde_contribution(image_domain, point.position, bandwidth=dynamic_bandwidth(point))
    return image_domain

# Helper definitions
def angle_uniform_transform(v):
    # Bounded symmetric mapping preserving angular relationships
    return np.arctan(v) / (np.pi / 2)

def project_3d_to_2d_parallel(xi_proj, xi_plus_n_proj):
    # Standard parallel coordinates projection from 3D subspace to 2D image plane
    return np.mean([xi_proj, xi_plus_n_proj], axis=0)

def add_kde_contribution(grid, position, bandwidth):
    # Standard KDE update with dynamic bandwidth
    grid += scipy.stats.gaussian_kde(position, bw_method=bandwidth).evaluate(grid)

def dynamic_bandwidth(point):
    # Returns bandwidth based on local point density
    return 1.0

def sample_spatial_neighbors(x, count):
    # Returns indices of `count` random neighbors in the spatial neighborhood
    return np.random.randint(0, max(D, H, W), size=(count, 3))
```

### Edge Cases and Pitfalls
*   **False Positives:** Indexed points computed without spatial embedding (i.e., ignoring the spatial neighborhood constraint) result in a large number of false positives compared to the method with spatial embedding [S1].
*   **Computational Cost:** Computing local PCA for every volume sample is costly, especially since it involves all $m$ dimensions. The octree acceleration is important for scalability [S1].
*   **Unbounded Coordinates:** Standard indexed points are unbounded and asymmetric for positive/negative correlations, which prevents visualization in a limited image plane. The angle-uniform transformation is required to resolve this [S1].

## Subtopics

### [Parallel Coordinates with Dimensionality Reduction](11698-parallel-coordinates-with-dimensionality-reduction.md)
A user interface technique for multivariate volume visualization that maps volumetric attributes to axes in Parallel Coordinates (PCs), where user-specified values act as control points. It addresses the difficulty of interpreting PCs with a large number of attributes by incorporating dimensionality reduction methods, such as Locally Linear Embedding (LLE), to project arbitrary dimensions into a 2D space for global data investigation and manipulation. It builds on [Continuous Indexed Points for Multivariate Volume Visualization](8878-continuous-indexed-points-for-multivariate-volume-visualizat.md) by providing a global exploration mechanism for the local correlations encoded therein [G].

### [Rendering Continuous Indexed Points](14769-rendering-continuous-indexed-points.md)
Rendering Continuous Indexed Points is a visualization technique that represents linear structures in parallel coordinates using continuous indexed points to visualize multivariate volumes. It improves multivariate volume visualization by providing directional occlusion shading for good spatial perception and allowing users to classify features based on density patterns. It differs from its sibling, [Multivariate Indexed Points Transfer Function](14772-multivariate-indexed-points-transfer-function.md), by focusing on the rendering of the indexed point layer within the parallel coordinate space rather than defining transfer functions for volume raycasting.

### [Multivariate Indexed Points Transfer Function](14772-multivariate-indexed-points-transfer-function.md)
This method defines the transfer function lookup mechanism for continuous indexed points, mapping multivariate volume data samples to color and opacity values via precomputed indexed point locations in image space. It solves the problem of efficiently applying multivariate transfer functions by avoiding costly on-the-fly local fitting transformations during rendering, instead relying on precomputed volumes that map spatial positions directly to indexed point coordinates. It differs from general multivariate transfer functions by utilizing a subspace-aware ID map to handle overlapping indexed points from different subspaces, distinguishing it from its sibling [Rendering Continuous Indexed Points](14769-rendering-continuous-indexed-points.md) which focuses on the rasterization of the points themselves rather than the transfer function logic.

## Operating characteristics
*   **Time Complexity:** The precomputation stage is dominated by the local PCA computation for each volume sample, which is computationally expensive due to the involvement of all $m$ dimensions. The octree acceleration reduces the effective number of PCA computations by grouping homogeneous regions [S1].
*   **Memory Complexity:** Requires storage for the input volume, the saliency map, the octree, and the local linear information volume. The local linear information volume stores $m + 2p$ values per sample [S1].
*   **Strengths:**
    *   Encodes local linear correlations in multivariate data effectively [S1].
    *   Supports interactive exploration via multivariate transfer function widgets in the parallel coordinates image plane [S1].
    *   Reduces false positives by incorporating spatial embedding [S1].
    *   Handles both 1-flat (2-variable) and 2-flat (3-variable) correlations [S1].
*   **Limitations:**
    *   Computationally expensive for large multivariate volumes without acceleration structures [S1].
    *   Requires careful tuning of parameters $t_s$ and $t_e$ for optimal octree granularity and feature detection [S1].
    *   Limited to visualizing correlations up to 3 variables (2-flat) in a single indexed point representation [S1].
*   **When to Use:** When analyzing local linear correlations in multivariate volume data (e.g., multifield, multi-attribute) and needing to identify relationships between 2 or 3 variables simultaneously [S1].
*   **When Not to Use:** When global, non-linear correlations are the primary focus without local spatial context, or when computational resources are severely limited for large datasets [S1].

## Background
The method was introduced by Liang Zhou, Xinyi Gou, and Daniel Weiskopf in 2025 [S1]. It builds on the concept of indexed points in parallel coordinates, which represent linear structures to encode local correlations [S1, S2]. The technique addresses the limitations of traditional multivariate plots (like scatterplot matrices) in identifying spatial features in volumetric data [S1]. It integrates concepts from geometric measure theory for density estimation and hierarchical spatial data structures for performance optimization [S1].

## Sources
[S1] Continuous Indexed Points for Multivariate Volume Visualization, https://doi.org/10.26599/cvm.2025.9450496, fetched 2026-10-26
[S2] (PDF) A Comparison between GPU-based Volume Ray Casting ..., https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26

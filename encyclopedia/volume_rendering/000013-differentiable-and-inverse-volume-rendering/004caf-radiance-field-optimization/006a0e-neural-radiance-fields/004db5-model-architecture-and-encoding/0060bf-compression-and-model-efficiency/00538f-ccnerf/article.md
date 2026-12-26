# CCNeRF

Also called: Compressible-Composable NeRF, Rank-residual Decomposition NeRF

## Overview
CCNeRF is a neural field representation that enables efficient compression and composition of 3D scenes by learning a hybrid tensor rank decomposition without using neural networks for rendering [S1]. Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) for the shared architectural principles [G]. Unlike NeRF variants that rely on a shared MLP renderer (e.g., NSVF) or hybrid tensor-MLP approaches (e.g., TensoRF), CCNeRF models the radiance field *only* with tensor rank decomposition, preserving low-rank approximation properties that allow dynamic model size adjustment via rank truncation and arbitrary composition via rank concatenation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D images with known camera poses $(o, d)$ and a target rank configuration (ratio of vector-based to matrix-based components) [S1].
*   **Output:** A compressed radiance field representation consisting of factor matrices/vectors, a weight matrix, and transformation matrices for composed objects [S1]. The output supports querying density $\sigma$ and color $c$ for any 3D coordinate and viewing direction [S1].

**Data Structures and Layout:**
The model represents a 3D scene as a 4D feature volume described by rank components and a weight matrix [S1]. The structure consists of:
1.  **Rank Weights Matrix ($W$):** A matrix storing weights for different feature channels [S1]. If the total rank is $R$, and the decomposition uses $R_{vec}$ vector components and $R_{mat}$ matrix components, the weight matrix maps these components to the output feature space (density and color) [S1].
2.  **Decomposed Rank Components:** A set of components that are either vector-based (CP decomposition) or matrix-based (triple plane variant) [S1].
    *   **Vector-based (CP):** Factor vectors $U^x, U^y, U^z$ for spatial dimensions [S1].
    *   **Matrix-based (Triple Plane):** Factor matrices $\mathcal{U}_{yz}, \mathcal{U}_{xz}, \mathcal{U}_{xy}$ representing planes in 3D space [S1].
    *   The ratio of vector- to matrix-based components is controllable to trade off between model size and performance [S1].
3.  **Transformation Matrices:** For each object in a composed scene, a $4 \times 4$ transformation matrix is recorded to control position and orientation [S1].

**Formulas:**
The volume rendering equation remains standard [S1]:
$$ \hat{C}(r) = \sum_i T_i \alpha_i c_i $$
where $T_i = \prod_{j<i} (1 - \alpha_i)$, $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, and $\delta_i = t_{i+1} - t_i$ [S1]. Here $\sigma_i$ is density, $c_i$ is color, and $t_i$ is the sample position along ray $r$ from origin $o$ with direction $d$ [S1].

The scene is modeled using a hybrid tensor decomposition [S1]. For a 3D tensor $T \in \mathbb{R}^{H \times W \times D}$, the Tucker decomposition is defined as [S1]:
$$ T_{i,j,k} = \sum_{p=1}^P \sum_{q=1}^Q \sum_{r=1}^R S_{p,q,r} U^x_{i,p} U^y_{j,q} U^z_{k,r} $$
where $S$ is the core tensor and $U^x, U^y, U^z$ are factor matrices [S1]. CCNeRF extends this by allowing a mix of CP (vector) and Tucker-like (matrix) components [S1].

**Querying a 3D Coordinate:**
To query a 3D coordinate $\mathbf{x}$:
1.  Project the coordinate to the decomposed vectors or matrices [S1]. For vector components, this involves interpolating along the 1D vectors [S1]. For matrix components, this involves interpolating on the 2D planes [S1].
2.  Perform weighted interpolation using the stored rank weights $W$ to combine the projected features into the final density and color values [S1].

**Training and Rank-Residual Learning:**
1.  **Rank-Residual Learning:** During training, a rank-residual learning strategy is employed to encourage lower ranks to preserve more important information of the whole scene [S1]. This ensures that when ranks are truncated later, the primary information is retained [S1].
2.  **Optimization:** The exact optimization objective and initialization procedure are not given in the sources.

**Compression (Rank Truncation):**
Model size is dynamically adjusted by rank truncation [S1].
1.  **Empirical Sort-and-Truncate:** After training, an empirical sort-and-truncate strategy is used to achieve near-optimal low-rank approximation at any targeted rank [S1].
2.  **Process:** The contributions of each rank component are sorted based on their importance (derived from the weights and core tensor) [S1]. The least important components are removed, reducing the number of components kept in the decomposition [S1].
3.  **Result:** This allows trade-off between model size and rendering quality without retraining [S1].

**Composition:**
Different models are composed by concatenating their rank components along the rank dimension [S1].
1.  **Concatenation:** If Model A has rank components $R_A$ and Model B has $R_B$, the composed model has rank components $R_A + R_B$ [S1].
2.  **Transformation:** Each object retains its transformation matrix [S1]. During rendering, the 3D coordinate is transformed by the object's matrix before querying the rank components [S1].
3.  **Compression of Composed Scenes:** The growth of storage cost in a composed scene can be mitigated by compressing (truncating) the less important objects [S1].

**Parameters:**
*   **Rank Truncation:** The number of components kept in the decomposition determines the model size and detail level [S1]. Lower ranks preserve primary information due to rank-residual learning [S1]. Typical values are not given in the sources.

**Pitfalls and Edge Cases:**
*   **Truncated HOSVD:** Standard truncated Higher-Order SVD (HOSVD) does not hold the optimal property of truncated SVD, but yields a quasi-optimal solution sufficient for practical use [S1].
*   **Precision:** The sort-and-truncate strategy relies on the rank-residual learning to ensure that truncation does not severely degrade quality [S1].
*   **Boundary Conditions:** The interpolation of vector and matrix components must handle boundary conditions correctly, typically using clamping or periodic extension depending on the implementation [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interpolate_1d(vec, coord):
    # Standard linear interpolation along a 1D vector [G]
    idx = min(max(int(coord * (len(vec) - 1)), 0), len(vec) - 1)
    return vec[idx]

def interpolate_2d(plane, coord_u, coord_v):
    # Standard bilinear interpolation on a 2D plane [G]
    h, w = plane.shape
    u_idx = min(max(int(coord_u * (w - 1)), 0), w - 1)
    v_idx = min(max(int(coord_v * (h - 1)), 0), h - 1)
    return plane[v_idx, u_idx]

def compute_component_importance(comp_type, data, weight):
    # Importance score derived from weight magnitude [G]
    return abs(weight)

def query_coordinate(x, y, z, W, components):
    """
    Query density and color at a 3D coordinate using CCNeRF decomposition.
    components: list of tuples (type, data)
      type: 'vec' or 'mat'
      data: for 'vec' -> (Ux, Uy, Uz)
            for 'mat' -> (Uyz, Uxz, Uxy)
    W: rank weights matrix mapping projected features to output channels
    """
    projected_features = []
    for comp_type, data in components:
        if comp_type == 'vec':
            Ux, Uy, Uz = data
            fx = interpolate_1d(Ux, x)
            fy = interpolate_1d(Uy, y)
            fz = interpolate_1d(Uz, z)
            projected_features.append(fx * fy * fz)
        elif comp_type == 'mat':
            Uyz, Uxz, Uxy = data
            f_yz = interpolate_2d(Uyz, y, z)
            f_xz = interpolate_2d(Uxz, x, z)
            f_xy = interpolate_2d(Uxy, x, y)
            projected_features.append(f_yz * f_xz * f_xy)
    return dot(W, projected_features)

def compress_model(components, W, target_rank):
    """
    Dynamically adjust model size via rank truncation.
    Returns truncated components and updated weight matrix.
    """
    scores = []
    for i, (comp_type, data) in enumerate(components):
        score = compute_component_importance(comp_type, data, W[i])
        scores.append((score, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    keep_indices = {idx for _, idx in scores[:target_rank]}
    truncated_components = [(components[i][0], components[i][1]) for i in keep_indices]
    truncated_W = W[list(keep_indices), :]
    return truncated_components, truncated_W
```

## Operating characteristics
*   **Time Complexity:** Querying is $O(R)$ where $R$ is the total rank (sum of vector and matrix ranks), as it involves projecting the coordinate to $R$ components and interpolating [S1]. Training time is not given in the sources.
*   **Memory Complexity:** Memory usage is proportional to the sum of the sizes of the factor matrices/vectors and the weight matrix [S1]. Compression dynamically adjusts model size by truncating the number of components kept in the decomposition [S1].
*   **Measured Performance:** CCNeRF achieves comparable rendering quality to state-of-the-art methods while enabling extra capabilities of compression and composition [S1].
*   **Strengths:** No neural networks for rendering, allowing arbitrary composition without retraining or compatibility constraints [S1]. Dynamic model size adjustment via rank truncation without retraining [S1].
*   **Limitations:** The quasi-optimal nature of truncated HOSVD may not yield the absolute best low-rank approximation [S1]. The method relies on the effectiveness of rank-residual learning to preserve information in lower ranks [S1].
*   **When to use:** When compression and composition of NeRF models are required, and when the scene exhibits low-rank structure [S1].

## Background
CCNeRF was introduced by Jiaxiang Tang, Xiaokang Chen, Jingbo Wang, and Gang Zeng from Peking University and Chinese University of Hong Kong in 2022 [S1]. It addresses the difficulty in manipulating NeRF models, such as compression and composition, which are restricted by shared renderer networks or suffer from large model sizes in existing methods [S1]. The method is motivated by the low-rank approximation property of the SVD algorithm and builds on tensor decomposition techniques used in other vision tasks [S1]. It contrasts with TensoRF, which uses MLPs that prevent compression/composition, by modeling the field only with tensor rank decomposition [S1].

## Sources
[S1] Compressible-Composable NeRF Via Rank-Residual Decomposition, https://doi.org/10.52202/068431-1076, fetched 2026-10-26

# Hierarchical Wavelet Transform on Omnitrees

Also called: Moment-conserving anisotropic compression, Omnitree, Omnitree Wavelet Compression, Wavelet compression on omnitrees

## Overview
Hierarchical Wavelet Transform on Omnitrees is a compression strategy that transforms nodal omnitree data into wavelet coefficients to enable lossless or lossy compression via pruning and tree restructuring (downsplit) [S1, unofficial]. It minimizes storage size for 3D volumetric data by exploiting anisotropic refinement, setting itself apart from isotropic siblings like [Wavelet-based Multiresolution Rendering](1588-wavelet-based-multiresolution-rendering.md) by operating entirely in the wavelet domain to enable coefficient pruning and tree restructuring [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A volumetric function $f$ represented on a grid of resolution level $l$ (subdividing the unit cube into $2^l$ voxels per dimension) or a continuous density distribution [S1, unofficial].
*   **Output:** A set of wavelet coefficients $\vec{w}$ and the omnitree structure, optionally coarsened based on a threshold $\epsilon$ [S1, unofficial].

**Data Structures**
The omnitree node $v$ contains:
*   `splitting_label` $\vec{b}(v)$: Indicates refinement direction [S1, unofficial].
*   `refined_dimensions` $\sigma(v)$: A set of dimensions along which the node is split [S1, unofficial].
*   `children`: $2^{|\sigma(v)|}$ child nodes. In the base case, children are leaves [S1, unofficial].
*   `nodal_coefficients`: Scaling values $w_{c, \emptyset}$ associated with the children's rectangles, ordered in Z-order [S1, unofficial].

**Algorithm Steps**
1.  **Initialization:**
    *   For **lossless** compression: Initialize a VDB BoolGrid with voxel size $2^{-l}$, call `prune()` to condense the hierarchy, and construct the omnitree [S1, unofficial].
    *   For **lossy** compression: Construct the omnitree from a zero-padded voxel grid representing the density distribution [S1, unofficial].
2.  **Gather Scaling Coefficients:** For each node $v$, gather the scaling coefficients of its children into a vector $\vec{s}^v = \{w_{c, \emptyset}\}$, ordered by Z-order [S1, unofficial].
3.  **Local Transformation (Decomposition):** Apply local transformations bottom-up from leaves to root [S1, unofficial]. Compute wavelet coefficients $\vec{w}^v$ for each node $v$ using the local transformation matrix $H_{|\sigma(v)|}$:
    $$ \vec{w}^v = H_{|\sigma(v)|} \cdot \vec{s}^v \quad (1) $$
    The root scaling coefficient holds the mean value of the function over $(0,1)^d$ [S1, unofficial]. All other information is encoded in wavelet coefficients at non-leaf nodes [S1, unofficial]. The function is represented as:
    $$ f = w_\theta^{\text{root}} + \sum_{v: \text{nonleaf}} \sum_{\emptyset \neq \tau \subset \sigma(v)} w_\tau^v \cdot \psi_\tau^v \quad (2) $$
    Here, $\psi_\tau^v$ are the basis functions, and $w_\tau^v$ are the detail coefficients measuring variation along dimensions in $\tau$ [S1, unofficial].
4.  **Compression (Coarsening and Downsplit):** Coarsening prunes detail coefficients $w_\tau^v$ where $|\tau| \ge 1$ if their magnitude is below threshold $\epsilon$ [S1, unofficial]. If a parent-of-leaves node $v$ is coarsened in dimensions $C \subseteq \sigma(v)$, prune all $w_\tau^v$ with $\tau \cap C \neq \emptyset$ [S1, unofficial]. Downsplit restructures the tree to expose new coarsening opportunities that multi-dimensional splits would otherwise hide by factoring multi-dimensional splits into cascades of lower-dimensional splits [S1, unofficial].
5.  **Reconstruction (Nodalization):** To recover nodal coefficients, apply the inverse transformation successively from larger to finer scales (root down to leaves) [S1, unofficial]. Use the nodalization matrix $R_{|\sigma(v)|}$, which is the inverse of $H_{|\sigma(v)|}$:
    $$ R_{|\sigma(v)|} H_{|\sigma(v)|} = I \quad (3) $$
    Reconstruct nodal coefficients $\vec{s}^v$ from $\vec{w}^v$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class OmnitreeNode:
    def __init__(self, is_leaf=False, scaling_value=0.0, refined_dimensions=None, children=None, detail_coeffs=None):
        self.is_leaf_flag = is_leaf
        self.scaling_value = scaling_value
        self.refined_dimensions = refined_dimensions or []
        self.children = children or []
        self.detail_coeffs = detail_coeffs or []
    def is_leaf(self):
        return self.is_leaf_flag

def compute_haar_matrix(k):
    """Computes the Haar transformation matrix H for k refined dimensions."""
    if k == 0:
        return np.array([[1.0]])
    H_1d = np.array([[1.0, 1.0], [1.0, -1.0]])
    H = H_1d
    for _ in range(1, k):
        H = np.kron(H, H_1d)
    return H / (2.0 ** k)

def decompose_omnitree(node):
    """
    Bottom-up wavelet decomposition.
    Returns the scaling coefficient for the parent level.
    """
    if node.is_leaf():
        return node.scaling_value

    # Gather scaling coefficients from children in Z-order
    s_v = np.array([decompose_omnitree(child) for child in node.children])

    k = len(node.refined_dimensions)
    H = compute_haar_matrix(k)
    w_v = H @ s_v

    # Store detail coefficients (all except the first scaling coefficient)
    node.detail_coeffs = w_v[1:]

    # Return the scaling coefficient for the parent level
    return w_v[0]

def reconstruct_omnitree(node, parent_scaling):
    """
    Top-down nodalization (reconstruction).
    """
    if node.is_leaf():
        node.scaling_value = parent_scaling
        return

    k = len(node.refined_dimensions)
    H = compute_haar_matrix(k)
    R = np.linalg.inv(H)

    # Combine parent scaling coefficient with node's detail coefficients
    w_v = np.concatenate(([parent_scaling], node.detail_coeffs))

    # Reconstruct scaling coefficients for children
    s_v_children = R @ w_v

    # Distribute to children in Z-order
    for i, child in enumerate(node.children):
        reconstruct_omnitree(child, s_v_children[i])
```

**Parameters**
*   **Threshold $\epsilon$**: Controls lossy compression tolerance. $\epsilon = 0$ for lossless. Typical range $10^{-6}$ to $1$ [S1, unofficial].
*   **Resolution level $l$**: Subdivides unit cube into $2^l$ voxels per dimension [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Coarse Resolution Sampling:** At coarse resolutions ($l=2,3$), midpoint sampling may miss object interiors, causing OpenVDB to store zero coefficients while omnitrees store one. This creates a discrepancy in storage counts for very coarse grids [S1, unofficial].
*   **Precision:** The transformation matrices involve powers of 2, which are exact in floating-point arithmetic, but accumulation errors may occur in deep trees if not handled carefully [G].

## Subtopics

### [Haar Wavelet Transform on Omnitrees](2286-haar-wavelet-transform-on-omnitrees.md)
This method transforms piecewise constant volume data stored in an omnitree structure from its nodal representation into a hierarchical wavelet coefficient representation using the tensor-product Haar basis. It enables lossless or lossy compression by allowing insignificant coefficients to be pruned or the tree to be restructured (downsplit) [Parent]. Unlike sibling methods that may use variable-length entropy coding, this approach maintains a fixed-length code structure suitable for fast random access [Child: Haar Wavelet Compression]. Choose this method when fast random access and fixed-length coding are prioritized over adaptive entropy coding.

### [Downsplit](3404-downsplit.md)
Downsplit is a tree restructuring operation in hierarchical wavelet-based volume compression that factors a multi-dimensional split into a cascade of lower-dimensional splits. It restructures an omnitree without modifying the set of leaf boxes, serving as the inverse to normalization. By moving parent refinements down to children, it exposes new coarsening opportunities that multi-dimensional splits would otherwise obscure, enabling more efficient pruning of wavelet coefficients. Choose this operation when multi-dimensional splits hide coarsening opportunities and additional compression is needed without changing leaf geometry.

### [Coarsening Compression](3537-coarsening-compression.md)
Coarsening compression is a lossy compression step that prunes small wavelet detail coefficients to reduce the number of leaf nodes in a hierarchical omnitree, while preserving the integral of the represented function. It differs from sibling methods like [Downsplit](3404-downsplit.md) by operating directly on coefficient magnitudes to merge nodes, whereas downsplit restructures the tree topology to expose new coarsening opportunities. Choose this method when aggressive lossy compression is required and mass conservation must be maintained.

## Operating characteristics
*   **Time Complexity:** The transform complexity is $O(2^d N)$, linear in the number of coefficients $N$, using data stacks [S1, unofficial].
*   **Memory Complexity:** Linear in the number of coefficients [S1, unofficial]. Omnitrees use significantly fewer coefficients than OpenVDB [S1, unofficial]. For $l > 3$, plain omnitrees use on average 8.75$\times$ fewer coefficients than OpenVDB [S1, unofficial]. Downsplit reduces this further by 2.28$\times$ to 3.96$\times$ [S1, unofficial].
*   **Measured Performance:** At $l=7$, the median storage size difference between OpenVDB and downsplit omnitree with blosc2 is 27.61$\times$ [S1, unofficial].
*   **Approximation Rate:** The approximation rate $r_a(7)$ for downsplit omnitrees is 0.51, undercutting the theoretical quadtree rate of 0.60 [S1, unofficial].
*   **Strengths:** Effective lossy compression with mass conservation; anisotropic refinement handles complex shapes efficiently [S1, unofficial].
*   **Limitations:** Performance degrades or becomes ambiguous at very coarse resolutions ($l=2,3$) due to sampling artifacts; requires careful handling of downsplit operations for optimal compression [S1, unofficial].
*   **When to Use:** When minimizing storage size for 3D volumetric data is critical, especially for anisotropic or complex geometries, and when lossless or high-fidelity lossy compression is required [S1, unofficial].
*   **When Not to Use:** For very coarse resolutions where sampling artifacts dominate, or when isotropic structures are sufficient and simpler implementation is preferred [S1, unofficial].

## Background
The method originates from the work on "Towards Fully Dynamic Omnitrees: Moment-Conserving Anisotropic Compression With Wavelets" [S1, unofficial]. It builds on the concept of omnitrees, which allow anisotropic refinement in volumetric data structures [S1, unofficial]. The integration of wavelet transforms enables efficient compression by separating the mean value (scaling coefficients) from the detail information (wavelet coefficients), allowing for effective pruning and tree restructuring [S1, unofficial].

## Sources
[S1] Towards Fully Dynamic Omnitrees: Moment-Conserving Anisotropic Compression With Wavelets, https://doi.org/10.48550/arxiv.2607.04881, fetched 2026-10-26 (unofficial)

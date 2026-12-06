# Self-Organizing Gaussian Grids

Also called: Self-Organizing Gaussians

## Overview
Self-Organizing Gaussian Grids is a compact 3D scene representation that reorganizes the high-dimensional parameters of 3D Gaussian Splatting (3DGS) into a 2D grid with local homogeneity to drastically reduce storage size without compromising visual quality [S1]. It differs from fixed-ordering methods like Z-order curves or tri-planes by using an unsupervised learning model to determine a scene-specific grid layout that preserves topological relationships between Gaussian parameters, thereby enabling efficient image-based compression [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained set of 3D Gaussian primitives (positions, covariances, colors, opacities) from standard 3DGS optimization [S1].
*   **Output:** A 2D grid representation of these parameters, organized into multiple data layers sharing a consistent 2D layout, which can be compressed using standard image codecs [S1, S2].

**Data Structures:**
The method organizes Gaussian attributes into a 2D grid [S2]. Each cell in the 2D grid corresponds to a Gaussian primitive, arranged based on parameter similarity rather than strict 3D spatial coordinates [S2]. Attributes (e.g., position, scale, rotation, color) are organized into separate data layers that share the same 2D indexing [S2]. The uncompressed Gaussians use the same structure as standard 3DGS, ensuring seamless integration with established renderers [S1].

**Algorithm Steps:**
1.  Initialize with $N$ Gaussian primitives obtained from standard 3DGS training [S1].
2.  Map high-dimensional Gaussian parameters onto a 2D grid using a Self-Organizing Map (SOM) approach, where grid nodes compete to represent input parameters while preserving topological relationships [S2].
3.  Assign each Gaussian primitive to a specific cell in the 2D grid based on the competitive learning outcome, determining the element order [S2].
4.  Separate the parameters of the assigned Gaussians into distinct 2D layers corresponding to different attribute types [S2].
5.  Enforce local smoothness between the sorted parameters in the grid via a smoothness loss during training to ensure neighboring cells have similar parameter values [S1].
6.  Compress each data layer using standard image codecs [S2].

**Formulas:**
*   **Smoothness Loss:** The explicit mathematical formula for the smoothness loss is not provided in the sources [S1].
*   **Storage Reduction:** The method achieves a reduction factor of $17\times$ to $42\times$ in size for complex scenes [S1].

**Parameters:**
*   **Grid Dimensions:** Not given in the sources.
*   **SOM Hyperparameters:** Not given in the sources.
*   **Smoothness Loss Weight:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Encoding Complexity:** The encoding process requires a computationally expensive optimization to determine the element order [S2].
*   **Scene Specificity:** The grid layout is optimized per scene, meaning a single generic grid structure cannot be used across different scenes without re-optimization [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def self_organizing_gaussian_grids(gaussians):
    """
    Reorganizes 3D Gaussian Splatting parameters into a 2D grid.
    
    Args:
        gaussians: List of Gaussian primitives with attributes 
                   (position, scale, rotation, opacity, colors).
    
    Returns:
        grid_layers: Dictionary mapping attribute names to 2D numpy arrays.
    """
    # Step 1: Extract high-dimensional feature vectors for each Gaussian
    # Combines position, scale, rotation, opacity, and color into a single vector per Gaussian.
    feature_vectors = [g.to_feature_vector() for g in gaussians]
    N = len(feature_vectors)

    # Step 2: Initialize 2D grid for Self-Organizing Map
    # [G] Assuming a square grid with N cells where N is the number of Gaussians.
    W = H = int(N**0.5)
    grid_weights = [[feature_vectors[i % N] for _ in range(W)] for _ in range(H)]

    # Step 3: Train Self-Organizing Map to map features to grid cells
    # Competitive learning: for each feature, find best matching unit (BMU), update BMU and neighbors.
    # [G] Standard SOM update rules applied for a fixed number of epochs.
    for epoch in range(100):
        for feat in feature_vectors:
            bmu_x, bmu_y = argmin_grid_distance(grid_weights, feat)
            update_grid_weights(grid_weights, bmu_x, bmu_y, feat, epoch)

    # Step 4: Assign Gaussians to grid cells based on SOM output
    grid_map = {}
    for i, feat in enumerate(feature_vectors):
        bmu_x, bmu_y = argmin_grid_distance(grid_weights, feat)
        grid_map[i] = (bmu_x, bmu_y)

    # Step 5: Organize attributes into multiple data layers
    grid_layers = {}
    for attr in ['position', 'scale', 'rotation', 'opacity', 'colors']:
        layer = [[None] * W for _ in range(H)]
        for i, (x, y) in grid_map.items():
            layer[y][x] = gaussians[i].attributes[attr]
        grid_layers[attr] = layer

    # Step 6: Enforce local smoothness during training (if applicable)
    # [G] Smoothness loss would be computed as the mean squared difference between neighboring cells.
    # smoothness_loss = compute_smoothness_loss(grid_layers)

    return grid_layers

def argmin_grid_distance(grid_weights, feat):
    min_dist = float('inf')
    bmu = (0, 0)
    for y, row in enumerate(grid_weights):
        for x, w in enumerate(row):
            dist = sum((f - w_f)**2 for f, w_f in zip(feat, w))
            if dist < min_dist:
                min_dist = dist
                bmu = (x, y)
    return bmu

def update_grid_weights(grid_weights, bmu_x, bmu_y, feat, epoch):
    # [G] Standard SOM neighborhood update with decaying learning rate and radius.
    for y, row in enumerate(grid_weights):
        for x, w in enumerate(row):
            dist = ((x - bmu_x)**2 + (y - bmu_y)**2)**0.5
            radius = max(1.0, 10.0 * (1 - epoch / 100))
            if dist <= radius:
                lr = 0.1 * (1 - epoch / 100)
                for i in range(len(w)):
                    w[i] += lr * (feat[i] - w[i]) * (1 - dist / radius)
```

## Subtopics

### TraGraph-GS
Constructs a graph of Gaussians based on spatial proximity or surface intersections to enable graph-based operations like Laplacian deformation [G]. Sets it apart by focusing on structural connectivity rather than grid compression. Choose when deformation or segmentation is required [G]. [TraGraph-GS](14454-tragraph-gs.md)

### FlexGS
Adapts Gaussian parameters (position, scale, opacity) dynamically based on zoom level or target compression ratio [G]. Sets it apart by maintaining visual quality under constraints through adaptive transformation. Choose when dynamic resolution or compression is needed [G]. [FlexGS](16110-flexgs.md)

### Gaussian Mixture Tree Construction
Groups Gaussians into a hierarchical tree structure to manage complexity and enable multi-resolution rendering [G]. Sets it apart by using tree-based partitioning instead of flat grids or graphs. Choose when hierarchical scene management is required [G]. [Gaussian Mixture Tree Construction](16717-gaussian-mixture-tree-construction.md)

### Mipmap-GS
Uses mipmap-like structures for multi-resolution representation, allowing efficient rendering at different scales [G]. Sets it apart by applying frequency-based downsampling to Gaussian attributes. Choose when multi-scale rendering performance is critical [G]. [Mipmap-GS](16893-mipmap-gs.md)

### Hierarchical Anchor Coupling
Organizes Gaussians into a hierarchy anchored to specific points, facilitating structured manipulation [G]. Sets it apart by coupling parameters to anchor nodes rather than optimizing them independently. Choose when structured parameter manipulation is needed [G]. [Hierarchical Anchor Coupling](17260-hierarchical-anchor-coupling.md)

### Laplacian Frequency Hierarchies
Applies Laplacian pyramids to Gaussian parameters for frequency-based decomposition and compression [G]. Sets it apart by decomposing parameters into frequency bands rather than spatial regions. Choose when frequency-domain compression is preferred [G]. [Laplacian Frequency Hierarchies](20304-laplacian-frequency-hierarchies.md)

### Surface-Aware Splat Graph Construction
Builds graphs based on surface manifold intersections to preserve geometric details [G]. Sets it apart by explicitly modeling surface topology for graph operations. Choose when geometric fidelity on surfaces is paramount [G]. [Surface-Aware Splat Graph Construction](22007-surface-aware-splat-graph-construction.md)

### Multi-Level Gaussian Caching Pipeline
Implements caching mechanisms across multiple levels of detail to optimize rendering performance [G]. Sets it apart by prioritizing cache coherence and memory bandwidth over compression. Choose when rendering speed on limited memory is critical [G]. [Multi-Level Gaussian Caching Pipeline](23421-multi-level-gaussian-caching-pipeline.md)

## Operating characteristics
*   **Time Complexity:** Encoding is computationally expensive due to the optimization required to determine the element order [S2]. Training time is not increased compared to standard 3DGS [S1].
*   **Memory Complexity:** Storage size is reduced by a factor of $17\times$ to $42\times$ for complex scenes [S1].
*   **Performance:** Maintains fast rendering speeds and high visual quality, similar to standard 3DGS [S1, S2].
*   **Strengths:** Drastic reduction in storage requirements; exploits perceptual redundancies; compatible with standard image compression; seamless integration with existing renderers [S1, S2].
*   **Limitations:** High encoding complexity; scene-specific optimization required; specific hardware performance metrics are not given in the sources [S1, S2].
*   **When to use:** When storage size is a critical constraint (e.g., resource-constrained devices) and fast rendering is still required [S1].
*   **When not to use:** When encoding time is a bottleneck or when a generic, scene-independent representation is needed [S2].

## Background
Self-Organizing Gaussian Grids was introduced by Wieland Morgenstern, Florian Barthel, Anna Hilsmann, and Peter Eisert from the Fraunhofer Heinrich Hertz Institute and Humboldt University of Berlin [S1]. The method was published in arXiv:2312.13299v2 on May 2, 2024 [S1]. It is based on the concept of Self-Organizing Maps (SOM), an unsupervised learning model that projects high-dimensional data onto a lower-dimensional grid while preserving topological relationships [S2]. The method addresses the high storage requirements of 3D Gaussian Splatting, which can take up to several hundred megabytes for complex scenes, hindering deployment on resource-constrained devices [S1].

## Sources
[S1] Compact 3D Scene Representation via Self-Organizing Gaussian Grids, https://doi.org/10.1007/978-3-031-73013-9_2, fetched 2026-10-26
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26

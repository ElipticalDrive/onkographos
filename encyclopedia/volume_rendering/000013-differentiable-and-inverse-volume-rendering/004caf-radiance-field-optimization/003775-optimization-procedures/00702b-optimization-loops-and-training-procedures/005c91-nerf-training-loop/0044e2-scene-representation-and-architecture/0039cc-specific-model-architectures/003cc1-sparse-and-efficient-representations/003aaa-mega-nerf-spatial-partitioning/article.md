# Mega-NeRF Spatial Partitioning

Also called: Cell-based NeRF, Spatial Data Parallelism

## Overview
Mega-NeRF decomposes a large-scale scene into spatial cells, each with a centroid and an associated independent MLP submodule, to enable parallel training and reduce memory usage [S1]. It differs from its siblings by explicitly partitioning the training data (pixels/rays) per cell based on visibility and using a fixed 2D grid for centroid initialization, whereas [AdaNeRF](6195-adanerf.md) adapts density dynamically and [KiloNeRF](8942-kilonerf.md) uses a hash-based sparse grid without explicit spatial centroids for data pruning [S1].

## How it works
**Inputs:** A set of calibrated training images with poses; scene bounds.
**Outputs:** A set of centroids $\mathcal{N}$ and corresponding MLP weight submodules $\{f^n\}_{n \in \mathcal{N}}$; appearance embeddings $\{l^{(a)}\}$ for each image $a$.

**Data Structures:**
*   **Centroids:** A set $\mathcal{N} = \{n_1, n_2, \dots, n_N\}$ where each $n \in \mathbb{R}^3$ represents the center of a spatial cell.
*   **Submodules:** Each $f^n$ is a Multi-Layer Perceptron (MLP) with fully connected layers, identical in architecture to the base NeRF MLP but with independent weights [S1].
*   **Appearance Embeddings:** A vector $l^{(a)}$ for each training image $a$ to account for lighting variations [S1].
*   **Trainsets:** Each submodule $f^n$ maintains a specific subset of training pixels/rays assigned to it.

**Steps:**

1.  **Centroid Selection:**
    Tessellate the scene into a top-down 2D grid. Fix the height ($z$-coordinate) of all centroids to a single value, as altitude variance is small relative to latitude/longitude differences in the target scenes [S1].

2.  **Initialization:**
    Initialize the scene cells with centroids $\mathcal{N}$ and corresponding MLP weights $f^n$. Associate an appearance embedding vector $l^{(a)}$ for each input image $a$ [S1].

3.  **Visibility Partitioning (Data Assignment):**
    For each training image, sample points along camera rays. Assign a pixel to the trainset of a spatial cell only if the ray intersects that cell [S1].
    *   *Overlap:* Apply an overlap factor between cells (typically 15%) to minimize visual artifacts near boundaries [S1].
    *   *Effect:* This reduces the submodule trainset size by approximately 10x compared to the initial aggregate trainset [S1].

4.  **Spatial Data Pruning (Optional Post-Processing):**
    After coarse training, prune pixels/rays from cells if they are occluded by geometry inferred by other cells (e.g., if cell $F$ infers a wall, prune pixels from cells $A$ and $B$ that are behind it) [S1].
    *   *Effect:* Further reduces trainset sizes by a factor of 2x [S1].

5.  **Rendering Query:**
    For a query point $\mathbf{x}$, direction $\mathbf{d}$, and appearance embedding $l^{(a)}$, identify the closest centroid $\mathbf{n}$:
    $$ \mathbf{n} = \argmin_{n \in \mathcal{N}} \lVert n - \mathbf{x} \rVert^2 $$
    Predict opacity $\sigma$ and color $\mathbf{c}$ using the closest submodule:
    $$ f^{\mathbf{n}}(\mathbf{x}) = \sigma $$
    $$ f^{\mathbf{n}}(\mathbf{x}, \mathbf{d}, l^{(a)}) = \mathbf{c} $$
    [S1]

6.  **Foreground/Background Decomposition:**
    Subdivide the scene into a foreground volume (enclosing all camera poses) and a background volume. Model both with separate Mega-NeRF instances [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def initialize_mega_nerf(images, scene_bounds):
    """
    Initialize Mega-NeRF structure.
    images: list of dicts with 'pose', 'image_data', 'id'
    scene_bounds: (min_x, min_y, min_z, max_x, max_y, max_z)
    """
    # Step 1: Centroid Selection
    # Tessellate into 2D grid, fix height
    # Assuming a grid of N x N cells in XY plane
    N = 100 # Example grid size
    min_x, min_y, _, max_x, max_y, _ = scene_bounds
    
    # Calculate cell size
    dx = (max_x - min_x) / N
    dy = (max_y - min_y) / N
    
    # Fix height to a single value (e.g., ground level or average camera height)
    # [G] In practice, this is often derived from camera poses or scene geometry
    fixed_z = (scene_bounds[2] + scene_bounds[5]) / 2 
    
    centroids = []
    for i in range(N):
        for j in range(N):
            cx = min_x + i * dx + dx / 2
            cy = min_y + j * dy + dy / 2
            centroids.append(np.array([cx, cy, fixed_z]))
            
    centroids = np.array(centroids)
    
    # Initialize MLP weights for each centroid
    # [G] Standard NeRF MLP initialization (e.g., He initialization)
    num_submodules = len(centroids)
    submodules = [init_mlp_weights() for _ in range(num_submodules)]
    
    # Initialize appearance embeddings
    appearance_embeddings = {img['id']: np.random.randn(256) for img in images}
    
    return centroids, submodules, appearance_embeddings

def assign_pixels_to_cells(images, centroids, overlap_factor=0.15):
    """
    Assign training pixels to cells based on ray intersection.
    """
    cell_trainsets = {i: [] for i in range(len(centroids))}
    
    for img in images:
        # Sample rays for each pixel in the image
        rays = sample_rays(img['pose'], img['image_data'].shape)
        
        for pixel_idx, ray in enumerate(rays):
            # Determine which cells the ray intersects
            # [G] Simple AABB intersection check for each cell
            # Cells are defined by their centroid and grid extent
            intersecting_cells = get_intersecting_cells(ray, centroids, overlap_factor)
            
            for cell_idx in intersecting_cells:
                cell_trainsets[cell_idx].append({
                    'image_id': img['id'],
                    'pixel_idx': pixel_idx,
                    'ray': ray
                })
                
    return cell_trainsets

def render_mega_nerf(query_point, direction, appearance_id, centroids, submodules, appearance_embeddings):
    """
    Render a single point using the closest submodule.
    """
    # Find closest centroid
    # [G] Use KDTree or brute force for small N
    distances = np.linalg.norm(centroids - query_point, axis=1)
    closest_idx = np.argmin(distances)
    
    submodule = submodules[closest_idx]
    appearance_emb = appearance_embeddings[appearance_id]
    
    # Predict opacity
    sigma = submodule.forward_opacity(query_point)
    
    # Predict color
    color = submodule.forward_color(query_point, direction, appearance_emb)
    
    return sigma, color

def prune_data(cell_trainsets, submodules, threshold=0.5):
    """
    Spatial data pruning: remove occluded pixels.
    """
    # [G] Requires rendering a coarse depth map or opacity volume
    # For each cell, check if the ray is occluded by geometry from other cells
    pruned_trainsets = {}
    
    for cell_idx, trainset in cell_trainsets.items():
        pruned = []
        for entry in trainset:
            ray = entry['ray']
            # Check if ray is occluded by other submodules
            # [G] This is a simplified check; real implementation uses accumulated opacity
            is_occluded = check_occlusion(ray, submodules, exclude_cell=cell_idx)
            
            if not is_occluded:
                pruned.append(entry)
        pruned_trainsets[cell_idx] = pruned
        
    return pruned_trainsets
```

## Subtopics

### Scene Partitioning for Larger Scenes
Addresses model capacity limits in very large scenes by partitioning the environment into a grid of smaller regions and training a separate Neural Irradiance Volume (NIV) or NeRF variant per region [S2]. It distributes representational capacity to retain accuracy as scene size increases, balancing traditional spatial subdivision with neural network capacity allocation [S2]. It may integrate level-of-detail techniques to allocate capacity adaptively or select a lower-frequency model based on camera position [S2]. A key pitfall is that scaling NIV to larger scenes eventually hits model capacity limits, causing increased reconstruction error if not properly managed [S2].

## Operating characteristics
*   **Time Complexity:** Training is parallelized across cells, reducing wall-clock time for large scenes [S1]. Inference requires finding the closest centroid, which can be optimized with spatial indexing (e.g., KD-tree) [S1].
*   **Memory Complexity:** Memory usage is distributed across submodules. Each submodule only stores weights for its local region, reducing peak memory compared to a single global NeRF [S1].
*   **Performance:** Visibility partitioning reduces the submodule trainset size by 10x compared to the initial aggregate trainset [S1]. Additional spatial data pruning reduces trainset sizes by a further factor of 2x [S1].
*   **Strengths:** Scalable to large-scale scenes (e.g., city blocks); reduces training time and memory; handles lighting variations via appearance embeddings [S1].
*   **Limitations:** Fixed 2D grid may not adapt well to scenes with significant vertical variation; requires careful handling of cell boundaries (mitigated by overlap) [S1]. Scaling to extremely large scenes may hit model capacity limits if not combined with LOD techniques [S2].

## Background
Mega-NeRF was introduced in 2022 by [S1] to address the scalability of NeRF for large-scale virtual fly-throughs. It builds on the NeRF architecture [24] and NeRF in the Wild [21], extending them with spatial partitioning and appearance embeddings. The method was designed to handle scenes where a single NeRF model is too large to train or render efficiently.

## Sources
[S1] Mega-NeRF: Scalable Construction of Large-Scale NeRFs for Virtual Fly-Throughs, https://doi.org/10.1109/cvpr52688.2022.01258, fetched 2026-10-26
[S2] Real-time Rendering with a Neural Irradiance Volume, https://doi.org/10.48550/arxiv.2602.12949, fetched 2026-10-26

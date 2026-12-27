# Semantic-Aware Data Grouping (PG-SAG)
Also called: LSA-based segmentation and grouping, PG-SAG grouping

## Overview
Semantic-Aware Data Grouping (PG-SAG) is a pipeline that partitions large-scale 3D scenes into sub-groups based on semantic segmentation of specific objects (e.g., buildings) and geographic proximity, enabling parallel optimization of those regions [S1].

## How it works
**Inputs:**
*   Set of input images $I_{set} = \{Image_1, ..., Image_N\}$ [S1].
*   Sparse point cloud from Structure-from-Motion (SfM), denoted as points $p_i$ [S1].
*   Pre-trained Large-Segment-Anything (LSA) model [S1].
*   Pre-trained Segment Anything Model 2 (SAM2) [S1].
*   Pre-trained 3D Gaussian Splatting model for point extension [S1].
*   Text prompt $p_{building}$ (e.g., "buildings") [S1].

**Outputs:**
*   Refined building masks $R_{BM}$ for each image [S1].
*   A set of disjoint sub-groups, where each group contains a subset of sparse points, a subset of images, and refined masks for those images [S1].
*   Non-building areas partitioned into geographic blocks [S1].

**Data Structures:**
*   **Mask:** Binary image of size $H \times W$, where $H, W$ are image dimensions [G].
*   **Point:** 3D coordinate $(x, y, z)$ with an associated identifier [G].
*   **Group:** A tuple $(P_{sub}, I_{sub}, M_{sub})$ where $P_{sub}$ is a list of points, $I_{sub}$ is a list of image indices, and $M_{sub}$ is a list of refined masks [G].

**Parameters:**
*   $t$: Threshold for initial LSA segmentation. A small value is chosen to ensure the mask includes all regions potentially associated with buildings [S1].
*   $\tau$: Tolerance threshold for the Unreliability Score (US). Selected empirically based on the degree of image overlapping information [S1].
*   DBSCAN parameters ($\epsilon, min\_points$): Not given in the sources.

**Steps:**

1.  **Initial Coarse Segmentation:**
    Apply the LSA model to each image $Image_j$ using the text prompt $p_{building}$ and threshold $t$ to generate initial building masks $M_{building, j}$ [S1]:
    $$ M_{building, j} = \text{LSA}(Image_j, p_{building}, t) $$
    [S1]

2.  **Identify Potential Building Points:**
    Re-project each SfM sparse point $p_i$ to all $N$ images. Identify potential building points $p_p$ by counting how many images contain the projected point within its initial mask [S1]:
    $$ p_p = \{ p_i \mid \sum_{j=1}^N \mathbb{I}(p_i \in M_{building, j}) > 0 \} $$
    where $\mathbb{I}(\cdot)$ is the indicator function returning 1 if the condition is true, and 0 otherwise [S1].

3.  **Calculate Unreliability Score (US):**
    For each potential building point $p_p$, calculate the US, which counts the number of times the point appears in an image but falls outside the initial mask [S1]:
    $$ US(p_p) = \sum_{j=1}^N \mathbb{I}(p_p \in Image_j \setminus M_{building, j}) $$
    where $Image_j \setminus M_{building, j}$ represents the region of image $j$ excluding the mask [S1].

4.  **Filter Reliable Points:**
    Select reliable building points $p_r$ from $p_p$ where the US is below the tolerance threshold $\tau$ [S1]:
    $$ p_r = \{ p_p \mid US(p_p) < \tau \} $$
    [S1]

5.  **Refine Masks using SAM2:**
    Project the reliable building points $p_r$ (or pre-trained Gaussian points derived from them) as point-based queries into the SAM2 model. Generate refined building masks $R_{BM}$ with accurate boundaries for each image [S1].

6.  **Grouping via DBSCAN:**
    Apply the DBSCAN algorithm to the reliable building points $p_r$ based on geographic proximity (3D Euclidean distance) to cluster them into sub-groups [S1]. Each cluster forms a sub-group containing the corresponding sparse points, the images that view these points, and the refined masks $R_{BM}$ for those images [S1]. Non-building points/areas are partitioned into geographic blocks using a similar geographic partitioning strategy [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def semantic_aware_data_grouping(images, sparse_points, camera_matrices, prompt, t, tau):
    """
    Implements the PG-SAG semantic-aware grouping pipeline.
    
    Args:
        images: List of HxWx3 numpy arrays.
        sparse_points: Nx3 numpy array of 3D coordinates.
        camera_matrices: List of N 3x4 projection matrices.
        prompt: Text prompt for segmentation (e.g., "buildings").
        t: Threshold for LSA.
        tau: Tolerance threshold for Unreliability Score.
        
    Returns:
        groups: List of sub-group dictionaries.
        non_building_blocks: List of geographic blocks for non-building points.
    """
    N = len(images)
    M_building = []
    
    # Step 1: Initial Coarse Segmentation [S1]
    for j in range(N):
        mask = lsa_segment(images[j], prompt, t)
        M_building.append(mask)
        
    # Step 2: Identify Potential Building Points [S1]
    potential_indices = []
    for i in range(len(sparse_points)):
        count = 0
        for j in range(N):
            proj = project_point(sparse_points[i], camera_matrices[j])
            if proj is not None and is_in_mask(proj, M_building[j]):
                count += 1
        if count > 0:
            potential_indices.append(i)
            
    # Step 3 & 4: Calculate US and Filter Reliable Points [S1]
    reliable_indices = []
    for i in potential_indices:
        us = 0
        for j in range(N):
            proj = project_point(sparse_points[i], camera_matrices[j])
            if proj is not None and not is_in_mask(proj, M_building[j]):
                us += 1
        if us < tau:
            reliable_indices.append(i)
            
    # Step 5: Refine Masks using SAM2 [S1]
    refined_masks = []
    for j in range(N):
        queries = []
        for i in reliable_indices:
            proj = project_point(sparse_points[i], camera_matrices[j])
            if proj is not None:
                queries.append(proj)
        r_mask = sam2_refine(images[j], queries)
        refined_masks.append(r_mask)
        
    # Step 6: Grouping via DBSCAN [S1]
    reliable_points = sparse_points[reliable_indices]
    labels = dbscan_cluster(reliable_points) # Not given in the sources.
    groups = []
    non_building_points = []
    
    for label in set(labels):
        if label == -1:
            non_building_points.append(reliable_points[labels == label])
            continue
        group_points = reliable_points[labels == label]
        group_img_indices = set()
        group_masks = []
        for p in group_points:
            for j in range(N):
                if project_point(p, camera_matrices[j]) is not None:
                    group_img_indices.add(j)
        for j in group_img_indices:
            group_masks.append(refined_masks[j])
        groups.append({'points': group_points, 'image_indices': list(group_img_indices), 'masks': group_masks})
        
    non_building_blocks = partition_geographic(non_building_points) # Not given in the sources.
    return groups, non_building_blocks

def lsa_segment(image, prompt, t):
    """Calls pre-trained LSA model with prompt and threshold t [S1]."""
    # Not given in the sources.
    pass

def project_point(point, cam_mat):
    """Projects 3D point to 2D image coordinates using pinhole camera model [G]."""
    h, w = point.shape[0]
    if h != 3:
        return None
    proj = cam_mat @ np.append(point, 1.0)
    if proj[2] <= 0:
        return None
    x, y = proj[0] / proj[2], proj[1] / proj[2]
    return (x, y)

def is_in_mask(proj, mask):
    """Checks if 2D projection lies within binary mask bounds and is foreground [G]."""
    h, w = mask.shape
    x, y = int(round(proj[0])), int(round(proj[1]))
    return 0 <= x < w and 0 <= y < h and mask[y, x] > 0

def sam2_refine(image, queries):
    """Calls pre-trained SAM2 model with point queries to generate refined mask [S1]."""
    # Not given in the sources.
    pass

def dbscan_cluster(points):
    """Performs standard DBSCAN clustering on 3D points [G]."""
    # Not given in the sources.
    pass

def partition_geographic(points):
    """Partitions points into geographic blocks [S1]."""
    # Not given in the sources.
    pass
```

**Edge Cases and Pitfalls:**
*   **Precision:** The threshold $t$ must be small to avoid missing building parts, but too small may increase noise [S1]. The tolerance $\tau$ is empirical and depends on image overlap; insufficient overlap may lead to incorrect filtering [S1].
*   **Boundaries:** SAM2 refinement relies on accurate point queries [S1]. If reliable points are sparse or incorrectly identified, mask boundaries may be inaccurate [S1].
*   **Degenerate Input:** If no points are identified as reliable (e.g., due to poor overlap or incorrect prompt), the grouping step may fail or produce empty groups [G].

## Operating characteristics
*   **Time Complexity:** Dominated by the LSA segmentation for all images, the multi-view voting filter (projections and checks for all points), and the DBSCAN clustering [G]. SAM2 refinement is performed per image based on reliable points [S1].
*   **Memory Complexity:** Requires storing masks for all images, the sparse point cloud, and the refined masks [G].
*   **Strengths:** Enables parallel optimization of large-scale scenes by partitioning them into manageable, semantically coherent sub-groups [S1]. Improves segmentation accuracy for buildings compared to coarse LSA masks [S1].
*   **Limitations:** Relies on the quality of the initial LSA segmentation and the SfM point cloud [S1]. Performance depends on the empirical selection of $\tau$ and $t$ [S1].
*   **When to use:** Large-scale urban reconstruction where computational resources are limited and fine-grained building meshes are required [S1].
*   **When not to use:** Scenes with minimal building content or where semantic segmentation is not relevant [G].

## Background
PG-SAG was introduced in the paper "PG-SAG: Parallel Gaussian Splatting for Fine-Grained Large-Scale Urban Buildings Reconstruction via Semantic-Aware Grouping" [S1]. It addresses the challenges of limited computational resources and the need for fine-grained building surface mesh generation in large-scale urban scenes [S1]. The method leverages 3D Gaussian Splatting and integrates semantic segmentation (LSA, SAM2) with geographic clustering (DBSCAN) to enable parallel optimization [S1].

## Sources
[S1] PG-SAG: Parallel Gaussian Splatting for Fine-Grained Large-Scale Urban Buildings Reconstruction via Semantic-Aware Grouping, https://doi.org/10.1007/s41064-025-00343-0, fetched 2026-10-29

# Smooth Visual Hull Reconstruction
## Overview
Smooth Visual Hull Reconstruction voxelizes a 3D surface by defining it as the isosurface of a continuous scalar field constructed from the product of filtered 2D silhouette images from multiple camera views [S1]. Unlike discrete methods such as [Visual Hull Construction](20619-visual-hull-construction.md) which rely on binary octree subdivision, this method produces a smooth implicit surface where the gradient of the product field provides a continuous normal field [S1].
## How it works
**Inputs:**
- $n$: Number of camera views [S1].
- $\mathcal{I}_i: \mathbb{R}^2 \rightarrow [0, 1]$: Filtered silhouette image for camera $i$ [S1].
- $C_i: \mathbb{R}^3 \rightarrow \mathbb{R}^2$: Projective transform from NVC space to image space for camera $i$ [S1].
- $\mathcal{R}$: Region of Interest (ROI) in NVC space to be voxelized [G].

**Outputs:**
- A voxel grid representing the volume, where the surface is defined by the isosurface $\mathcal{S}(\mathbf{p}) = 0.5$ [S1].

**Data Structures:**
- **Silhouette Textures:** Each $\mathcal{I}_i$ is stored as a 2D texture (e.g., a 2D texture array on the GPU) [S1]. Values are floats in $[0, 1]$, with foreground pixels assigned 0 and background pixels assigned 1 [S1].
- **NVC Space:** The 3D coordinate system in which the voxel grid is defined [S1]. Points $\mathbf{p}$ are sampled within the ROI [G].

**Steps:**
1. **Silhouette Acquisition:** For each camera $i$, segment the foreground and background from the input image [S1]. Assign value 0 to foreground pixels and 1 to background pixels [S1].
2. **Filtering:** Apply a filter to the binary silhouette images to create smooth transitions at the boundaries, resulting in the continuous functions $\mathcal{I}_i$ [S1].
3. **Voxelization via Rasterization:**
   - For each voxel center $\mathbf{p}$ in the ROI (or during a rasterization pass where pixel shaders evaluate the function):
     - Initialize the scalar value $S = 1.0$.
     - For each camera $i$ from $1$ to $n$:
       - Compute the 2D image coordinates $\mathbf{u}_i = C_i(\mathbf{p})$ [S1].
       - Sample the filtered silhouette texture $\mathcal{I}_i$ at $\mathbf{u}_i$ using bilinear (or appropriate) filtering [S1].
       - Update $S = S \times \mathcal{I}_i(\mathbf{u}_i)$ [S1].
     - The resulting scalar field value is $\mathcal{S}(\mathbf{p}) = S$ [S1].
4. **Surface Extraction:** The implicit surface is defined by the isosurface $\mathcal{S}(\mathbf{p}) = 0.5$ [S1]. The gradient $\nabla \mathcal{S}(\mathbf{p})$ is normal to this surface [S1].

**Formula:**
The scalar field $\mathcal{S}(\mathbf{p})$ at a point $\mathbf{p}$ in NVC space is defined as:
$$ \mathcal{S}(\mathbf{p}) = \prod_{i=1}^{n} \mathcal{I}_i(C_i(\mathbf{p})) $$
The surface is the set of points $\mathbf{p}$ such that:
$$ \mathcal{S}(\mathbf{p}) = \frac{1}{2} $$
[S1]

**Parameters:**
- **Isosurface Value:** Fixed at $0.5$ [S1].
- **Filtering:** The specific filter used to generate $\mathcal{I}_i$ is not explicitly named in the provided text, but "filtered silhouette images" are required to ensure $\nabla \mathcal{S}$ is smooth [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The product of many values in $[0, 1]$ can underflow to zero if any silhouette value is exactly 0 (inside the object) or if the product becomes extremely small due to many cameras [G]. The isosurface at $0.5$ effectively captures the boundary where the product transitions from 0 to non-zero [G].
- **Boundaries:** Points outside all silhouettes will have $\mathcal{S}(\mathbf{p}) = 1$ [G]. Points inside any silhouette will have $\mathcal{S}(\mathbf{p}) = 0$ [G]. The transition occurs at the filtered edges [G].
- **Degenerate Input:** If a camera view has no foreground (all 1s), it does not constrain the volume [G]. If a camera view has no background (all 0s), the entire volume evaluates to 0 [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_visual_hull_voxelization(roi_points, cameras, silhouette_textures):
    """
    Voxelize the smooth visual hull by evaluating the product of filtered silhouettes.
    
    Args:
        roi_points: List of 3D points (x, y, z) in NVC space.
        cameras: List of camera objects, each with a method project(p) -> (u, v).
        silhouette_textures: List of 2D texture objects, each with a method sample(u, v) -> float.
        
    Returns:
        List of scalar values S(p) for each point in roi_points.
    """
    results = []
    for p in roi_points:
        S = 1.0
        for i, camera in enumerate(cameras):
            # Project 3D point to 2D image coordinates
            u, v = camera.project(p)
            
            # Sample the filtered silhouette image
            v_i = silhouette_textures[i].sample(u, v)
            
            # Multiply into the product
            S = S * v_i
            
            # Optimization: if S becomes 0, it will stay 0
            if S == 0.0:
                break
                
        results.append(S)
    return results
```
## Subtopics

### [Visual Hull Construction](20619-visual-hull-construction.md)
Generates a 3D representation by intersecting 3D cones from 2D silhouettes using discrete octree subdivision. Choose this when a binary, hierarchical representation is sufficient and smooth normals are not required.

### [Probabilistic Visual Hull (PVH) Reconstruction](21145-probabilistic-visual-hull-pvh-reconstruction.md)
Aggregates soft foreground mattes into a continuous probability field, robust for wide-baseline captures. Choose this when handling inconsistent silhouettes or as a low-fidelity input for neural refinement.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method is described in the context of sparse voxelization for image-based modeling [S1]. The method utilizes the property that the gradient of the product of silhouette images provides a smooth normal field, enabling high-quality surface reconstruction from 2D silhouettes [S1].
## Sources
[S1] Real-time high-resolution sparse voxelization with application to image-based modeling, https://doi.org/10.1145/2492045.2492053, fetched 2026-11-01

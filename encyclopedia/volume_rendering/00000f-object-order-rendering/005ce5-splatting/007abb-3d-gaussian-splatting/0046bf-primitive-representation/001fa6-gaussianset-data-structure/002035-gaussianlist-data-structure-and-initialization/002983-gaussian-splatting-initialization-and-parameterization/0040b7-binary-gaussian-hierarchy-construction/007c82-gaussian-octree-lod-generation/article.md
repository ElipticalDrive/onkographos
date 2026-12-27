# Gaussian Octree LOD Generation

Also called: Gaussian Node Octree, PointSpill Octree Pipeline

## Overview
A method to generate Level-of-Detail (LOD) representations of 3D Gaussian Splatting models from point clouds by building an octree where each node contains a single aggregated Gaussian parameter set, allowing efficient traversal and sampling at different depths [S1, unofficial]. It sets itself apart from sibling methods by explicitly capping subdivision via a minimum point threshold and providing a depth-aware fallback mechanism during LOD extraction to handle sparse octree branches [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: A point cloud with positions and colors, typically derived from mesh sampling [S1, unofficial].
- Output: An octree structure (`GaussianNode`) where each node holds aggregated Gaussian parameters, and a list of LOD representations at specified target depths [S1, unofficial].

**Data Structures**
- `GaussianNode`:
  - `center`: 3D vector (float32), node center in world space [S1, unofficial].
  - `size`: scalar (float32), side length of the node's bounding box [S1, unofficial].
  - `depth`: int, depth in the octree (root is 0) [S1, unofficial].
  - `gaussian`: dict containing:
    - `pos`: 3D vector, mean position of aggregated points [S1, unofficial].
    - `rot`: quaternion or list, rotation (identity if not computed in source) [S1, unofficial].
    - `scale`: 3D vector, scale factors [S1, unofficial].
    - `f_dc`: 3D vector, spherical harmonic coefficients (DC term) [S1, unofficial].
    - `opacity`: float, hardcoded to 1.0 [S1, unofficial].
  - `children`: list of 8 `GaussianNode` objects or `None` (if child not created due to point count) [S1, unofficial].

**Steps**
1. **Compute Bounding Box**: Calculate `min_bound` and `max_bound` of input points [S1, unofficial].
2. **Initialize Root**: Compute `center = (min_bound + max_bound) / 2` and `size = np.max(max_bound - min_bound)` [S1, unofficial]. Create root `GaussianNode` with `depth=0` [S1, unofficial].
3. **Recursive Build (`build_octree`)**: For current node with points `P`:
   - Compute aggregated Gaussian parameters for `P` (see Formulas) [S1, unofficial].
   - If `depth >= max_depth` or `len(P) <= min_points`, return leaf node [S1, unofficial].
   - Else, split into 8 children:
     - For each offset `o` in `[[-1,-1,-1], ..., [1,1,1]]`:
       - `half = size / 4` [S1, unofficial].
       - `child_center = center + o * half` [S1, unofficial].
       - `mask = np.all(np.abs(P - child_center) <= size / 4, axis=1)` [S1, unofficial].
       - `child_points = P[mask]` [S1, unofficial].
       - If `len(child_points) >= 10`:
         - Recursively call `build_octree(child_points, child_center, size/2, depth+1)` [S1, unofficial].
         - Assign result to `node.children[o_index]` [S1, unofficial].
       - Else, `node.children[o_index] = None` [S1, unofficial].
4. **Extract LOD (`extract_lod`)**: For target `target_depth`:
   - If `node.depth == target_depth`, add `node.gaussian` to result [S1, unofficial].
   - Else, iterate children:
     - If child exists, recurse [S1, unofficial].
     - If child is `None` and `abs(node.depth - target_depth) <= 1`, add `node.gaussian` as fallback [S1, unofficial].

**Formulas**
- **Scale Calculation**:
  - `sx = 0.7 * np.max(maxp - minp) * 1e-8` [S1, unofficial].
  - `sy = sx * max(stds[1]/stds[0], 0.3)` [S1, unofficial].
  - `sz = sx * np.clip(stds[2]/stds[0], 0.05, 0.1)` [S1, unofficial].
  - Where `maxp`, `minp` are max/min of points in node, `stds` are standard deviations along axes [S1, unofficial].
- **Color (DC SH)**:
  - `f_dc = (avg_rgb - 0.5) / 0.28209` [S1, unofficial].
  - Where `avg_rgb` is mean color of points in node [S1, unofficial].
- **Position**: `pos = center` of the node [S1, unofficial].
- **Rotation**: `rot` is identity [S1, unofficial].
- **Opacity**: Hardcoded to 1.0 [S1, unofficial].

**Parameters**
- `max_depth`: Maximum octree depth, default 15 [S1, unofficial].
- `min_points`: Minimum points to stop subdivision, default 5 [S1, unofficial].
- `lod_depths`: List of depths to export, default `[5, 6, 7, 8, 9]` [S1, unofficial].

**Pitfalls**
- Child nodes with fewer than 10 points are not created (`None`), requiring fallback logic during LOD extraction [S1, unofficial].
- Precision issues may arise if `size` becomes very small; clamp scale factors to avoid degenerate Gaussians [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class GaussianNode:
    def __init__(self, center, size, depth):
        self.center = center
        self.size = size
        self.depth = depth
        self.gaussian = None
        self.children = [None] * 8

def compute_gaussian_params(points, colors):
    """Aggregate points into a single Gaussian."""
    pos = np.mean(points, axis=0)
    stds = np.std(points, axis=0)
    maxp = np.max(points, axis=0)
    minp = np.min(points, axis=0)
    
    # Scale calculation
    sx = 0.7 * np.max(maxp - minp) * 1e-8
    sy = sx * max(stds[1]/stds[0], 0.3)
    sz = sx * np.clip(stds[2]/stds[0], 0.05, 0.1)
    scale = np.array([sx, sy, sz])
    
    # Color (DC SH)
    avg_rgb = np.mean(colors, axis=0)
    f_dc = (avg_rgb - 0.5) / 0.28209
    
    # Rotation: Identity assumed if not computed in source snippet [S1, unofficial]
    rot = np.array([1.0, 0.0, 0.0, 0.0]) # w, x, y, z
    
    opacity = 1.0
    
    return {
        'pos': pos,
        'rot': rot,
        'scale': scale,
        'f_dc': f_dc,
        'opacity': opacity
    }

def build_octree(points, colors, center, size, depth, max_depth, min_points):
    node = GaussianNode(center, size, depth)
    node.gaussian = compute_gaussian_params(points, colors)
    
    if depth >= max_depth or len(points) <= min_points:
        return node
    
    half = size / 4
    offsets = [
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]
    ]
    
    for i, offset in enumerate(offsets):
        child_center = center + np.array(offset) * half
        # Mask: points within child's half-size from child_center
        mask = np.all(np.abs(points - child_center) <= size / 4, axis=1)
        child_points = points[mask]
        child_colors = colors[mask]
        
        if len(child_points) >= 10:
            node.children[i] = build_octree(child_points, child_colors, child_center, size/2, depth+1, max_depth, min_points)
        else:
            node.children[i] = None
            
    return node

def extract_lod(node, target_depth, result_list, seen):
    if node is None:
        return
    
    if node.depth == target_depth:
        if node.gaussian not in seen:
            result_list.append(node.gaussian)
            seen.add(node.gaussian)
    else:
        for child in node.children:
            if child is not None:
                extract_lod(child, target_depth, result_list, seen)
            elif abs(node.depth - target_depth) <= 1:
                # Fallback: use current node if child missing and depth close [S1, unofficial]
                if node.gaussian not in seen:
                    result_list.append(node.gaussian)
                    seen.add(node.gaussian)

def generate_lod(point_cloud, colors, lod_depths=[5,6,7,8,9], max_depth=15, min_points=5):
    min_bound = np.min(point_cloud, axis=0)
    max_bound = np.max(point_cloud, axis=0)
    center = (min_bound + max_bound) / 2
    size = np.max(max_bound - min_bound)
    
    root = build_octree(point_cloud, colors, center, size, 0, max_depth, min_points)
    
    lod_results = {}
    for depth in lod_depths:
        result = []
        seen = set()
        extract_lod(root, depth, result, seen)
        lod_results[depth] = result
        
    return lod_results
```

## Subtopics

### GaussianSet Data Structure
Not given in the sources. [S1, unofficial]

### GaussianList Data Structure and Initialization
Not given in the sources. [S1, unofficial]

### Gaussian Splatting Initialization and Parameterization
Not given in the sources. [S1, unofficial]

## Operating characteristics
- Time complexity: Not given in the sources. [S1, unofficial]
- Memory complexity: Not given in the sources. [S1, unofficial]
- Measured performance: Not given in the sources. [S1, unofficial]
- Scaling: Not given in the sources. [S1, unofficial]
- Strengths: Not given in the sources. [S1, unofficial]
- Limitations: Not given in the sources. [S1, unofficial]
- When to use: Not given in the sources. [S1, unofficial]
- When not to use: Not given in the sources. [S1, unofficial]

## Background
Not given in the sources.

## Sources
[S1] mustard501/PointSpill, https://github.com/mustard501/PointSpill, fetched 2026-11-06 (unofficial)

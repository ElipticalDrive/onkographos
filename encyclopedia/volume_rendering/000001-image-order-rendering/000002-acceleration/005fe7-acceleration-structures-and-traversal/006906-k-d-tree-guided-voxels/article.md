# K-D Tree-Guided Voxels

Also called: K-D Voxels, K-D tree-guided density-adaptive voxels

## Overview
K-D Tree-Guided Voxels is a density-adaptive rendering method that constructs multi-scale voxels from a K-D tree built on 3D points, allowing the skipping of empty spaces and guiding sampling based on point density as an approximation of volume density [S1]. Unlike conventional NeRFs that require explicit empty-space skipping, K-D voxels naturally stick to object surfaces described by the point cloud, automatically focusing rendering on the shape [S1]. It sets itself apart from sibling acceleration methods by deriving voxel geometry directly from the spatial partitioning of points rather than a fixed grid or octree, ensuring that voxels in the same tree layer contain the same number of points and thus uniform density [S1].

## How it works
**Inputs:** A 3D point cloud describing the scene geometry and a querying ray $r(t) = o + t \cdot d$ for each pixel [S1]. **Outputs:** Color and opacity for the pixel [G].

**Data Structures:**
*   **K-D Tree:** A binary tree where each node represents a subset of points [S1].
    *   **Node Layout:**
        *   `bbox`: Axis-aligned bounding box (min_x, max_x, min_y, max_y, min_z, max_z) with padding margins [S1].
        *   `points`: List of 3D points in the subtree [S1].
        *   `left_child`, `right_child`: References to child nodes [G].
        *   `depth`: Integer indicating the level in the tree [G].
    *   **Properties:**
        *   Nodes at the same depth have mutually exclusive bounding boxes [S1].
        *   Upper-level nodes contain more points (larger voxels); lower-level nodes contain fewer points (smaller voxels) [S1].
        *   All voxels (bounding boxes) at the same K-D tree layer contain the same number of points, implying uniform density within that layer [S1].

**Numbered Steps:**
1.  **K-D Tree Construction:** Build a K-D tree on the input 3D points ($K=3$) [S1]. For each node, compute its bounding box by taking the minimum and maximum x, y, z coordinates of all points in its subtree, applying proper padding margins [S1]. Divide points in a top-down manner along one of the x, y, or z axes [S1]. Ensure that points are split such that voxels in the same K-D tree layer contain the same number of points [S1].
2.  **Ray Traversal and Minimal Voxel Identification:** For a querying ray, start from the root node [G]. Recursively traverse the tree. A node is "intersected" if the ray intersects its bounding box [G]. Identify "minimal" intersected voxels. A voxel is minimal if the ray intersects the node's bounding box but does not intersect any of its sub-node's bounding boxes [S1]. This recursive procedure naturally locates voxels deep enough in the tree that tightly cover the surface [S1].
3.  **Segmentation:** The identified minimal voxels divide the querying ray into segments [S1]. Segments covered by a voxel are considered close to the surface and used for rendering [S1]. Segments not covered by any minimal voxel are considered empty spaces and skipped [S1].
4.  **Deterministic Spline Integration:** For each intersected voxel $i$ in ray passing order, define the segment interval $[l_i, r_i]$ along the ray [S1]. Since points are not necessarily at voxel vertices, trilinear interpolation is not feasible [S1]. Instead, use deterministic spline integration [S1]. Uniformly select points within the segment $[l_i, r_i]$ [S1]. Calculate the average feature $f_i$ of the segment:
    $$ f_i = \frac {1}{r_i-l_i} \int _{l_i}^{r_i} \textbf {feature}(o+t\cdot d) \mathrm {d}t $$
    where $\textbf{feature}$ is obtained from the underlying point cloud (e.g., via KNN-based point features) [S1].
5.  **Color and Density Modeling:** For the representative point $p_i$ in the $i$-th voxel, obtain volume density $\sigma_i$ and color $c_i$ [S1]. Use the Phong reflection model to model color, utilizing normal vectors estimated from the point cloud's shape [S1]. Composite the results using standard front-to-back compositing over the segments defined by the minimal voxels [G].

**Parameters:**
*   **Pre-set node depth:** The maximum depth to which the recursive procedure searches for minimal voxels. This controls the granularity of the rendering [S1].
*   **Padding margins:** Applied to bounding boxes during construction to ensure coverage [S1].

**Edge Cases and Pitfalls:**
*   **Empty Spaces:** Conventional methods require explicit skipping [S1]. K-D voxels avoid this because they stick to object surfaces; only space inside a voxel is considered, and deeper voxels are closer to the surface [S1].
*   **Integration Feasibility:** Trilinear interpolation cannot be used directly because points are not at voxel vertices; spline integration is required [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class BoundingBox:
    def __init__(self, min_x, max_x, min_y, max_y, min_z, max_z, margin=0.0):
        self.min = (min_x - margin, min_y - margin, min_z - margin)
        self.max = (max_x + margin, max_y + margin, max_z + margin)

class Node:
    def __init__(self, bbox, left=None, right=None, depth=0, points=None):
        self.bbox = bbox
        self.left = left
        self.right = right
        self.depth = depth
        self.points = points

def ray_intersects_bbox(ray_o, ray_d, bbox):
    """Standard slab method for ray-AABB intersection. Returns (t_min, t_max) or None."""
    t_min = -math.inf
    t_max = math.inf
    for i in range(3):
        if ray_d[i] == 0.0:
            if ray_o[i] < bbox.min[i] or ray_o[i] > bbox.max[i]:
                return None
        else:
            t1 = (bbox.min[i] - ray_o[i]) / ray_d[i]
            t2 = (bbox.max[i] - ray_o[i]) / ray_d[i]
            if t1 > t2: t1, t2 = t2, t1
            if t1 > t_min: t_min = t1
            if t2 < t_max: t_max = t2
            if t_min > t_max: return None
    return (t_min, t_max)

def build_kd_tree(points, depth=0, max_depth=10, margin=0.0):
    """Recursively builds a K-D tree. Ensures nodes at the same depth have the same number of points."""
    if not points:
        return None
    min_coords = (min(points, key=lambda p: p[0])[0], min(points, key=lambda p: p[1])[1], min(points, key=lambda p: p[2])[2])
    max_coords = (max(points, key=lambda p: p[0])[0], max(points, key=lambda p: p[1])[1], max(points, key=lambda p: p[2])[2])
    bbox = BoundingBox(min_coords[0], max_coords[0], min_coords[1], max_coords[1], min_coords[2], max_coords[2], margin)
    if depth >= max_depth or len(points) <= 1:
        return Node(bbox=bbox, points=points, depth=depth)
    axis = depth % 3
    points_sorted = sorted(points, key=lambda p: p[axis])
    mid = len(points_sorted) // 2
    left_points = points_sorted[:mid]
    right_points = points_sorted[mid:]
    left_child = build_kd_tree(left_points, depth + 1, max_depth, margin)
    right_child = build_kd_tree(right_points, depth + 1, max_depth, margin)
    return Node(bbox=bbox, left=left_child, right=right_child, depth=depth, points=points)

def find_minimal_voxels(node, ray_o, ray_d, minimal_voxels):
    """Recursively finds minimal intersected voxels."""
    if node is None:
        return None
    hit = ray_intersects_bbox(ray_o, ray_d, node.bbox)
    if hit is None:
        return None
    left_hit = find_minimal_voxels(node.left, ray_o, ray_d, minimal_voxels)
    right_hit = find_minimal_voxels(node.right, ray_o, ray_d, minimal_voxels)
    if left_hit is None and right_hit is None:
        minimal_voxels.append((node, hit[0], hit[1]))
    return hit

def knn_feature(point_pos, point_cloud, k=1):
    """Retrieves feature (color/normal) from nearest neighbor in point cloud [G]."""
    if not point_cloud:
        return (0.0, 0.0, 0.0)
    distances = [math.sqrt(sum((p[0]-point_pos[0])**2 + (p[1]-point_pos[1])**2 + (p[2]-point_pos[2])**2) for p in point_cloud)]
    # Simplified: return feature of closest point
    closest_idx = min(range(len(point_cloud)), key=lambda i: math.sqrt(sum((point_cloud[i][0]-point_pos[0])**2 + (point_cloud[i][1]-point_pos[1])**2 + (point_cloud[i][2]-point_pos[2])**2)))
    return point_cloud[closest_idx][1:]  # Assumes point is (x,y,z, r,g,b, nx,ny,nz)

def phong_color(point_pos, normal, view_dir, light_dir):
    """Computes Phong reflection color [G]."""
    # Normalize vectors
    n = tuple(n / math.sqrt(sum(c*c for c in normal)) for c in normal)
    v = tuple(-c / math.sqrt(sum(c*c for c in view_dir)) for c in view_dir)
    l = tuple(c / math.sqrt(sum(c*c for c in light_dir)) for c in light_dir)
    r = tuple(2 * sum(n[i]*l[i] for i in range(3)) * n[i] - l[i] for i in range(3))
    spec = max(0.0, sum(r[i]*v[i] for i in range(3))) ** 32.0
    diffuse = max(0.0, sum(n[i]*l[i] for i in range(3)))
    return (0.2 + 0.6 * diffuse + 0.2 * spec, 0.2 + 0.6 * diffuse + 0.2 * spec, 0.2 + 0.6 * diffuse + 0.2 * spec)

def integrate_segment(ray_o, ray_d, l, r, point_cloud):
    """Performs deterministic spline integration over segment [l, r] approximating the integral [G]."""
    num_samples = 10
    features = []
    for i in range(num_samples):
        t = l + (r - l) * i / (num_samples - 1)
        pos = (ray_o[0] + t * ray_d[0], ray_o[1] + t * ray_d[1], ray_o[2] + t * ray_d[2])
        features.append(knn_feature(pos, point_cloud))
    avg = tuple(sum(f[j] for f in features) / len(features) for j in range(3))
    return avg

def render_ray(ray_o, ray_d, kd_tree_root, point_cloud):
    """Renders a single ray using K-D tree-guided voxels."""
    minimal_voxels = []
    find_minimal_voxels(kd_tree_root, ray_o, ray_d, minimal_voxels)
    minimal_voxels.sort(key=lambda x: x[1])
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    EPSILON = 1e-4
    for node, l, r in minimal_voxels:
        feature = integrate_segment(ray_o, ray_d, l, r, point_cloud)
        sigma = 0.1
        c = phong_color((ray_o[0]+l*ray_d[0], ray_o[1]+l*ray_d[1], ray_o[2]+l*ray_d[2]), (0,0,1), (0,0,-1), (1,1,1))
        alpha = 1.0 - math.exp(-sigma * (r - l))
        weight = alpha * (1.0 - acc_alpha)
        acc_color = [acc_color[j] + c[j] * weight for j in range(3)]
        acc_alpha += weight
        if acc_alpha > 1.0 - EPSILON:
            break
    return acc_color
```

## Subtopics

### Deterministic Spline Integration
A deterministic integration method for obtaining segment features within each voxel, used because trilinear interpolation is not feasible when points are not at voxel vertices [S1]. It uniformly selects points in the segment defined by interval $[l_i, r_i]$ and integrates their features to obtain the average feature $f_i$ [S1]. Choose this when the point cloud does not align with voxel vertices, avoiding the artifacts of stochastic integration [S1].

### Balanced kd-tree Acceleration
Data structures built to accelerate queries of samples for indexing and brushing-and-linking, set up for each layer of parallel coordinates [S2]. It constructs one kd-tree for parallel coordinates lines representing original data values (using data domain dimensionality $k=m$) and 2D kd-trees for continuous indexed points (using downsampled indexed points data from the volume) [S2]. Choose this for multivariate volume visualization in parallel coordinates views, where it accelerates sample queries [S2].

## Operating characteristics
*   **Time Complexity:** Construction is $O(N \log N)$ for the K-D tree, where $N$ is the number of points [G]. Rendering traversal is proportional to the number of minimal voxels intersected by the ray, which is typically much smaller than the total number of voxels in a dense grid [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources for K-D voxels specifically.
*   **Strengths:** Naturally skips empty spaces without explicit culling logic; density-adaptive sampling is inherent in the tree structure; multi-scale representation allows coarse-to-fine rendering [S1].
*   **Limitations:** Requires a high-quality point cloud; trilinear interpolation is not directly applicable, requiring spline integration [S1].
*   **When to use:** When rendering point-cloud-guided NeRFs or scenes where the geometry is well-described by a point cloud and empty-space skipping is desired without explicit culling [S1].
*   **When not to use:** When the point cloud is noisy or imprecise, as this affects voxel placement and rendering accuracy [G].

## Background
K-D Tree-Guided Voxels were proposed in the context of NeuralEditor, a point cloud-guided NeRF model for novel-view synthesis and shape editing [S1]. The method leverages K-D trees to construct density-adaptive voxels, enabling natural and efficient rendering by sticking to object surfaces [S1]. It builds on the principles of acceleration structures and traversal and early ray termination and culling, but derives the voxel structure from the point cloud rather than a fixed grid [G].

## Sources
[S1] NeuralEditor: Editing Neural Radiance Fields via Manipulating Point Clouds, https://doi.org/10.1109/cvpr52729.2023.01197, fetched 2026-10-26
[S2] Continuous Indexed Points for Multivariate Volume Visualization, https://doi.org/10.26599/cvm.2025.9450496, fetched 2026-10-26

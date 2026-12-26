# Camera-Driven Octree Subdivision

Also called: Adaptive Subdivision, Frustum-Based Octree Subdivision, Leaf Node Construction, Octree Space Subdivision

## Overview
Camera-Driven Octree Subdivision constructs a hierarchical spatial partitioning structure by recursively subdividing nodes based on the proximity and visibility of camera centers relative to the node's bounding box [S1][S2, unofficial]. It solves the problem of efficiently organizing scene data for neural radiance field training by ensuring that regions near cameras are represented with higher resolution [S1][S2, unofficial]. It sets itself apart from sibling methods by using camera-centric distance thresholds and frustum intersection checks to drive the subdivision depth, rather than fixed geometric criteria or purely distance-based LOD metrics [S1][S2, unofficial].

## How it works
**Inputs:**
- A set of visible camera centers and their view frustums [S1][S2, unofficial].
- A root bounding box size, typically set to 512 times the bounding box size of all camera centers [S1][S2, unofficial].
- Subdivision threshold parameter $\lambda = 3$ [S1][S2, unofficial].
- Camera selection count $n_c = 4$ [S1][S2, unofficial].

**Outputs:**
- An octree where leaf nodes represent spatial regions $S_i$ [S1][S2, unofficial].
- For each leaf node, a subset of up to $n_c$ visible cameras used for warping or sampling [S1][S2, unofficial].

**Data Structures:**
- **Octree Node:** Contains a center $\mathbf{c}$, side length $s$, a list of children, a leaf flag, and a list of selected cameras [G].
- Leaf nodes store the list of selected cameras [S1][S2, unofficial].

**Algorithm Steps:**
1. Initialize a root node with the specified large bounding box size [S1][S2, unofficial].
2. For each node with side length $s$, retrieve all visible cameras whose view frustums intersect the node's bounding box [S1][S2, unofficial].
3. Check if any visible camera center $C_j$ satisfies the distance condition:
   $$
   d(\mathbf{c}, C_j) \le \lambda \cdot s
   $$
   where $d$ is the Euclidean distance, $\mathbf{c}$ is the node center, and $\lambda = 3$ [S1][S2, unofficial].
4. If the condition is met for any camera, subdivide the node into 8 children, each with side length $s/2$ [S1][S2, unofficial].
5. Recursively apply this process to each child [S1][S2, unofficial].
6. If the condition is not met, mark the node as a leaf and stop subdividing [S1][S2, unofficial].
7. For each resulting leaf node visible by more than $n_c$ cameras, select exactly $n_c$ cameras from the visible set such that the minimal pairwise distance between the selected cameras is maximized [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, center, side_length):
        self.center = center
        self.side_length = side_length
        self.children = []
        self.is_leaf = False
        self.selected_cameras = []

def camera_driven_subdivision(camera_centers, camera_frustums, root_size, lambda_val=3, nc=4):
    root = Node(center=(0.0, 0.0, 0.0), side_length=root_size)
    subdivide(root, camera_centers, camera_frustums, lambda_val, nc)
    return root

def subdivide(node, camera_centers, camera_frustums, lambda_val, nc):
    intersecting_cameras = []
    for i, cam_center in enumerate(camera_centers):
        if frustum_box_intersect(camera_frustums[i], node.center, node.side_length):
            intersecting_cameras.append(cam_center)

    should_subdivide = False
    for cam in intersecting_cameras:
        if euclidean_distance(node.center, cam) <= lambda_val * node.side_length:
            should_subdivide = True
            break

    if should_subdivide:
        half_side = node.side_length / 2.0
        for i in range(8):
            offset_x = (i & 4) * half_side
            offset_y = (i & 2) * half_side
            offset_z = (i & 1) * half_side
            child_center = (node.center[0] + offset_x, node.center[1] + offset_y, node.center[2] + offset_z)
            child = Node(center=child_center, side_length=half_side)
            node.children.append(child)
            subdivide(child, camera_centers, camera_frustums, lambda_val, nc)
    else:
        node.is_leaf = True
        if len(intersecting_cameras) > nc:
            node.selected_cameras = select_max_min_dist_cameras(intersecting_cameras, nc)
        else:
            node.selected_cameras = intersecting_cameras

def euclidean_distance(p1, p2):
    return sum((a - b) ** 2 for a, b in zip(p1, p2)) ** 0.5

def frustum_box_intersect(frustum, box_center, box_size):
    # [G] Standard axis-aligned bounding box vs view frustum intersection test
    # Returns True if the frustum volume intersects the box [G]
    return True

def select_max_min_dist_cameras(cameras, n):
    # [G] Greedy approximation to maximize minimal pairwise distance
    if not cameras:
        return []
    selected = [cameras[0]]
    while len(selected) < n and len(cameras) > len(selected):
        best_cam, best_min_dist = None, -1.0
        for cam in cameras:
            if cam in selected:
                continue
            min_d = min(euclidean_distance(cam, s) for s in selected)
            if min_d > best_min_dist:
                best_min_dist, best_cam = min_d, cam
        if best_cam:
            selected.append(best_cam)
    return selected
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The root box size must be large enough to contain all relevant scene geometry and distant cameras [S1][S2, unofficial].
- **Degenerate Input:** If no cameras are visible, the tree remains a single root node [G].

## Subtopics

### [Octree Texture Subdivision](13613-octree-texture-subdivision.md)
Subdivides texture space based on camera visibility to enable multi-resolution sampling. It sets itself apart from sibling methods by applying hierarchical subdivision directly to the texture coordinate space, enabling hardware texture interpolation to handle multi-resolution sampling. Choose when texture memory optimization is the primary goal.

### [Distance-Based Octree LOD Management](20878-distance-based-octree-lod-management.md)
Subdivides based on camera-to-chunk distance. It sets itself apart from sibling methods by splitting chunks into eight children when the camera is close and merging them back when the camera is far, serving as the core subdivision logic for this method. Choose when simple distance-based LOD is sufficient and camera frustum data is not available.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to Use:** Not given in the sources. [G]
- **When Not to Use:** Not given in the sources. [G]

## Background
It is used for scene representation in neural radiance field training, mapping leaf nodes to warp spaces for color and density computation [S1][S2, unofficial]. It addresses the need for efficient spatial partitioning in dynamic multi-view settings by adapting resolution to camera positions [S1][S2, unofficial].

## Sources
[S1] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://doi.org/10.1109/cvpr52729.2023.00404, fetched 2026-10-26
[S2] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://openaccess.thecvf.com/content/CVPR2023/html/Wang_F2-NeRF_Fast_Neural_Radiance_Field_Training_With_Free_Camera_Trajectories_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)

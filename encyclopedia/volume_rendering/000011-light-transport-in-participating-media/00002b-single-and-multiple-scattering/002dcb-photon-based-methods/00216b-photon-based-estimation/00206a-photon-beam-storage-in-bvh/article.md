# Photon Beam Storage in BVH
## Overview
Photon Beam Storage in BVH accelerates the radiance estimation phase of photon-based methods by organizing photon beams into a Bounding Volume Hierarchy (BVH) [S1]. It solves the problem of inefficient spatial queries where many beams overlap the same region or share common vertices, which makes a naive BVH application inefficient [S1]. It differs from point-based siblings by storing extended beam structures and using a hierarchical spatial index for efficient ray intersection queries [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of photon beams generated during the photon tracing phase [S1].
*   **Output:** A BVH data structure containing the beams, ready for runtime intersection queries [S1].

**Data Structures:**
*   **BVH Node:** Each node in the hierarchy represents a bounding volume [S1]. The hierarchy is constructed using the Surface Area Heuristic (SAH) to optimize partitioning [S1].
*   **Photon Beam:** The leaf nodes contain references to photon beams [S1].

**Construction Algorithm:**
1.  **Initial Collection:** Gather all photon beams generated from the light source transport [S1].
2.  **Beam Splitting:** Split long beams into sub-beams to improve partitioning when beams overlap significantly or share vertices (e.g., from a point light source) [S1]. The splitting length is determined automatically by the construction algorithm [S1]. The goal is to produce sub-beams with an approximately unit aspect ratio [S1].
3.  **BVH Construction:** Insert the (potentially split) sub-beams into a BVH structure [S1]. The Surface Area Heuristic (SAH) is used to partition the beams during construction [S1].

**Runtime Query (Radiance Estimation):**
1.  **Ray Intersection:** For a given camera ray (eye ray) during rendering, intersect the ray with the BVH [S1].
2.  **Beam Retrieval:** The BVH traversal returns all beams intersected by the camera ray [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class BVHNode:
    def __init__(self, bounds_min, bounds_max):
        self.bounds_min = list(bounds_min)
        self.bounds_max = list(bounds_max)
        self.left = None
        self.right = None
        self.beams = []

class PhotonBeam:
    def __init__(self, start, end, radius, power):
        self.start = list(start)
        self.end = list(end)
        self.radius = radius
        self.power = power

def get_beam_bounds(beam):
    """Compute axis-aligned bounding box for a beam, expanded by radius."""
    min_x = min(beam.start[0], beam.end[0]) - beam.radius
    min_y = min(beam.start[1], beam.end[1]) - beam.radius
    min_z = min(beam.start[2], beam.end[2]) - beam.radius
    max_x = max(beam.start[0], beam.end[0]) + beam.radius
    max_y = max(beam.start[1], beam.end[1]) + beam.radius
    max_z = max(beam.start[2], beam.end[2]) + beam.radius
    return (min_x, min_y, min_z), (max_x, max_y, max_z)

def split_beam(beam):
    """Split beam into sub-beams with approximately unit aspect ratio [S1]."""
    length = math.sqrt(sum((a-b)**2 for a, b in zip(beam.start, beam.end)))
    diameter = 2 * beam.radius
    num_segments = max(1, int(length / diameter))
    sub_beams = []
    for i in range(num_segments):
        t0 = i / num_segments
        t1 = (i + 1) / num_segments
        new_start = (beam.start[0] + t0*(beam.end[0]-beam.start[0]),
                     beam.start[1] + t0*(beam.end[1]-beam.start[1]),
                     beam.start[2] + t0*(beam.end[2]-beam.start[2]))
        new_end = (beam.start[0] + t1*(beam.end[0]-beam.start[0]),
                   beam.start[1] + t1*(beam.end[1]-beam.start[1]),
                   beam.start[2] + t1*(beam.end[2]-beam.start[2]))
        sub_beams.append(PhotonBeam(new_start, new_end, beam.radius, beam.power))
    return sub_beams

def build_bvh(beams):
    """Construct BVH from photon beams using SAH [S1]."""
    if not beams:
        return None
    processed_beams = []
    for beam in beams:
        processed_beams.extend(split_beam(beam))
    return _build_recursive(processed_beams)

def _build_recursive(beams):
    if not beams:
        return None
    bounds_min = [float('inf')] * 3
    bounds_max = [float('-inf')] * 3
    for beam in beams:
        b_min, b_max = get_beam_bounds(beam)
        for i in range(3):
            bounds_min[i] = min(bounds_min[i], b_min[i])
            bounds_max[i] = max(bounds_max[i], b_max[i])
    if len(beams) <= 1:
        node = BVHNode(bounds_min, bounds_max)
        node.beams = beams
        return node
    # [G] Standard SAH split: partition beams along the axis with largest bounds extent
    # using a cost function to minimize expected traversal cost.
    axis = 0
    max_extent = bounds_max[0] - bounds_min[0]
    for i in range(1, 3):
        extent = bounds_max[i] - bounds_min[i]
        if extent > max_extent:
            max_extent = extent
            axis = i
    centroids = [b.start[axis] + (b.end[axis] - b.start[axis]) / 2.0 for b in beams]
    sorted_indices = sorted(range(len(beams)), key=lambda k: centroids[k])
    sorted_beams = [beams[k] for k in sorted_indices]
    best_cost = float('inf')
    best_split = len(sorted_beams) // 2
    for i in range(1, len(sorted_beams)):
        left_beams = sorted_beams[:i]
        right_beams = sorted_beams[i:]
        left_min = [float('inf')] * 3
        left_max = [float('-inf')] * 3
        right_min = [float('inf')] * 3
        right_max = [float('-inf')] * 3
        for b in left_beams:
            bm, bx = get_beam_bounds(b)
            for j in range(3):
                left_min[j] = min(left_min[j], bm[j])
                left_max[j] = max(left_max[j], bx[j])
        for b in right_beams:
            bm, bx = get_beam_bounds(b)
            for j in range(3):
                right_min[j] = min(right_min[j], bm[j])
                right_max[j] = max(right_max[j], bx[j])
        sa_left = 2.0 * ((left_max[0]-left_min[0])*(left_max[1]-left_min[1]) +
                          (left_max[1]-left_min[1])*(left_max[2]-left_min[2]) +
                          (left_max[2]-left_min[2])*(left_max[0]-left_min[0]))
        sa_right = 2.0 * ((right_max[0]-right_min[0])*(right_max[1]-right_min[1]) +
                           (right_max[1]-right_min[1])*(right_max[2]-right_min[2]) +
                           (right_max[2]-right_min[2])*(right_max[0]-right_min[0]))
        sa_total = 2.0 * ((bounds_max[0]-bounds_min[0])*(bounds_max[1]-bounds_min[1]) +
                          (bounds_max[1]-bounds_min[1])*(bounds_max[2]-bounds_min[2]) +
                          (bounds_max[2]-bounds_min[2])*(bounds_max[0]-bounds_min[0]))
        cost = (sa_left * 1.0 + sa_right * 1.0) / sa_total + 1.0
        if cost < best_cost:
            best_cost = cost
            best_split = i
    left_beams = sorted_beams[:best_split]
    right_beams = sorted_beams[best_split:]
    if not left_beams: left_beams = sorted_beams
    if not right_beams: right_beams = sorted_beams
    node = BVHNode(bounds_min, bounds_max)
    node.left = _build_recursive(left_beams)
    node.right = _build_recursive(right_beams)
    return node

def ray_aabb_intersect(ray_origin, ray_direction, bounds_min, bounds_max):
    """Standard slab method for ray-AABB intersection."""
    tmin = (bounds_min[0] - ray_origin[0]) / ray_direction[0] if ray_direction[0] != 0 else float('-inf')
    tmax = (bounds_max[0] - ray_origin[0]) / ray_direction[0] if ray_direction[0] != 0 else float('inf')
    if tmin > tmax: tmin, tmax = tmax, tmin
    for i in range(1, 3):
        if ray_direction[i] != 0:
            t1 = (bounds_min[i] - ray_origin[i]) / ray_direction[i]
            t2 = (bounds_max[i] - ray_origin[i]) / ray_direction[i]
            if t1 > t2: t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
        else:
            if ray_origin[i] < bounds_min[i] or ray_origin[i] > bounds_max[i]:
                return False
    return tmax >= tmin

def query_bvh(root, ray_origin, ray_direction):
    """Intersect a camera ray with the BVH to find all intersected beams [S1]."""
    intersected_beams = []
    _traverse(root, ray_origin, ray_direction, intersected_beams)
    return intersected_beams

def _traverse(node, ray_origin, ray_direction, results):
    if not node or not ray_aabb_intersect(ray_origin, ray_direction, node.bounds_min, node.bounds_max):
        return
    if node.beams:
        for beam in node.beams:
            results.append(beam)
    else:
        _traverse(node.left, ray_origin, ray_direction, results)
        _traverse(node.right, ray_origin, ray_direction, results)
```

**Parameters:**
*   **Aspect Ratio Target:** Approximately 1 (unit aspect ratio for sub-beams) [S1].
*   **Heuristic:** Surface Area Heuristic (SAH) [S1].

**Edge Cases and Pitfalls:**
*   **Point Light Sources:** Beams emanating from a point light share a common vertex, leading to significant overlap [S1]. The automatic splitting mechanism improves partitioning in these cases [S1].
*   **Overlap:** Many beams may overlap the same region [S1]. The construction algorithm handles this by splitting beams to maintain efficient partitioning [S1].

## Subtopics

### [Photon Query Using Ray Tracing (BVH Acceleration)](10614-photon-query-using-ray-tracing-bvh-acceleration.md)
This method accelerates photon queries for Path Derivative Estimation (PDE) estimators by formulating the spatial search as a ray-tracing problem using hardware-accelerated Bounding Volume Hierarchies (BVH), such as those provided by NVIDIA OptiX.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Render times were measured on a MacBook Pro with a 3.06 GHz Intel Core 2 Duo processor and 4 GB of RAM [S1]. The implementation used only one core, but radiance estimation is a read-only operation and could easily be parallelized in an optimized implementation [S1]. The method was implemented to validate the theory and demonstrate the effectiveness of photon beams [S1].
*   **Strengths:** Efficient culling of non-intersecting beams; handles overlapping beams better than naive BVHs via splitting [S1].
*   **Limitations:** Construction overhead due to beam splitting; performance depends on the quality of the SAH partitioning [S1].

## Background
The method was developed by the authors of the source paper, who explored several acceleration schemes including KD-Trees, BVHs, and grids for volumetric radiance estimation using photon points and beams [S1]. They found that for their problem domain, a BVH with modifications (specifically beam splitting) performed quite well [S1]. The BVH construction uses the Surface Area Heuristic proposed by MacDonald and Booth [S1]. The work is part of a theory of volumetric radiance estimation using photon points and beams [S1].

## Sources
[S1] A comprehensive theory of volumetric radiance estimation using photon points and beams, https://doi.org/10.1145/1899404.1899409, fetched 2026-10-26

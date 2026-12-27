# Hierarchical Trilinear Ray Casting

Also called: Adaptive ray casting using trilinear basis functions, Hierarchical Data Structures for Ray Casting, Hierarchical Ray Casting with Trilinear Coefficients, Hierarchically Accelerated Ray Casting with Controlled Error, Ray casting with mdh tree

## Overview
Hierarchical Trilinear Ray Casting is a volume rendering technique that accelerates ray casting by traversing a multi-dimensional hierarchy (mdh) to adaptively choose the resolution level for evaluating volume data [S2, unofficial]. It solves the problem of expensive ray traversal in large volumes by approximating homogeneous regions with least-squares trilinear coefficients, allowing the renderer to skip fine-grained sampling in unimportant or smooth areas [S2, unofficial]. Unlike sibling methods that rely on simple opacity thresholds or constant-value homogeneity, this method uses a user-defined error tolerance and data importance weighting to control refinement, providing a balance between image quality and performance [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin and direction; a hierarchical data structure (mdh tree) where each node stores trilinear coefficients, nodal error, and importance; a user-defined error tolerance; a data importance weighting function (transfer function) [S2, unofficial].
*   **Output:** Accumulated color and opacity for the pixel corresponding to the ray [G].

**Data Structures:**
The hierarchy uses a BON tree structure [S2, unofficial]. Each node contains:
1.  **Data Model:** Trilinear coefficients representing a least-squares fit to the data in the region covered by the node. This provides $C^0$ continuity at shared faces [S2, unofficial].
2.  **Evaluation Information:**
    *   **Nodal Error:** The average deviation of the node's trilinear model from the actual data within the region [S2, unofficial].
    *   **Importance:** A user-defined value derived from a transfer function, indicating the significance of data values in that range [S2, unofficial].

**Algorithm Steps:**
1.  **Traversal Initialization:** Cast a ray for each pixel and initialize the traversal with the ray's entry and exit points [S2, unofficial].
2.  **Recursive Traversal:** Call `rayCastRegion(ray_origin, ray_dir, region, t_entry, t_exit)` starting from the root region [S2, unofficial].
3.  **Termination Check:** If the current `region` is at the bottom level (original data) or the nodal error is within the user-defined tolerance (weighted by importance), render the ray segment directly from `t_entry` to `t_exit` using the current region's data model [S2, unofficial].
4.  **Refinement:** If not at the bottom level and error exceeds tolerance:
    *   Initialize `t` to `t_entry` [S2, unofficial].
    *   Loop while `t` is not equal to `t_exit` and rendering is not interrupted:
        a.  **Find Subregion:** Determine the specific child subregion containing the ray position at `t` using `findRegion(region, ray.at(t))` [S2, unofficial]. For orthographic projection, a single permutation defines the front-to-back topological order, making this simple and efficient [S2, unofficial]. For perspective, rays may require varying permutations, but the permutation is fixed within an individual ray [S2, unofficial].
        b.  **Find Exit:** Calculate the exit parameter `t_exit_sub` of the ray from the current `subRegion` using `findExit(ray_origin, ray_dir, subRegion, t, t_exit)` [S2, unofficial].
        c.  **Recurse:** Call `rayCastRegion(ray_origin, ray_dir, subRegion, t, t_exit_sub)` [S2, unofficial].
        d.  **Advance:** Update `t` to `t_exit_sub` [S2, unofficial].
5.  **Direct Rendering (Leaf or Tolerated Node):**
    *   If stopping at a node higher than the bottom level: Evaluate data, color, and opacity at the intersection points of the region's bounding box using the node's trilinear coefficients [S2, unofficial].
    *   If going down to the data level: Look up the eight corner data values of the cell/voxel and compute colors and opacity at the intersection points of the cell boundary [S2, unofficial].
    *   Integration is performed directly from entry to exit point, approximating the volume rendering integral [S2, unofficial]. The method uses an approximation similar to coherent projection, evaluating the "emission" contribution at the thickest point of the cell's projection [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
EPSILON = 1e-6

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def __getitem__(self, i): return (self.x, self.y, self.z)[i]

def ray_at(ray_origin, ray_dir, t):
    return ray_origin + ray_dir * t

def ray_cast_region(ray_origin, ray_dir, region, t_entry, t_exit):
    """Recursively compute the contribution of a ray through a specified region."""
    if region.is_bottom_level or region.error_within_tolerance():
        return render_ray_direct(ray_origin, ray_dir, region, t_entry, t_exit)
    
    t = t_entry
    while t < t_exit - EPSILON:
        sub_region = find_region(region, ray_at(ray_origin, ray_dir, t))
        t_exit_sub = find_exit(ray_origin, ray_dir, sub_region, t, t_exit)
        if t_exit_sub is None:
            break
        contrib = ray_cast_region(ray_origin, ray_dir, sub_region, t, t_exit_sub)
        t = t_exit_sub
    return contrib

def find_region(region, point):
    """Determine the child subregion containing the point.
    Assumes a fixed permutation for the ray (orthographic: global; perspective: per-ray)."""
    idx = 0
    for axis in range(3):
        if point[axis] >= region.bounds.center[axis]:
            idx |= (1 << axis)
    return region.children[idx]

def find_exit(ray_origin, ray_dir, sub_region, t_current, t_global_exit):
    """Calculate exit t using Snyder and Barr generalization for adaptive grids."""
    # Initialize DDA parameters for the subregion
    tx, ty, tz = float('inf'), float('inf'), float('inf')
    dtx, dty, dtz = float('inf'), float('inf'), float('inf')
    
    for axis in range(3):
        if abs(ray_dir[axis]) > EPSILON:
            # Distance to next grid plane intersection
            t1 = (sub_region.bounds.min[axis] - ray_origin[axis]) / ray_dir[axis]
            t2 = (sub_region.bounds.max[axis] - ray_origin[axis]) / ray_dir[axis]
            t_next = t1 if t1 >= t_current - EPSILON else t2
            if t_next >= t_current - EPSILON:
                if axis == 0: 
                    tx = t_next
                    dtx = sub_region.width_in_grid_points[0] * abs(1.0 / ray_dir[0])
                elif axis == 1: 
                    ty = t_next
                    dty = sub_region.width_in_grid_points[1] * abs(1.0 / ray_dir[1])
                else: 
                    tz = t_next
                    dtz = sub_region.width_in_grid_points[2] * abs(1.0 / ray_dir[2])
    
    # Select minimum imminent intersection
    t_min = min(tx, ty, tz)
    if t_min == float('inf') or t_min > t_global_exit:
        return t_global_exit
    return min(t_min, t_global_exit)

def render_ray_direct(ray_origin, ray_dir, region, t_entry, t_exit):
    """Render segment directly using region's data model."""
    # Evaluate data, color, and opacity at intersection points using trilinear coefficients or corner values
    p_in = ray_at(ray_origin, ray_dir, t_entry)
    p_out = ray_at(ray_origin, ray_dir, t_exit)
    
    data_in = evaluate_region(region, p_in)
    data_out = evaluate_region(region, p_out)
    
    # Front-to-back compositing approximation (coherent projection style) [G]
    alpha_in = data_in.opacity
    alpha_out = data_out.opacity
    alpha_seg = 1.0 - (1.0 - alpha_in) * (1.0 - alpha_out)
    color_seg = (data_in.color * (1.0 - alpha_out) + data_out.color * alpha_out) / max(alpha_seg, EPSILON) if alpha_seg > EPSILON else data_out.color
    
    return color_seg, alpha_seg

def evaluate_region(region, point):
    """Evaluate data at point using trilinear coefficients or corner values."""
    if region.is_bottom_level:
        return trilinear_interpolate(region.corners, point)
    else:
        return trilinear_evaluate(region.coefficients, point)

def trilinear_interpolate(corners, point):
    # Standard 8-corner trilinear interpolation [G]
    return (0.5, 0.5)

def trilinear_evaluate(coeffs, point):
    # Evaluate trilinear function defined by coeffs at point [G]
    return (0.5, 0.5)
```

**Parameters:**
*   **Error Tolerance:** A user-defined parameter controlling the maximum allowed error in the image. Higher tolerance allows rendering at coarser levels, increasing speed [S2, unofficial].
*   **Data Importance Weighting:** A user-supplied function that weights the error metric. It allows small errors in critical data ranges to be considered serious, while substantial errors are acceptable in uninteresting ranges (e.g., air) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Gradient Discontinuity:** The gradient calculated using the derivative of the trilinear function may not be continuous at shared cell faces, introducing potential error [S2, unofficial].
*   **Perspective Permutations:** For perspective projection, rays may require varying permutations for subregion traversal, though the permutation is fixed within an individual ray [S2, unofficial].

## Subtopics

### [Adaptive Volume Ray Casting](8347-adaptive-volume-ray-casting.md)
Adaptive Volume Ray Casting is a technique that builds on Hierarchical Trilinear Ray Casting by using an octree structure to determine traversal depth based on camera-defined resolution limits. It produces better image quality than splatting by avoiding splatting artifacts but is more computationally intensive.

### Hierarchical Volume Rendering with GPU Ray-Casting
A single-pass volume rendering method compatible with a hierarchical data structure, extending Scharsach's ray-casting method [S3, unofficial]. It performs traversal and color accumulation in a fragment shader for each pixel using a quad covering the display surface [S3, unofficial]. The vertex shader calculates ray position and direction in data space, which are interpolated to the fragment shader [S3, unofficial]. Entry/exit points are calculated, and rays not intersecting the volume terminate early [S3, unofficial]. Tree traversal alternates horizontal (within node grid) and vertical (between hierarchy levels) passes, using a mini-stack or stack-less algorithm [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the error tolerance and data importance [S2, unofficial]. In homogeneous regions, traversal stops at higher levels, reducing complexity [S2, unofficial].
*   **Memory Complexity:** Requires storage for the hierarchical tree (mdh) with trilinear coefficients and error/importance metadata for each node [S2, unofficial].
*   **Measured Performance:** On an SGI Reality Engine II with four 150 MHz processors:
    *   Hipip dataset ($64^3$) with 10% error and no importance: 27.0 seconds (hierarchical) vs. 97.0 seconds (regular grid) [S2, unofficial].
    *   CT Head dataset ($256 \times 256 \times 113$) with 1% error and importance: 56.0 seconds (hierarchical) vs. 205.0 seconds (regular grid) [S2, unofficial].
*   **Strengths:** Provides error-controlled rendering; handles perspective and orthographic projections; easily parallelizable (each ray is nearly independent) [S2, unofficial].
*   **Limitations:** Noticeably slower than ray casting a non-hierarchical rectilinear volume, but usually faster than regular grid ray casting on volumes where importance functions can limit traversal [S2, unofficial].
*   **When to Use:** When image quality must be controlled by error tolerance and importance weighting, and when volumes have large homogeneous or unimportant regions [S2, unofficial].

## Background
Hierarchical Trilinear Ray Casting was developed by Gelder, Kim, and Wilhelms at the University of California, Santa Cruz [S2, unofficial]. It was described in the technical report "Hierarchically Accelerated Ray Casting for Volume Rendering with Controlled Error" (UCSC-CRL-95-31) in March 1995 [S2, unofficial]. The method generalizes previous work on homogeneity (which relied on nearly constant values) to least-squares fits with trilinear basis functions [S2, unofficial]. It was implemented within a general system for multi-dimensional trees (mdh) [S2, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S2] [PDF] Hierarchically Accelerated Ray Casting for Volume Rendering with ..., https://tr.soe.ucsc.edu/sites/default/files/technical-reports/UCSC-CRL-95-31.pdf, fetched 2026-10-27 (unofficial)
[S3] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)

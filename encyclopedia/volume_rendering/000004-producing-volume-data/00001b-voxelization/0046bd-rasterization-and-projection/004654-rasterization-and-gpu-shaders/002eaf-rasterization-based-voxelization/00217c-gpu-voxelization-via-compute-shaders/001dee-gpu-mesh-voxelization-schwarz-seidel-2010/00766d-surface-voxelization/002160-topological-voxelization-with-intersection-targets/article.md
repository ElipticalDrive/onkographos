# Topological Voxelization with Intersection Targets

Also called: Intersection Target Voxelization, Topological Voxelization (Intersection Target Method)

## Overview
Topological Voxelization with Intersection Targets determines voxel inclusion by testing geometric intersections with specific dual shapes, rather than relying on geometric proximity or scan conversion [S4, unofficial]. It solves the problem of generating voxelizations that are "minimally thin" while strictly preserving topological properties such as connectivity (6, 18, or 26-connected) and separability [S4, unofficial]. Unlike [Scan Conversion](52-scan-conversion.md) which fills voxels between odd/even ray intersections, this method includes a voxel if and only if the input intersects a defined "intersection target" within that voxel, ensuring correctness independent of input tessellation [S4, unofficial].

## How it works
**Inputs:**
*   Input geometry $S$ (primitives of dimension $k$, e.g., points, lines, triangles) [S4, unofficial].
*   Voxel grid resolution and bounds [S4, unofficial].
*   Desired connectivity level (6, 18, or 26-connected) [S2].
*   Effective dimension $d_{eff}$ of the input geometry (0D, 1D, or 2D) [S4, unofficial].

**Outputs:**
*   Set of voxels $S_d$ representing the voxelization [S4, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array or sparse structure mapping voxel coordinates $(i, j, k)$ to a boolean flag or occupancy value [G].
*   **Intersection Target:** A dual feature of dimension $n - d_{eff}$ (typically $3 - d_{eff}$ in 3D space) that must intersect the input to decide voxel inclusion [S1].

**Algorithm Steps:**

1.  **Determine Effective Dimension:** Identify the effective dimension $d_{eff}$ of the input geometry [S4, unofficial].
2.  **Select Intersection Target:** Choose the intersection target shape for each voxel based on $d_{eff}$ and the desired connectivity [S4, unofficial].
    *   For 1D input (curves) in 3D, the target must be at least two-dimensional to establish 6 or 26-connectivity [S4, unofficial].
    *   For 2D input (surfaces) in 3D:
        *   To achieve 6-connectivity, the target is the 12 edges of a voxel cube [S1].
        *   To achieve 26-connectivity, the target is a 3D crosshair centered at the voxel, made of lines going through face centres along X, Y, and Z axes [S1].
3.  **Iterate Supercover:** Identify the set of voxels belonging to the supercover of the input geometry $S$ [S4, unofficial].
4.  **Test Intersection:** For each voxel $V$ in the supercover, test if the input geometry $S$ intersects the selected intersection target $T_V$ contained within $V$ [S4, unofficial].
5.  **Handle Degeneracies:** If the intersection is degenerate (e.g., input boundary touches target boundary), apply an infinitesimal perturbation to resolve ambiguity [S4, unofficial].
6.  **Include Voxel:** If an intersection occurs (including degenerate cases resolved by perturbation), include $V$ in the output set $S_d$ [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def topological_voxelization(input_primitives, bounds, connectivity):
    """
    Voxelizes input geometry using intersection targets.
    Args:
        input_primitives: List of primitives (points, lines, triangles).
        bounds: Tuple (min_x, min_y, min_z, max_x, max_y, max_z) defining the voxel grid.
        connectivity: Desired connectivity (6, 18, or 26).
    Returns:
        List of occupied voxel coordinates (i, j, k).
    """
    occupied_voxels = []
    # Step 1: Determine effective dimension
    effective_dim = determine_effective_dimension(input_primitives)
    
    # Step 2: Define intersection target type
    target_type = get_intersection_target_type(effective_dim, connectivity)
    
    # Step 3: Iterate over supercover voxels
    min_i, min_j, min_k = math.floor(bounds[0]), math.floor(bounds[1]), math.floor(bounds[2])
    max_i, max_j, max_k = math.ceil(bounds[3]), math.ceil(bounds[4]), math.ceil(bounds[5])
    
    for i in range(min_i - 1, max_i + 2):
        for j in range(min_j - 1, max_j + 2):
            for k in range(min_k - 1, max_k + 2):
                voxel_center = (i + 0.5, j + 0.5, k + 0.5)
                target = create_intersection_target(target_type, voxel_center)
                
                # Step 4 & 5: Test intersection with perturbation handling
                intersected = False
                # Try original position
                if check_intersection(input_primitives, target):
                    intersected = True
                else:
                    # Handle degenerate intersections by infinitesimal perturbation
                    # Test shifts in +x, +y, +z until non-degenerate result
                    epsilon = 1e-9
                    perturbations = [
                        (epsilon, 0, 0),
                        (0, epsilon, 0),
                        (0, 0, epsilon)
                    ]
                    for dx, dy, dz in perturbations:
                        perturbed_target = translate_target(target, dx, dy, dz)
                        if check_intersection(input_primitives, perturbed_target):
                            intersected = True
                            break
                
                # Step 6: Include voxel if intersected
                if intersected:
                    occupied_voxels.append((i, j, k))
    return occupied_voxels

def determine_effective_dimension(primitives):
    """Returns 0 for points, 1 for curves/strands, 2 for surfaces."""
    if not primitives:
        return 0
    # [G] Heuristic based on primitive type
    if primitives[0].type == "point":
        return 0
    if primitives[0].type == "line":
        return 1
    return 2

def get_intersection_target_type(effective_dim, connectivity):
    """Returns target type string based on effective dimension and connectivity."""
    if effective_dim == 1:
        return "FACE" if connectivity == 6 else "CROSSHAIR_2D"
    if effective_dim == 2:
        return "EDGES" if connectivity == 6 else "CROSSHAIR_3D"
    return "UNKNOWN"

def create_intersection_target(target_type, center):
    """Creates a geometric target object relative to the voxel center."""
    return {"type": target_type, "center": center}

def translate_target(target, dx, dy, dz):
    """Returns a new target shifted by (dx, dy, dz)."""
    return {"type": target["type"], "center": (target["center"][0]+dx, target["center"][1]+dy, target["center"][2]+dz)}

def check_intersection(primitives, target):
    """Checks if any primitive intersects the target."""
    # [G] Standard geometric intersection test (e.g., line-plane, triangle-edge) is applied per primitive.
    return False
```

**Parameters:**
*   **Connectivity Level:** 6 (face-neighbour), 18 (edge-neighbour), or 26 (vertex-neighbour) [S2].
*   **Effective Dimension:** The dimension of the input geometry (0D, 1D, 2D) [S4, unofficial].
*   **Perturbation Vector:** Infinitesimal vector for resolving degeneracies, e.g., $(\epsilon, 2\epsilon, 3\epsilon)$ [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Mismatched Dimensions:** Using a 0D target (point) for 1D input results in chance intersections, failing to preserve connectivity [S4, unofficial].
*   **Degenerate Intersections:** Input boundaries touching voxel boundaries can cause spurious holes or thick results [S4, unofficial].
*   **Supercover Optimization:** Testing all voxels is inefficient [S4, unofficial].

## Subtopics

### [Intersection Target Method](5655-intersection-target-method.md)
The Intersection Target Method is a topological voxelization strategy for effectively 1D input (lines or curves) that guarantees 8-connectivity (adjacent voxels share an edge or corner) and 4-separability (no 4-connected path of background voxels separates foreground components). It differs from geometric proximity methods by including a voxel if and only if the input intersects a specific geometric "target" shape within that voxel, ensuring topological correctness through the connectivity of these targets.

## Operating characteristics
*   **Time Complexity:** Depends on the number of voxels in the supercover and the complexity of the intersection tests [S2].
*   **Memory Complexity:** Proportional to the number of voxels in the output voxelization [G].
*   **Strengths:** Guarantees topological correctness (connectivity and separability); independent of input tessellation; supports curved primitives; produces "minimally thin" results [S4, unofficial].
*   **Limitations:** Requires knowledge of the effective dimension of the input; intersection tests can be complex for certain target shapes; degenerate cases require careful handling [S4, unofficial].
*   **When to Use:** When topological correctness is critical (e.g., simulation, collision detection); when input geometry is complex or curved; when tessellation-independent results are needed [S4, unofficial].
*   **When Not to Use:** When performance is paramount and topological correctness is not required; when the effective dimension is unknown or ambiguous [S4, unofficial].

## Background
The method was introduced by Samuli Laine at NVIDIA [S4, unofficial]. It is based on the Poincaré Duality Theorem, which establishes a primal-dual pairing between $k$-dimensional features and their $(n-k)$-dimensional duals in $n$-dimensional space [S1, S2]. Laine mathematically proved that using specific intersection targets can achieve desired connectivity levels (6 or 26-connected) [S1, S2]. The method is described in the paper "A Topological Approach to Voxelization" [S4, unofficial].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S3] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
[S4] PDF A Topological Approach to Voxelization - NVIDIA, https://research.nvidia.com/sites/default/files/pubs/2013-06_A-Topological-Approach/laine2013egsr_paper.pdf, fetched 2026-10-29 (unofficial)

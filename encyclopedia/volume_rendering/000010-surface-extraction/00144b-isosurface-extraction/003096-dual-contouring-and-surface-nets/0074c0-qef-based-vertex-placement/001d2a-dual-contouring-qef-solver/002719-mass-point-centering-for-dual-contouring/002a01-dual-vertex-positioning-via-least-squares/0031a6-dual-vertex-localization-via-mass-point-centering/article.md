# Dual Vertex Localization via Mass Point Centering

Also called: Centroid-based localization, Dual Node Localization via Connected Components, Dual vertices localization, Segment intersection refinement

## Overview
Dual Vertex Localization via Mass Point Centering is a method for positioning dual vertices within leaf cells of an octree by computing the barycentres of the volumetric intersection and its complement, rather than minimizing a quadric error function [S1, unofficial][S2]. It solves the problem of noisy surface data and self-intersections inherent in standard QEF-based placement by ensuring the dual node remains strictly within the volumetric boundary [S2]. Unlike Quadric Error Functions (QEF), which are poor estimators for noisy surfaces and can place vertices outside the object, this method uses mass conservation to anchor the vertex to the discrete surface components [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A leaf cell $C$ in an octree, the volumetric data $V$ (or implicit function $F(x)$) discretized within $C$, and the cell dimensions [S1, unofficial][S2].
*   **Output:** The position of the dual vertex $d$ (or dual node $v$) located on or near the surface $\partial V$ within $C$ [S1, unofficial][S2].

**Data Structures:**
The method operates on scalar values representing mass and vector values representing centroids (barycentres) [S1, unofficial][S2].
*   **Cell Mass ($M$):** Total mass of the leaf cell $C$ [S1, unofficial][S2].
*   **Cell Centroid ($b_c$):** Geometric center of the cell $C$ [S1, unofficial][S2].
*   **Intersection Mass ($m_s$):** Mass of the volume $V \cap C$ (or $F(x) \cap C$) [S1, unofficial][S2].
*   **Intersection Centroid ($b_s$):** Barycentre of the volume $V \cap C$ [S1, unofficial][S2].
*   **Complement Mass ($m_e$):** Mass of the complement $(V \cap C)^c$ within $C$ [S2].
*   **Complement Centroid ($b_e$):** Barycentre of the complement $(V \cap C)^c$ [S2].

**Numbered Steps:**

1.  **Identify Leaf Cell:** Traverse the octree to find a leaf cell $C$ where the intersection of the volume and the cell is non-empty ($V \cap C \neq \emptyset$) [S1, unofficial][S2].
2.  **Calculate Cell Properties:** Compute the total mass $M$ and the geometric centroid $b_c$ of the leaf cell $C$ [S1, unofficial][S2].
3.  **Calculate Intersection Properties:** Compute the mass $m_s$ and the barycentre $b_s$ of the intersection volume $V \cap C$ (or $F(x) \cap C$) [S1, unofficial][S2].
4.  **Calculate Complement Properties:** Compute the mass $m_e$ and barycentre $b_e$ of the complement $(V \cap C)^c$ using the conservation of mass and moment [S1, unofficial][S2]:
    $$ M \cdot b_c = m_s \cdot b_s + m_e \cdot b_e $$
    Solving for the complement properties:
    $$ m_e = M - m_s $$
    $$ b_e = \frac{M \cdot b_c - m_s \cdot b_s}{m_e} $$
    *Note: If $m_e = 0$ (the cell is fully filled), the dual vertex position is typically the cell center or handled as a degenerate case [G]. If $m_s = 0$, the cell is empty.*
5.  **Estimate Initial Position:** Estimate an initial position $v_p$ for the dual node on the segment connecting $b_s$ and $b_e$ [S2]. The sources describe using $b_s$, $b_e$, and their masses to approximate $d$, noting that $d$ naturally lies between $b_s$ and $b_e$ [S1, unofficial]. A standard initial estimate is the cell centroid $b_c$, which satisfies the conservation equation [S1, unofficial][S2].
6.  **Refine Position (Recursive Bisection):**
    *   Define segment $S$ by endpoints $b_s$ and $b_e$ [S2].
    *   Identify the endpoint $v_e$ of $S$ that lies on the opposite side of the surface $\partial V$ from $v_p$ [S2].
    *   Move the dual node from $v_p$ to the intermediate point of the segment connecting $v_p$ with $v_e$ [S2].
    *   **Validation:** Test if this intermediate point is over the surface. The validation uses voxel spacing as an interval and checks if the current node position falls into an interval that makes part of the discrete surface of $\partial V$ [S2].
    *   **Recursion:** If the intermediate point is over the surface, stop. If not, apply the same operation recursively to the half-segment of the segment $v_p$ to $v_e$ that contains the surface [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_dual_vertex(cell, voxel_grid, voxel_size):
    """
    Computes the dual vertex position for a leaf cell using mass point centering.
    
    Args:
        cell: Object representing the leaf cell C with properties:
              - center: (x, y, z) centroid b_c
              - volume: float M (total mass)
        voxel_grid: Discrete volumetric data structure with occupancy queries.
        voxel_size: Scalar spacing between voxels.
                     
    Returns:
        d: (x, y, z) position of the dual vertex, or None if no intersection.
    """
    bc = cell.center
    M = cell.volume
    
    # Step 3: Compute intersection centroid and mass
    bs, ms = integrate_volume_over_cell(cell, voxel_grid, voxel_size)
    
    # Handle degenerate cases
    if ms == 0 or ms == M:
        return None  # Cell is empty or fully filled
        
    # Step 4: Compute complement properties via conservation
    me = M - ms
    be = (M * bc - ms * bs) / me
    
    # Step 5: Initial position estimate on segment [bs, be]
    vp = bc  # Center of mass of the whole cell lies on the segment
    
    # Identify endpoint ve on the opposite side of the surface from vp
    ve = be if is_inside(vp, voxel_grid) else bs
    
    # Step 6: Recursive refinement (binary search) on segment [vp, ve]
    def refine(start, end):
        mid = (start + end) / 2.0
        if is_over_surface(mid, voxel_grid, voxel_size):
            return mid
        # Recurse on the half-segment containing the surface
        if is_inside(mid, voxel_grid):
            return refine(mid, end)
        else:
            return refine(start, mid)
            
    return refine(vp, ve)

def integrate_volume_over_cell(cell, voxel_grid, voxel_size):
    """[G] Standard volume integration: sum occupied voxels within cell bounds to compute mass and centroid."""
    total_mass = 0.0
    weighted_sum = [0.0, 0.0, 0.0]
    for v in voxel_grid.get_voxels_in_cell(cell):
        if v.occupied:
            total_mass += v.volume
            weighted_sum[0] += v.centroid.x * v.volume
            weighted_sum[1] += v.centroid.y * v.volume
            weighted_sum[2] += v.centroid.z * v.volume
    centroid = [weighted_sum[i] / total_mass for i in range(3)] if total_mass > 0 else cell.center
    return centroid, total_mass

def is_inside(point, voxel_grid):
    """[G] Check if point lies within an occupied voxel."""
    return voxel_grid.get_occupancy_at(point)

def is_over_surface(point, voxel_grid, voxel_size):
    """[G] Check if point is within voxel spacing of a voxel boundary separating occupied and empty voxels."""
    spacing = voxel_size
    # Check adjacency to surface voxels
    for neighbor in voxel_grid.get_adjacent_voxels_at(point):
        if neighbor.occupied != voxel_grid.get_occupancy_at(point):
            return True
    return False
```

**Parameters:**
*   **Max Recursion Depth:** Not given in the sources. A typical value for binary search convergence to voxel precision is 10-20 [G].
*   **Surface Validation Threshold:** Voxel spacing is used as the interval for surface validation [S2].

**Edge Cases and Pitfalls:**
*   **Initial Position Far from Surface:** The initial estimate $v_p$ (cell centroid) may lie far from the actual surface intersection, especially in noisy data or complex topologies [S2]. The recursive refinement addresses this [S2].
*   **Noisy Data:** QEF methods are sensitive to noise, potentially placing vertices outside the object [S1, unofficial]. This method sticks nodes to the volumetric surface, making it robust to noise [S2].
*   **Self-Intersections:** QEF can cause self-intersections by placing nodes outside the object [S2]. This method avoids this by constraining the search to the segment between the inside and outside centroids [S2].
*   **Empty or Full Cells:** If $m_s = 0$ or $m_s = M$, there is no surface intersection, and no dual vertex is generated for that cell [S1, unofficial][S2].

## Subtopics

### [Anchor Group](9328-anchor-group.md)
A specific subgroup within DCx handling isotropic cases (4-6, 6-3, 8) using an anchor point to decouple neighbor interactions. Choose when dealing with intricate non-manifold structures in DCx.

### [Mass Point QEF Minimization](23587-mass-point-qef-minimization.md)
Computes the dual vertex by minimizing distance to a "mass point" (average of edge intersections) rather than the cube center. Choose when you want to ensure the vertex remains interior to the cube but still use a QEF-like minimization framework, differing from this method which uses barycentres of connected components.

## Operating characteristics
*   **Time Complexity:** The calculation of centroids and masses requires integrating over the cell volume, which is $O(N)$ where $N$ is the number of voxels in the cell (or $O(1)$ if precomputed/analytical) [G]. The refinement step is a binary search, $O(\log(1/\epsilon))$ where $\epsilon$ is the desired precision relative to voxel size [G].
*   **Memory Complexity:** $O(1)$ per cell, storing only the centroid and mass values [G].
*   **Measured Performance:** On a 512x512x256 voxel 'Block' dataset, the method produced 127,188 triangles with average min/max angles of 33.1/89.6 degrees, compared to Dual Marching Tetrahedra (DMT)'s 133,512 triangles with 16.5/103.4 degrees [S2].
*   **Strengths:** Robust to noisy volumetric data; prevents self-intersections by keeping nodes on the volumetric surface; produces more homogeneous triangle angle distributions than DMT [S2].
*   **Limitations:** Requires computation of centroids and masses for intersection and complement, which can be computationally expensive for implicit functions compared to simple edge intersections [G].
*   **When to Use:** When working with noisy volumetric data or segmented surfaces where QEF methods fail or produce artifacts [S1, unofficial][S2].
*   **When Not to Use:** When high performance is critical and the data is smooth and clean, where QEF or simpler methods might suffice [G].

## Background
The method was proposed in the context of adaptive surface extraction from anisotropic volumetric data using contouring on generalized octrees [S2]. It was introduced as an alternative to Quadric Error Functions (QEF) which were found to be poor estimators for noisy surfaces [S1, unofficial]. The approach leverages the conservation of mass and moment to locate dual vertices based on the geometry of the volumetric components within each cell [S1, unofficial][S2].

## Sources
[S1] Dual vertices localization in dual contouring, https://www.scitepress.org/PublishedPapers/2012/38588/, fetched 2026-10-28 (unofficial)
[S2] Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees, https://doi.org/10.1007/s12243-013-0369-4, fetched 2026-10-29

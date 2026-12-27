# Dual Vertex Localization via Barycenters

Also called: Barycentric Localization

## Overview
This method estimates the initial position and normal vector of a dual vertex by computing the barycenters of the connected components of the implicit function $F(\mathbf{x})$ (or binary volume $\lambda$) within a leaf cell, followed by iterative displacement. It is designed to avoid the self-intersection artifacts common in Quadratic Error Function (QEF) based solvers when multiple dual vertices are localized within the same cell, ensuring vertices remain on the volumetric object's surface [S1, S2, unofficial].

## How it works
**Inputs:**
- A leaf cell $C$ of the octree/grid.
- The implicit function $F(\mathbf{x})$ or binary volume $\lambda$ defined over the domain.
- The intersection $S = C \cap \lambda$ (the solid component within the cell).

**Outputs:**
- The final position $\mathbf{d}$ of the dual vertex.
- The normal vector $\mathbf{n}$ at the dual vertex.

**Data Structures:**
- Cell properties: Mass $M$, Barycenter $\mathbf{b}_c$.
- Component properties: Mass $m_s$, Barycenter $\mathbf{b}_s$.
- Complement properties: Mass $m_e$, Barycenter $\mathbf{b}_e$.

**Steps:**

1.  **Compute Cell Properties:**
    Calculate the total mass $M$ and barycenter $\mathbf{b}_c$ of the cell $C$. For a uniform grid or binary volume, $M$ is typically the volume of the cell, and $\mathbf{b}_c$ is the geometric center of the cell [S1, S2, unofficial].

2.  **Compute Solid Component Properties:**
    Traverse the component $S = C \cap \lambda$ (the region inside the cell where the object exists). Calculate its mass $m_s$ and barycenter $\mathbf{b}_s$ [S1, S2, unofficial].

3.  **Compute Complement Properties:**
    Derive the mass $m_e$ and barycenter $\mathbf{b}_e$ of the complement of $S$ within the cell (the empty space inside the cell) using the conservation of mass equation:
    $$ M \mathbf{b}_c = m_s \mathbf{b}_s + m_e \mathbf{b}_e $$
    Rearranging for $\mathbf{b}_e$:
    $$ \mathbf{b}_e = \frac{M \mathbf{b}_c - m_s \mathbf{b}_s}{m_e} $$
    where $m_e = M - m_s$ [S1, S2, unofficial].

4.  **Estimate Initial Position and Normal:**
    Use the barycenters $\mathbf{b}_s$ and $\mathbf{b}_e$ and their corresponding masses $m_s$ and $m_e$ to estimate the initial position of the dual vertex and the normal vector to the surface. The direction from $\mathbf{b}_s$ to $\mathbf{b}_e$ (or a weighted combination) defines the surface orientation [S1, S2, unofficial].

5.  **Iterative Displacement:**
    Iteratively displace the dual vertex in the direction of the estimated normal vector to better approximate the actual surface location [S1, S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def localize_dual_vertex(cell, volume):
    """
    Localize a dual vertex in cell using barycenters of solid and empty components.
    
    Args:
        cell: Object representing the leaf cell C, with properties:
              - bounds: (min_corner, max_corner)
              - volume: M (total volume of cell)
        volume: Implicit function or binary volume lambda.
        
    Returns:
        d: Final position of the dual vertex.
        n: Normal vector at the dual vertex.
    """
    # Step 1: Compute cell properties
    M = cell.volume
    bc = (cell.bounds.min + cell.bounds.max) / 2.0  # Geometric center
    
    # Step 2: Traverse component S = C ∩ lambda
    # This requires integrating the implicit function or counting voxels within the cell
    # For binary volume:
    solid_voxels = get_voxels_in_cell(cell, volume)
    m_s = count(solid_voxels) * voxel_volume  # Mass of solid component
    if m_s == 0:
        # Edge case: Cell is entirely empty
        return bc, vec3(0, 0, 0)
    
    # Calculate barycenter of solid component
    sum_pos = sum(v.center for v in solid_voxels)
    bs = sum_pos / m_s  # Note: if m_s is in voxel counts, bs is average position
    
    # Step 3: Compute complement properties
    m_e = M - m_s
    if m_e == 0:
        # Edge case: Cell is entirely solid
        return bc, vec3(0, 0, 0)
        
    # M * bc = m_s * bs + m_e * be
    # be = (M * bc - m_s * bs) / m_e
    be = (M * bc - m_s * bs) / m_e
    
    # Step 4: Estimate initial position and normal
    # The vector from solid barycenter to empty barycenter indicates surface normal direction
    # Initial position can be estimated as a weighted average or midpoint
    # A simple estimate for position is the midpoint between bs and be, weighted by mass
    # Or simply the center of the cell if masses are balanced, but displacement refines it.
    # Let's estimate initial position d0 as the center of mass of the two barycenters
    # weighted by their masses? Or just the midpoint?
    # The source says "used to estimate...". A robust estimate for the surface point
    # is often the point on the line segment bs-be that minimizes distance to the actual surface.
    # However, the source implies a direct estimation.
    # Let's use the mass-weighted average of bs and be as an initial guess for the surface?
    # Actually, the surface lies between bs and be.
    # A common heuristic is: d0 = (m_s * bs + m_e * be) / M = bc.
    # But bc is the cell center. The displacement step refines this.
    # Let's assume the initial position is the cell center bc, and the normal is derived from be - bs.
    
    d = bc
    raw_normal = be - bs
    if length(raw_normal) < epsilon:
        n = vec3(0, 0, 0)
    else:
        n = normalize(raw_normal)
        
    # Step 5: Iterative displacement
    # Displace d in the direction of n to better approximate the surface.
    # This typically involves stepping along n and evaluating F(x) or checking voxel occupancy.
    # Since the exact iteration formula is not provided, we describe the process.
    # We move d along n until we cross the surface or converge.
    
    # Example iterative refinement (generic implementation detail [G]):
    step_size = cell.resolution / 10.0
    for i in range(max_iterations):
        # Evaluate implicit function or check boundary
        # If F(d) > 0 (inside) and n points out, move in direction of n
        # If F(d) < 0 (outside) and n points in, move in direction of -n
        # This is a generic refinement strategy [G]
        val = evaluate_implicit(d, volume)
        if abs(val) < tolerance:
            break
        # Move in direction of normal to approach zero crossing
        d = d + step_size * n
        
    return d, n
```

**Edge Cases and Pitfalls:**
- If the cell is entirely solid ($m_e = 0$) or entirely empty ($m_s = 0$), the complement barycenter is undefined. In such cases, the dual vertex position may default to the cell center, and the normal may be undefined or set to zero [S1, S2, unofficial].
- QEF methods are avoided because they do not guarantee that vertices will be localized on the volumetric object's surface, leading to self-intersections when multiple vertices are in the same cell [S1, S2, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of voxels or primitives within the cell, as it requires traversing the component $S$ to compute $m_s$ and $\mathbf{b}_s$.
- **Memory Complexity:** Constant per cell, storing only the barycenters and masses.
- **Strengths:** Avoids self-intersections common in QEF-based methods when multiple dual vertices are present in a single cell. It provides a geometrically intuitive estimate based on the distribution of mass.
- **Limitations:** The accuracy depends on the resolution of the cell and the distribution of the volume within it. Iterative displacement is required for precision, which adds computational cost. It may not capture complex surface details as accurately as QEF if the surface is highly curved within the cell.
- **When to use:** When self-intersection is a critical concern and the volume data is binary or can be easily integrated to compute barycenters.
- **When not to use:** When high precision is required without iterative refinement, or when the volume data is not easily integrable.

## Background
This method was proposed in the context of adaptive surface generation from binary volumetric data. It was introduced as an alternative to Quadratic Error Function (QEF) based vertex localization to address the issue of self-intersections in dual contouring when multiple dual vertices are localized within the same cell [S1, S2, unofficial]. The work is associated with the generation of adaptive surfaces from volumetric data, leveraging barycentric properties of connected components.

## Sources
[S1] Génération de surfaces adaptatives à partir de données volumiques binaires, https://liris.cnrs.fr/Documents/Liris-5502.pdf, fetched 2026-10-30 (unofficial)
[S2] Génération de surfaces adaptatives à partir de données volumiques ..., https://hal.science/hal-00838626, fetched 2026-10-30 (unofficial)

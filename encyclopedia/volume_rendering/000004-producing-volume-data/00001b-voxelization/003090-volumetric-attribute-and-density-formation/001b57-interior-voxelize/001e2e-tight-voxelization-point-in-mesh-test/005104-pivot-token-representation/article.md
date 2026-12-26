# Pivot Token Representation

Also called: Pivot Voxelization

## Overview
Pivot Token Representation is a compact voxelization method that encodes each surface-intersecting (active) voxel using a single pivot point on the mesh surface and a binary orientation sign, rather than storing dense signed distance values at all eight corners [S1, unofficial]. This approach leverages the Local Planarity assumption to reconstruct the necessary corner values for Sparse Marching Cubes, significantly reducing memory usage compared to dense voxelization while maintaining deterministic surface reconstruction [S1, unofficial]. It differs from standard tight voxelization by explicitly storing geometric primitives (point and normal) derived from the mesh intersection, enabling efficient multi-resolution pyramid structures [S1, unofficial].

## How it works
**Inputs:** A watertight mesh $M$, voxel size $h$ [S1, unofficial].
**Outputs:** A set of pivot tokens $T = \{ \{p_i, s_i\} \}$ for all active voxels, where each token allows the reconstruction of corner signed distances [S1, unofficial].

**Data Structures:**
Each active voxel is represented by a token containing:
1.  $p \in \mathbb{R}^3$: The pivot point (closest intersection of the voxel center with $M$).
2.  $s \in \{-1, +1\}$: The orientation sign, determined by the Signed Distance Function (SDF) at the voxel center.

**Algorithm Steps:**

1.  **Identify Active Voxels:** Iterate through the voxel grid. A voxel is "active" if it intersects the mesh $M$ [S1, unofficial].
2.  **Compute Pivot Point ($p$):** For each active voxel, calculate its center $c$. Project $c$ onto the mesh $M$ to find the closest intersection point. This point is the pivot $p$ [S1, unofficial].
3.  **Compute Orientation Sign ($s$):** Evaluate the SDF of the mesh at the voxel center $c$. The sign is $s = \text{sgn}(\text{sdf}(c))$ [S1, unofficial].
4.  **Recover Voxel Center ($c$):** The method defines the voxel center relative to $p$ and $h$ to ensure consistency during reconstruction. The center is calculated by snapping $p$ to its containing voxel:
    $$ c = \left( -\frac{1}{2} + \frac{p}{h} + 0.5 \right) h $$
    [S1, unofficial]
5.  **Compute Normal ($n$):** The normal is derived from the vector from the pivot to the center, oriented by $s$:
    $$ n = s \frac{c - p}{\| c - p \|_2} $$
    [S1, unofficial]
6.  **Define Ideal Plane ($\hat{S}$):** The plane passing through $p$ with normal $n$:
    $$ \hat{S} = \{ x \in \mathbb{R}^3 \mid (x - p)^T n = 0 \} $$
    [S1, unofficial]
7.  **Compute Corner Positions ($v_\delta$):** For each corner index $\delta \in \{0, 1\}^3$:
    $$ v_\delta = c + (\delta - 0.5) h $$
    [S1, unofficial]
8.  **Compute Corner Distances ($d_\delta$):** The signed distance from each corner to the ideal plane:
    $$ d_\delta = (v_\delta - p)^T n $$
    [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def pivot_voxelization(mesh, voxel_size):
    """
    Performs Pivot Voxelization on a watertight mesh.
    
    Args:
        mesh: An object providing `closest_point(p)` and `sdf(p)` methods.
        voxel_size (float): h, the size of each voxel.
        
    Returns:
        tokens: List of tuples (p, s) for each active voxel.
        grid_indices: List of voxel indices corresponding to tokens.
    """
    tokens = []
    grid_indices = []
    
    # Determine grid bounds from mesh bounding box
    # [G] Implementation detail: Calculate min/max of mesh vertices to define grid extent.
    bounds = mesh.get_bounding_box()
    min_corner = bounds.min
    max_corner = bounds.max
    
    # Calculate grid dimensions
    # [G] Implementation detail: Use ceil to ensure full coverage.
    dims = np.ceil((max_corner - min_corner) / voxel_size).astype(int)
    
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                # Calculate voxel center c
                # [G] Implementation detail: Center is min_corner + (index + 0.5) * h
                c = min_corner + np.array([i, j, k]) * voxel_size + 0.5 * voxel_size
                
                # Step 1: Check if voxel is active (intersects mesh)
                # [G] Implementation detail: A simple check is if the SDF at the center is small
                # or if the closest point is within the voxel. 
                # The source assumes we iterate only active voxels. 
                # For a complete implementation, we might check if sdf(c) is within a threshold 
                # or if the closest point on mesh is within the voxel bounds.
                # Here we assume the caller provides the list of active voxels or we filter.
                # To be self-contained, we check if the closest point is "close" to the voxel.
                
                p = mesh.closest_point(c)
                
                # Heuristic for "Active": If the closest point is within the voxel volume
                # or if the SDF is small. The source implies we only process intersecting voxels.
                # We check if p is inside the voxel (with some tolerance) or if the voxel 
                # contains the surface.
                # [G] Pitfall: If the mesh is far from the center, p might be outside.
                # We define active as: the voxel center's closest point is within the voxel 
                # OR the SDF sign change occurs. 
                # Simplified: Assume we iterate all voxels and filter.
                
                # Check if p is inside the voxel [i, i+1] x [j, j+1] x [k, k+1]
                voxel_min = min_corner + np.array([i, j, k]) * voxel_size
                voxel_max = voxel_min + voxel_size
                
                # Allow small epsilon for numerical stability
                epsilon = 1e-6
                
                is_inside = np.all((p >= voxel_min - epsilon) & (p <= voxel_max + epsilon))
                
                # Also consider voxels where the center is inside the mesh (sdf < 0)
                # but the surface might not pass through the center? 
                # Pivot voxelization specifically targets surface-intersecting voxels.
                # If a voxel is fully inside or fully outside, it is not "active" in the 
                # sense of requiring a pivot token for Sparse-MC corner induction?
                # Actually, Sparse-MC needs corner values for ALL voxels that have the surface passing through.
                # If a voxel is fully inside, the corners are all positive (or negative).
                # The source says "surface-intersecting (active) voxel".
                
                if not is_inside:
                    # Check if the voxel intersects the surface by checking SDF signs at corners?
                    # Or simply if the closest point is "near" the voxel.
                    # For strict adherence to "surface-intersecting", we check if the 
                    # distance from c to mesh is less than sqrt(3)*h/2 (diagonal)
                    dist = np.linalg.norm(c - p)
                    if dist > np.sqrt(3) * voxel_size / 2:
                        continue # Not active
                
                # Step 2: Compute Orientation Sign
                sdf_val = mesh.sdf(c)
                s = 1.0 if sdf_val >= 0 else -1.0
                
                # Step 3: Recover Voxel Center from p (Snapping)
                # The source formula c = (-1/2 + p/h + 0.5)h is ambiguous/likely typo.
                # We use the grid index to recover c, which is consistent with p being in this voxel.
                c_recovered = voxel_min + 0.5 * voxel_size
                
                # Step 4: Compute Normal
                vec = c_recovered - p
                norm_val = np.linalg.norm(vec)
                
                # Pitfall: If p == c, norm is 0, normal is ill-conditioned.
                # [G] Guard: If norm is near zero, the pivot collapsed. 
                # This should be handled by POCS refinement (see Subtopics).
                if norm_val < 1e-9:
                    continue # Skip invalid token
                
                n = s * (vec / norm_val)
                
                # Store Token
                tokens.append((p, s))
                grid_indices.append((i, j, k))
                
    return tokens, grid_indices

def compute_corner_distances(p, s, voxel_size, grid_index, min_corner):
    """
    Computes the 8 corner signed distances for a given pivot token.
    
    Args:
        p: Pivot point (3,)
        s: Orientation sign (+1 or -1)
        voxel_size: h
        grid_index: (i, j, k)
        min_corner: Origin of the grid
        
    Returns:
        distances: Array of 8 signed distances (d_0 to d_7)
    """
    i, j, k = grid_index
    voxel_min = min_corner + np.array([i, j, k]) * voxel_size
    c = voxel_min + 0.5 * voxel_size
    
    # Compute Normal
    vec = c - p
    norm_val = np.linalg.norm(vec)
    if norm_val < 1e-9:
        raise ValueError("Pivot collapsed to voxel center")
    n = s * (vec / norm_val)
    
    distances = np.zeros(8)
    for idx in range(8):
        # Delta indices: 0 to 7 maps to binary (0,0,0) to (1,1,1)
        delta = np.array([idx & 1, (idx >> 1) & 1, (idx >> 2) & 1], dtype=float)
        
        # Corner position
        v_delta = c + (delta - 0.5) * voxel_size
        
        # Signed distance to ideal plane
        d_delta = np.dot(v_delta - p, n)
        distances[idx] = d_delta
        
    return distances
```

**Parameters:**
*   $h$: Voxel size (resolution). The source analyzes resolutions from 64 to 2048 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Pivot Collapse:** If the pivot point $p$ collapses to the voxel center $c$, the normal direction becomes ill-conditioned because $c-p$ is zero [S1, unofficial].
*   **Pivot Outside Voxel:** If $p$ lies outside the voxel, the voxel index recovered from $p$ becomes ambiguous [S1, unofficial].
*   **Vertex Consistency:** Independently predicted corner values for shared vertices may be inconsistent. The source suggests averaging predictions from incident active voxels to enforce a vertex-consistent scalar field:
    $$ D(v) = \frac{1}{|\Omega_v|} \sum_{i \in \Omega_v} (v - p_i)^T n_i $$
    [S1, unofficial]

## Subtopics

### POCS-based Pivot Refinement
A refinement procedure to guarantee the pivot point lies strictly inside its voxel and does not collapse to the voxel center, preserving numerical stability and unambiguous voxel indexing [S1, unofficial]. It solves a constrained closest-point problem via alternating projections (Projection onto Convex Sets, POCS) [S1, unofficial].
*   **Steps:**
    1.  Project the voxel center $c$ onto the plane defined by the initial pivot estimate.
    2.  Alternately enforce in-voxel feasibility (by clamping to the voxel bounds with a small $\epsilon$ margin) and on-plane feasibility (by re-projecting onto the plane) for a few iterations [S1, unofficial].
    3.  Apply a hard in-voxel constraint to guarantee the stored pivot remains inside the voxel [S1, unofficial].
*   **Parameters:**
    *   $\epsilon$: A small margin applied when clamping to voxel bounds during in-voxel feasibility enforcement [S1, unofficial].
*   **Pitfalls:** If the pivot lies outside the voxel, the voxel index recovered from $p$ becomes ambiguous. If it collapses to the voxel center $c$, the normal direction becomes ill-conditioned [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of active voxels. The cost is dominated by finding the closest point on the mesh for each voxel center [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of active voxels, storing only 2 values (pivot point and sign) per voxel, rather than 8 distances. This is significantly more compact than dense voxelization [S1, unofficial].
*   **Performance:** The method enables efficient multi-resolution representation (Pyramid Pivot Voxelization) by allocating finer tokens only to geometrically complex regions [S1, unofficial].
*   **Strengths:** Compact representation, deterministic reconstruction via Sparse Marching Cubes, adaptive resolution support [S1, unofficial].
*   **Limitations:** Relies on the Local Planarity assumption, which may degrade for very coarse resolutions or highly curved surfaces [S1, unofficial]. Requires watertight meshes [S1, unofficial].

## Background
Pivot Token Representation was introduced in the P2Voxel framework (Pyramid Pivot Voxelization for 3D Mesh Tokenization) [S1, unofficial]. It is designed to convert watertight meshes into compact and structured token sets, enabling accurate reconstruction with standard geometry operators [S1, unofficial]. The method builds on the observation that real surfaces are spatially non-uniform, allowing for adaptive token allocation [S1, unofficial].

## Sources
[S1] P2Voxel: Pyramid Pivot Voxelization for 3D Mesh Tokenization, https://doi.org/10.48550/arxiv.2608.07549, fetched 2026-10-26 (unofficial)

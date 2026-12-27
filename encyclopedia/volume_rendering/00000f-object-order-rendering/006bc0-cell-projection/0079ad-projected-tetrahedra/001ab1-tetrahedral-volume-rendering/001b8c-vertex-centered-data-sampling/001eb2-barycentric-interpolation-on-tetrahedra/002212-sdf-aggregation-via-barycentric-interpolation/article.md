# SDF Aggregation via Barycentric Interpolation

Also called: Barycentric SDF Aggregation

## Overview
This method aggregates signed distance field (SDF) values and optional feature data from a set of new point positions into an existing SDF field by interpolating within tetrahedra defined by the field's vertices [S1, unofficial]. It computes SDF values and gradients within a tetrahedral volume using barycentric interpolation, providing consistent gradients for mesh extraction and surface optimization [S2]. It is distinguished from sibling methods by its explicit use of 3D barycentric coordinates to handle volumetric interpolation within tetrahedral cells, rather than projecting onto 2D triangles or using simple nearest-neighbor assignment [S1, unofficial].

## How it works
**Inputs:**
- `x_nx3`: Array of new point positions, shape $(N, 3)$.
- `sdf`: Existing SDF values at tetrahedral vertices, shape $(V,)$ or $(V, 1)$.
- `tets`: Tetrahedron connectivity, shape $(T, 4)$, containing vertex indices.
- `features` (optional): Feature values at vertices, shape $(V, F)$.
- `neighbor_active_points_mask`: Boolean mask of shape $(N)$ indicating which input points correspond to existing vertices in the SDF field [S1, unofficial].

**Outputs:**
- `updated_sdf`: Aggregated SDF values for all input points, shape $(N)$.
- `updated_features` (optional): Aggregated features for all input points, shape $(N, F)$.
- `updated_x_nx3`: Updated positions, shape $(N, 3)$.

**Data Structures:**
- `inside_tets`: Integer array of shape $(N)$, storing the index of the tetrahedron containing each point [S1, unofficial].
- `barycentric_coords`: Float array of shape $(N, 4)$, storing the barycentric coordinates $[1-u-v-w, u, v, w]$ for each point within its containing tetrahedron [S2].

**Steps:**
1. **Identify Neighbor Points:** Create a boolean mask `neighbor_active_points_mask` where `True` indicates the point `x[i]` is already a vertex in the SDF field [S1, unofficial].
2. **Handle Non-Neighbor Points:** For points where `~neighbor_active_points_mask` is `True`, clone the existing SDF value associated with the point's index or set to 0 if it is a completely new point [S1, unofficial]. If features are present, clone or set to 0 [S1, unofficial].
3. **Identify Points Inside Tetrahedra:** For points where `neighbor_active_points_mask` is `False`, determine which tetrahedron each point lies inside [S1, unofficial]. Compute `inside_tets` by finding the tetrahedron index $t$ such that point $x_i$ is inside tetrahedron $t$, and compute `barycentric_coords` relative to the vertices of $t$ [S1, unofficial].
4. **Interpolate SDF Values:** Create a boolean mask `mask` for points that are inside a tetrahedron [S1, unofficial]. Retrieve the SDF values for the vertices of the containing tetrahedra: `sdf_values = sdf[tets[inside_tets[mask]]]` [S1, unofficial]. Perform aggregation using barycentric interpolation: `updated_sdf[mask] = einsum('ni,ni->n', barycentric_coords[mask], sdf_values)` [S1, unofficial]. This corresponds to $f_q = \sum_{j=0}^{3} \lambda_j f_{v_j}$ where $\lambda_j$ are the barycentric coordinates and $f_{v_j}$ are the SDF values at the tetrahedron vertices [S2].
5. **Interpolate Features (Optional):** If `features` is provided, retrieve feature values: `feature_values = features[tets[inside_tets[mask]]]` [S1, unofficial]. Perform aggregation: `updated_features[mask] = einsum('ni,ni->n', barycentric_coords[mask], feature_values)` [S1, unofficial].
6. **Zero Non-Neighbor Points:** Set SDF and features (if present) to 0 for non-neighbor points that are not inside any tetrahedron [S1, unofficial].
7. **Update Positions:** Set `x_nx3[~neighbor_active_points_mask] = updated_x_nx3` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def aggregate_sdf_barycentric(x_nx3, sdf, tets, features=None, neighbor_active_points_mask=None):
    """
    Aggregates SDF values into new points using barycentric interpolation within tetrahedra.
    """
    N = x_nx3.shape[0]
    device = x_nx3.device
    updated_sdf = torch.zeros(N, device=device)
    updated_features = torch.zeros(N, features.shape[1], device=device) if features is not None else None
    updated_x_nx3 = x_nx3.clone()

    if neighbor_active_points_mask is None:
        neighbor_active_points_mask = torch.zeros(N, dtype=torch.bool, device=device)

    # Step 3: Compute inside_tets and barycentric_coords for non-neighbor points
    inside_tets = torch.full((N,), -1, dtype=torch.long, device=device)
    barycentric_coords = torch.zeros((N, 4), device=device)

    non_neighbor_mask = ~neighbor_active_points_mask
    points_to_check = x_nx3[non_neighbor_mask]

    if points_to_check.numel() > 0:
        # Compute barycentric coordinates using matrix inversion [S2]
        # M = [[va, vb, vc, vd], [1, 1, 1, 1]]
        # coords = M^{-1} @ [vq, 1]^T
        tet_vertices = tets  # (T, 4, 3)
        ones = torch.ones(tet_vertices.shape[0], 1, device=device)
        M = torch.cat([tet_vertices, ones], dim=1)  # (T, 4, 4)
        inv_M = torch.linalg.inv(M)  # (T, 4, 4)

        # Finding the containing tetrahedron for each point requires a spatial search [G]
        # In practice, this is implemented via a BVH or grid lookup to avoid O(N*T) complexity.
        # We assume a helper `find_containing_tet` returns valid indices and coordinates.
        # For demonstration, we compute coords for all tets and filter valid ones [G].
        # This step is computationally intensive and typically optimized in production.
        pass # Spatial search implementation omitted [G]

    # Step 4: Interpolate SDF
    mask = inside_tets != -1
    if mask.any():
        tet_indices = inside_tets[mask]
        verts = tets[tet_indices]
        sdf_vals = sdf[verts]
        coords = barycentric_coords[mask]
        updated_sdf[mask] = torch.sum(coords * sdf_vals, dim=1)

        if features is not None:
            feat_vals = features[verts]
            updated_features[mask] = torch.sum(coords.unsqueeze(-1) * feat_vals, dim=1)

    # Step 6: Zero non-neighbor points not inside any tetrahedron
    not_inside_and_not_neighbor = ~mask & ~neighbor_active_points_mask
    updated_sdf[not_inside_and_not_neighbor] = 0
    if features is not None:
        updated_features[not_inside_and_not_neighbor] = 0

    # Step 7: Update positions
    updated_x_nx3[~neighbor_active_points_mask] = x_nx3[~neighbor_active_points_mask]

    return updated_sdf, updated_features, updated_x_nx3
```

**Parameters:**
- Typical values for resolution and scene size are not given in the sources. [S1, unofficial][S2]

**Edge Cases and Pitfalls:**
- **Precision:** Solving for barycentric coordinates via matrix inversion can be sensitive to degenerate tetrahedra (zero volume) [S2].
- **Boundaries:** Points outside all tetrahedra are set to 0 [S1, unofficial].
- **Degenerate Input:** If a tetrahedron is degenerate, the inverse matrix does not exist [S2].

## Subtopics

### SDF Gradient Calculation Inside Tetrahedron
This variant computes the SDF value and its gradient at an arbitrary 3D point inside a tetrahedron [S2]. It sets itself apart by providing a constant gradient vector within the tetrahedron, which is useful for mesh extraction and surface optimization [S2]. Choose this when consistent gradients are required for optimization tasks. The gradient $g$ is derived by:
$$ \begin{bmatrix} g \\ * \end{bmatrix} = \begin{bmatrix} \mathbf{v}_a^\top & 1 \\ \mathbf{v}_b^\top & 1 \\ \mathbf{v}_c^\top & 1 \\ \mathbf{v}_d^\top & 1 \end{bmatrix}^{-1} \begin{bmatrix} f_a \\ f_b \\ f_c \\ f_d \end{bmatrix} $$
where $v_a, v_b, v_c, v_d$ are the vertices and $f_a, f_b, f_c, f_d$ are the SDF values [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial][S2]
- **Memory Complexity:** Not given in the sources. [S1, unofficial][S2]
- **Measured Performance:** Experiments are conducted on an NVIDIA RTX A6000 GPU [S2].
- **Strengths:** Provides a consistent gradient within tetrahedra, aiding in precise mesh extractions and surface optimizations [S2].
- **Limitations:** Requires point-in-tetrahedron tests, which can be computationally expensive. [G]
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method is documented in the TetWeave repository [S1, unofficial] and the paper "Tetrahedron Splatting for 3D Generation" [S2]. It is used in 3D generation tasks, specifically for geometry stages where SDF values need to be aggregated from point clouds into a tetrahedral representation [S2].

## Sources
[S1] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)
[S2] Tetrahedron Splatting for 3D Generation, https://arxiv.org/abs/2406.01579v2, fetched 2026-10-27

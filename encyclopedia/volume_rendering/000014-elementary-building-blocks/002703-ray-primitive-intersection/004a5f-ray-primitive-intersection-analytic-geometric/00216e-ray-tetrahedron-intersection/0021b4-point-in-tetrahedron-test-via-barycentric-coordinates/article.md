# Point-in-Tetrahedron Test via Barycentric Coordinates
Also called: Barycentric Point-in-Tetrahedron Test

## Overview
Determines if a set of query points lies inside a set of tetrahedra by solving for barycentric coordinates [S1, unofficial]. It processes points in chunks for memory efficiency [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**:
  - `points`: Tensor of shape $(P, 3)$ containing $P$ query points in 3D space.
  - `vertices`: Tensor of shape $(V, 3)$ containing the 3D coordinates of all mesh vertices.
  - `tetrahedra`: Tensor of shape $(T, 4)$ containing indices into `vertices` that define $T$ tetrahedra. Each row is $[v_0, v_1, v_2, v_3]$.
- **Outputs**:
  - `inside_tet`: Tensor of shape $(P,)$. For each point, stores the index of the first tetrahedron containing it, or $-1$ if no tetrahedron contains the point [S1, unofficial].
  - `barycentric_coords`: Tensor of shape $(P, 4)$. For each point, stores the barycentric weights $[\lambda_0, \lambda_1, \lambda_2, \lambda_3]$ corresponding to the vertices of the containing tetrahedron. If a point is not inside any tetrahedron, these are zeros [S1, unofficial].

**Data Structures**
The method processes points in chunks to manage memory efficiency [S1, unofficial].

**Steps**
1. Initialize `inside_tet` with $-1$ and `barycentric_coords` with $0$ [S1, unofficial].
2. Iterate over the points in chunks of size `chunk_size`. Let the current chunk range be $[start, end)$ [S1, unofficial].
3. Retrieve the vertices for the current batch of tetrahedra: `tets_vertices = vertices[tetrahedra]`. Unpack $v_0, v_1, v_2, v_3$ [S1, unofficial].
4. Compute edge vectors originating from $v_3$: $\mathbf{a} = v_0 - v_3$, $\mathbf{b} = v_1 - v_3$, $\mathbf{c} = v_2 - v_3$ [S1, unofficial].
5. Compute the vector from $v_3$ to the query points $\mathbf{p}$: $\mathbf{d} = \mathbf{p} - v_3$ [S1, unofficial].
6. Solve the linear system for barycentric coordinates $\lambda_0, \lambda_1, \lambda_2$: $\begin{bmatrix} \mathbf{a} & \mathbf{b} & \mathbf{c} \end{bmatrix} \begin{bmatrix} \lambda_0 \\ \lambda_1 \\ \lambda_2 \end{bmatrix} = \mathbf{d}$ [S1, unofficial]. Let $\mathbf{M} = [\mathbf{a}, \mathbf{b}, \mathbf{c}]$ [S1, unofficial]. The system is solved in batched operations [S1, unofficial].
7. Compute the fourth barycentric coordinate: $\lambda_3 = 1 - \lambda_0 - \lambda_1 - \lambda_2$ [S1, unofficial].
8. Check the inside condition. A point is inside the tetrahedron if and only if: $\lambda_0 \ge 0 \land \lambda_1 \ge 0 \land \lambda_2 \ge 0 \land \lambda_3 \ge 0$ [S1, unofficial].
9. Identify the first containing tetrahedron for each point. If multiple tetrahedra contain a point, the one with the lowest index is selected [S1, unofficial].
10. Update the output arrays for the current chunk [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def point_in_tetrahedron(points, vertices, tetrahedra, chunk_size=1024):
    P = points.shape[0]
    inside_tet = torch.full((P,), -1, dtype=torch.long, device=points.device)
    barycentric_coords = torch.zeros((P, 4), dtype=points.dtype, device=points.device)
    
    num_chunks = (P + chunk_size - 1) // chunk_size
    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, P)
        chunk_points = points[start:end] # (chunk_len, 3)
        chunk_len = chunk_points.shape[0]
        
        tets_vertices = vertices[tetrahedra] # (T, 4, 3)
        v0, v1, v2, v3 = tets_vertices[:, 0], tets_vertices[:, 1], tets_vertices[:, 2], tets_vertices[:, 3] # (T, 3)
        
        a = v0 - v3
        b = v1 - v3
        c = v2 - v3
        mat = torch.stack([a, b, c], dim=-1) # (T, 3, 3)
        
        d = chunk_points.unsqueeze(1) - v3.unsqueeze(0) # (chunk_len, T, 3)
        
        # Solve mat @ lambdas = d^T for each T
        # d.permute(1, 2, 0) -> (T, 3, chunk_len)
        chunk_bary_coords = torch.linalg.solve(mat, d.permute(1, 2, 0)).permute(2, 0, 1) # (chunk_len, T, 3)
        
        lambda_0, lambda_1, lambda_2 = chunk_bary_coords.unbind(dim=-1) # (chunk_len, T)
        lambda_3 = 1.0 - lambda_0 - lambda_1 - lambda_2
        
        inside = (lambda_0 >= 0) & (lambda_1 >= 0) & (lambda_2 >= 0) & (lambda_3 >= 0) # (chunk_len, T)
        
        valid_tet_exists = inside.any(dim=1) # (chunk_len,)
        chunk_inside_tet = torch.where(valid_tet_exists, inside.float().argmax(dim=1), -1) # (chunk_len,)
        
        chunk_valid_mask = valid_tet_exists.nonzero(as_tuple=True)[0] # indices in chunk
        valid_tet_idx = chunk_inside_tet[chunk_valid_mask] # tet indices for valid points
        
        # Update inside_tet
        inside_tet[start:end] = chunk_inside_tet
        
        # Update barycentric_coords
        l0 = lambda_0[chunk_valid_mask, valid_tet_idx]
        l1 = lambda_1[chunk_valid_mask, valid_tet_idx]
        l2 = lambda_2[chunk_valid_mask, valid_tet_idx]
        l3 = 1.0 - l0 - l1 - l2
        
        barycentric_coords[start:end, 0:3][chunk_valid_mask] = torch.stack([l0, l1, l2], dim=1)
        barycentric_coords[start:end, 3][chunk_valid_mask] = l3
        
    return inside_tet, barycentric_coords
```

**Parameters**
- `chunk_size`: Number of points processed per iteration. Not given in the sources.

**Edge Cases and Pitfalls**
- Not given in the sources.

## Subtopics

### [Barycentric Thick Endpoint Calculation](23656-barycentric-thick-endpoint-calculation.md)
Calculates the near ($f$) and far ($b$) endpoints of the "thick line" (the intersection of the line of sight with the tetrahedron volume) using the barycentric coordinates of the x-ray source. This method avoids projecting vertices to the image plane, allowing the calculation to be performed independently of the view transform. It builds on [Point-in-Tetrahedron Test via Barycentric Coordinates](2591-point-in-tetrahedron-test-via-barycentric-coordinates.md) by utilizing the source's barycentric vector $\mathbf{t}$ to determine the entry and exit points of the ray through the tetrahedron.

## Operating characteristics
Not given in the sources.

## Background
The method is used in the TetWeave project for resampling and interpolation in 3D reconstruction from X-ray data [S1, unofficial]. It allows for the computation of SDF and spherical harmonics coefficients via barycentric interpolation [S1, unofficial].

## Sources
[S1] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)

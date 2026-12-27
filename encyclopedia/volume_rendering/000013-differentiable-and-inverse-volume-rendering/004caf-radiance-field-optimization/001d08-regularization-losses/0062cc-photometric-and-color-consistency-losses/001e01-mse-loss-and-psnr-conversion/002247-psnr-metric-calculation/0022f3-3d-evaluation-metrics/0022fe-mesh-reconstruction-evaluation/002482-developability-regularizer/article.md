# Developability Regularizer

Also called: Developability Regularization, Stein et al. regularizer

## Overview
The Developability Regularizer is a mesh-based geometric loss term that penalizes the smallest eigenvalue of the covariance matrix of face normals around each vertex, encouraging surfaces that can be flattened onto a plane without stretching [S1]. It is primarily used in differentiable mesh optimization (e.g., FlexiCubes) to enforce manufacturability from sheet materials like metal or plywood, where bending is allowed but stretching is not [S1]. Unlike Marching Cubes, which lacks the topological freedom to satisfy this regularizer effectively, flexible extraction methods can adapt their geometry to minimize this energy while preserving shape features [S1].

## How it works
The method computes a per-vertex loss by accumulating the outer products of face normals at each vertex to form a covariance matrix, then penalizing its smallest eigenvalue [S2, unofficial]. A "developable" surface has zero Gaussian curvature, which corresponds to the smallest eigenvalue of the normal covariance matrix being zero (indicating all normals lie in a single plane) [G].

**Inputs and Outputs:**
- **Inputs:**
  - `tris`: Tensor of shape $(F, 3)$, containing triangle vertex indices.
  - `tri_pos`: Tensor of shape $(F, 3, 3)$, containing 3D positions of the triangle vertices.
  - $V$: Number of vertices in the mesh.
- **Outputs:**
  - `loss`: Tensor of shape $(V,)$, containing the developability loss per vertex.

**Data Structures:**
- `vert_normal_covariance_sum`: Tensor of shape $(V, 9)$, accumulates the flattened outer products of face normals.
- `vert_area`: Tensor of shape $(V)$, accumulates the weighted area contribution of each vertex.
- `vert_degree`: Tensor of shape $(V)$, integer count of triangles incident to each vertex.

**Parameters:**
- `REL_EPS`: $10^{-6}$, a small constant added to the covariance matrix for numerical stability [S2, unofficial].
- `POS_EPS`: $10^{-6}$, used in normalization denominators to prevent division by zero [S2, unofficial].

**Steps:**
1. Initialize `vert_normal_covariance_sum` to zeros of shape $(V, 9)$, `vert_area` to zeros of shape $(V)$, and `vert_degree` to zeros of shape $(V)$ with dtype `int32` [S2, unofficial].
2. Iterate over each corner index $i_C \in \{0, 1, 2\}$ for every triangle:
   a. Gather triangle vertices: $p_{Root} = \text{tri\_pos}[:, i_C]$, $p_A = \text{tri\_pos}[:, (i_C + 1) \pmod 3]$, $p_B = \text{tri\_pos}[:, (i_C + 2) \pmod 3]$ [S2, unofficial].
   b. Compute edge vectors: $v_A = p_A - p_{Root}$, $v_B = p_B - p_{Root}$, and normalize them to $v_{An}$, $v_{Bn}$ [S2, unofficial].
   c. Compute face area: $area\_normal = v_A \times v_B$, $face\_area = 0.5 \times \|area\_normal\|$ [S2, unofficial].
   d. Compute face normal: $normal = area\_normal / \|area\_normal\|$ [S2, unofficial].
   e. Compute corner angle: $corner\_angle = \arccos(\text{clamp}(\text{dot}(v_{An}, v_{Bn}), -1, 1))$ [S2, unofficial].
   f. Compute outer product of the normal: $outer = normal[:, :, \text{None}] \otimes normal[:, \text{None}, :]$, then reshape to $(-1, 9)$ [S2, unofficial].
   g. Scatter $outer$ to `vert_normal_covariance_sum` at indices `tris[:, i_C]`, scatter $face\_area / 3.0$ to `vert_area` at indices `tris[:, i_C]`, and scatter $1$ to `vert_degree` at indices `tris[:, i_C]` [S2, unofficial].
3. Reshape `vert_normal_covariance_sum` to $(V, 3, 3)$ and add $REL\_EPS \times I_3$ (where $I_3$ is the $3 \times 3$ identity matrix) [S2, unofficial].
4. Compute eigenvalues: $eigvals = \text{eigvals}(\text{vert\_normal\_covariance\_sum})$, then $min\_eigvals = \min(|eigvals|)$ along the last axis [S2, unofficial].
5. Mask out degree-3 vertices by setting `vert_area` to $0$ where `vert_degree` == $3$ [S2, unofficial].
6. Normalize `vert_area`: $V_{total} = \sum \text{vert\_area}$, then `vert_area` *= $V / V_{total}$ [S2, unofficial].
7. Return loss: $L_{dev} = \text{vert\_area} \times min\_eigvals$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_developability_regularizer(tris, tri_pos, num_vertices, rel_eps=1e-6, pos_eps=1e-6):
    """
    Computes the Developability Regularizer loss per vertex.
    
    Args:
        tris: Tensor of shape (F, 3), triangle vertex indices.
        tri_pos: Tensor of shape (F, 3, 3), triangle vertex positions.
        num_vertices: int, total number of vertices V.
        rel_eps: float, regularization constant for covariance matrix.
        pos_eps: float, epsilon for denominator stability.
        
    Returns:
        loss: Tensor of shape (V,), developability loss per vertex.
    """
    F = tri_pos.shape[0]
    
    # Initialize accumulators
    vert_normal_covariance_sum = torch.zeros((num_vertices, 9), device=tri_pos.device)
    vert_area = torch.zeros((num_vertices,), device=tri_pos.device)
    vert_degree = torch.zeros((num_vertices,), dtype=torch.int32, device=tri_pos.device)
    
    # Loop over three corners
    for iC in range(3):
        # Gather triangle vertices
        pRoot = tri_pos[:, iC, :]          # (F, 3)
        pA = tri_pos[:, (iC + 1) % 3, :]  # (F, 3)
        pB = tri_pos[:, (iC + 2) % 3, :]  # (F, 3)
        
        # Compute edge vectors
        vA = pA - pRoot
        vB = pB - pRoot
        
        # Normalize edge vectors
        vAn = vA / (torch.norm(vA, dim=1, keepdim=True) + pos_eps)
        vBn = vB / (torch.norm(vB, dim=1, keepdim=True) + pos_eps)
        
        # Compute face area
        area_normal = torch.cross(vA, vB, dim=1)
        face_area = 0.5 * torch.norm(area_normal, dim=1)
        
        # Compute face normal
        normal = area_normal / (torch.norm(area_normal, dim=1, keepdim=True) + pos_eps)
        
        # Compute outer product of normal: normal[:, :, None] @ normal[:, None, :]
        # Result shape: (F, 3, 3)
        outer = torch.einsum('ij,ik->ijk', normal, normal)
        
        # Reshape to (F, 9)
        outer_flat = outer.reshape(F, 9)
        
        # Scatter contrib to vert_normal_covariance_sum
        vert_normal_covariance_sum.index_add_(0, tris[:, iC], outer_flat)
        
        # Scatter face_area / 3. to vert_area
        vert_area.index_add_(0, tris[:, iC], face_area / 3.0)
        
        # Scatter ones to vert_degree
        vert_degree.index_add_(0, tris[:, iC], torch.ones(F, dtype=torch.int32, device=tri_pos.device))
        
    # Reshape vert_normal_covariance_sum to (V, 3, 3)
    cov_matrix = vert_normal_covariance_sum.reshape(num_vertices, 3, 3)
    
    # Add REL_EPS * Identity matrix
    identity = torch.eye(3, device=tri_pos.device)
    cov_matrix += rel_eps * identity
    
    # Compute min eigenvalues
    eigvals = torch.linalg.eigvals(cov_matrix)
    min_eigvals = torch.min(torch.abs(eigvals), dim=1).values
    
    # Mask out degree-3 vertices
    mask = (vert_degree == 3)
    vert_area = vert_area.clone()
    vert_area[mask] = 0.0
    
    # Normalize vert_area
    sum_area = torch.sum(vert_area)
    # Avoid division by zero if sum_area is 0
    if sum_area > pos_eps:
        vert_area = vert_area * (num_vertices / sum_area)
    else:
        vert_area = torch.zeros_like(vert_area)
        
    # Return final loss
    loss = vert_area * min_eigvals
    
    return loss
```

**Edge Cases and Pitfalls:**
- **Degree-3 Vertices:** Vertices with exactly 3 incident triangles are masked out (loss set to 0) because they form a rigid local structure that is inherently developable or singular in this metric [S2, unofficial].
- **Numerical Stability:** `REL_EPS` ($10^{-6}$) is added to the covariance matrix to prevent singular eigenvalue decomposition [S2, unofficial].
- **Normalization:** The area weighting is normalized by the total vertex area to ensure scale invariance, with `POS_EPS` guarding against division by zero [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Effectively enforces sheet-metal-like manufacturability constraints in differentiable optimization [S1].
- **Limitations:** Progressively increasing the regularization weight from 0 to 100 causes a slight degradation in reconstruction quality, though flexible extraction methods suffer a significantly smaller drop in geometric quality than alternatives like Marching Cubes or DMTet [S1].
- **When to use:** When the target mesh must be manufacturable from flat sheets (e.g., laser cutting, bending) [S1].
- **When not to use:** Not given in the sources.

## Background
The Developability Regularizer was introduced by Stein et al. in 2018 [S1]. It is based on the concept that a surface is developable if it can be isometrically mapped to a plane, which corresponds to zero Gaussian curvature [G]. In the context of mesh optimization, this is approximated by minimizing the smallest eigenvalue of the covariance matrix of face normals at each vertex [S1]. The term is used in modern differentiable rendering pipelines, such as FlexiCubes, to guide mesh extraction towards manufacturable shapes [S1].

## Sources
[S1] Flexible Isosurface Extraction for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2308.05371v1, fetched 2026-10-26
[S2] GitHub - nv-tlabs/FlexiCubes, https://github.com/nv-tlabs/FlexiCubes, fetched 2026-10-27 (unofficial)

# UV-to-Space Jacobian Computation

Also called: Mesh UV Jacobian, Surface Jacobian Computation, UV-to-Space Jacobian Computation via Least Squares

## Overview
This method computes the Jacobian matrix mapping differential changes in 2D UV texture space to the corresponding 3D space for each Gaussian primitive, based on the geometry of the underlying mesh triangles [S1, unofficial]. It differs from standard analytical Jacobians by explicitly solving for the mapping between the parametric UV domain and the embedded 3D domain using a least-squares formulation [S1, unofficial].

## How it works
**Inputs:**
- `train_iter`: Current training iteration number.
- `args.j_uv_st_warmup`: Warmup iteration threshold for UV Jacobian computation.
- `scaling`: Tensor of shape `(B, N, 3)` containing the scaling factors for $N$ Gaussians in batch $B$.
- `rot`: Tensor of shape `(B, N, 4)` containing the quaternion rotations for $N$ Gaussians in batch $B$.
- `mesh_faces`: Tensor of shape `(M, 3)` containing vertex indices for $M$ mesh triangles.
- `mesh_uvfaces`: Tensor of shape `(M, 3)` containing UV vertex indices for $M$ mesh triangles.
- `triangle_idx`: Tensor of shape `(N,)` mapping each Gaussian to a specific mesh triangle index.
- `verts_pos`: Tensor of shape `(V, 3)` containing 3D positions of mesh vertices.
- `uv_pos`: Tensor of shape `(V_uv, 2)` containing 2D UV coordinates of mesh vertices.

**Outputs:**
- `J_uv_st`: Tensor of shape `(B, N, 2, 2)` representing the UV-to-space Jacobian for each Gaussian.

**Data Structures:**
- The method assumes access to a function `build_scaling_rotation(scaling, rot)` which converts the scaling vector and rotation quaternion into a $3 \times 3$ scaling-rotation matrix $L$ [S1, unofficial].

**Steps:**
1. **Warmup Check:** If `train_iter < args.j_uv_st_warmup`, return a zero tensor of shape `(B, N, 2, 2)` [S1, unofficial].
2. **Triangle Mapping:** For each batch item, map each Gaussian to its associated mesh triangle using `triangle_idx` [S1, unofficial].
3. **Vertex Extraction:** Retrieve the vertex indices for the three corners of each triangle from `mesh_faces` and `mesh_uvfaces` using the mapped triangle indices [S1, unofficial].
4. **Coordinate Retrieval:** Get the 3D positions $P_1, P_2, P_3 \in \mathbb{R}^3$ for the vertices from `verts_pos` and the 2D UV coordinates $UV_1, UV_2, UV_3 \in \mathbb{R}^2$ from `uv_pos` [S1, unofficial].
5. **Scaling-Rotation Matrix:** Construct the local scaling-rotation matrix $L \in \mathbb{R}^{3 \times 3}$ for the Gaussian using `build_scaling_rotation(scaling[i], rot[i])` [S1, unofficial].
6. **UV Jacobian ($J_{uv}$):** Compute the $2 \times 2$ matrix representing the change in UV space across the triangle:
   $$ J_{uv} = \begin{bmatrix} UV_2 - UV_1 & UV_3 - UV_1 \end{bmatrix} $$
   In code, this is `torch.stack((uv2-uv1, uv3-uv1), dim=-1)` resulting in shape `(N, 2, 2)` per batch item [S1, unofficial].
7. **3D Triangle Jacobian ($J_{tri}$):** Compute the $3 \times 2$ matrix representing the change in 3D space across the triangle:
   $$ J_{tri} = \begin{bmatrix} P_2 - P_1 & P_3 - P_1 \end{bmatrix} $$
   In code, this is `torch.stack((v2-v1, v3-v1), dim=-1)` resulting in shape `(N, 3, 2)` per batch item [S1, unofficial].
8. **Space Jacobian Subset ($J_{st}$):** Extract the first two columns of the scaling-rotation matrix $L$, which correspond to the transformation of the tangent plane basis vectors:
   $$ J_{st} = L[:, :, :2] $$
   This results in a $3 \times 2$ matrix [S1, unofficial].
9. **Least Squares Solution:** Solve for the matrix $X$ that maps the 3D triangle edges to the transformed space edges using the least squares solver:
   $$ J_{tri} X = J_{st} $$
   The equation is solved as `torch.linalg.lstsq(J_tri, J_st).solution` [S1, unofficial]. The pseudoinverse (`pinv`) is an alternative but `lstsq` is preferred for numerical stability and speed [S1, unofficial]. The result $X$ has shape `(N, 2, 2)` [S1, unofficial].
10. **Final Jacobian ($J_{uv\_st}$):** Compute the final UV-to-space Jacobian by combining the UV geometry and the solved mapping:
    $$ J_{uv\_st} = J_{uv} X $$
    This results in a $2 \times 2$ matrix [S1, unofficial].
11. **Transposition:** Transpose $J_{uv\_st}$ to shape `(N, 2, 2)` via `permute(0, 2, 1)` to swap the last two dimensions [S1, unofficial].
12. **Aggregation:** Stack the results for all Gaussians in the batch and return the final tensor [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_uv_to_space_jacobian(
    train_iter, 
    j_uv_st_warmup, 
    scaling, 
    rot, 
    mesh_faces, 
    mesh_uvfaces, 
    triangle_idx, 
    verts_pos, 
    uv_pos
):
    """
    Computes the UV-to-Space Jacobian for 3D Gaussians bound to a mesh.
    
    Args:
        train_iter: int, current training iteration.
        j_uv_st_warmup: int, warmup threshold.
        scaling: Tensor (B, N, 3), Gaussian scales.
        rot: Tensor (B, N, 4), Gaussian rotations (quaternions).
        mesh_faces: Tensor (M, 3), vertex indices for mesh triangles.
        mesh_uvfaces: Tensor (M, 3), UV vertex indices for mesh triangles.
        triangle_idx: Tensor (N,), triangle index for each Gaussian.
        verts_pos: Tensor (V, 3), 3D vertex positions.
        uv_pos: Tensor (V_uv, 2), 2D UV vertex positions.
        
    Returns:
        Tensor (B, N, 2, 2), the UV-to-space Jacobian.
    """
    B, N = scaling.shape[0], scaling.shape[1]
    
    # Step 1: Warmup check
    if train_iter < j_uv_st_warmup:
        return torch.zeros((B, N, 2, 2), device=scaling.device)

    J_uv_st_all = []
    
    for i in range(B):
        # Step 2: Map Gaussians to triangles
        verts_idx = mesh_faces[triangle_idx] # (N, 3)
        uvs_idx = mesh_uvfaces[triangle_idx] # (N, 3)
        
        # Step 3 & 4: Extract vertex positions and UVs
        v1 = verts_pos[verts_idx[:, 0]] # (N, 3)
        v2 = verts_pos[verts_idx[:, 1]]
        v3 = verts_pos[verts_idx[:, 2]]
        
        uv1 = uv_pos[uvs_idx[:, 0]] # (N, 2)
        uv2 = uv_pos[uvs_idx[:, 1]]
        uv3 = uv_pos[uvs_idx[:, 2]]
        
        # Step 5: Build Scaling-Rotation Matrix L
        L = build_scaling_rotation(scaling[i], rot[i]) # (N, 3, 3)
        
        # Step 6: Compute UV Jacobian J_uv
        J_uv = torch.stack((uv2 - uv1, uv3 - uv1), dim=-1) # (N, 2, 2)
        
        # Step 7: Compute 3D Triangle Jacobian J_tri
        J_tri = torch.stack((v2 - v1, v3 - v1), dim=-1) # (N, 3, 2)
        
        # Step 8: Extract first two columns of L
        J_st = L[:, :, :2] # (N, 3, 2)
        
        # Step 9: Solve least squares for each Gaussian
        # Solves J_tri @ X = J_st
        X = torch.linalg.lstsq(J_tri, J_st).solution # (N, 2, 2)
        
        # Step 10: Compute Final Jacobian J_uv_st = J_uv @ X
        J_uv_st = J_uv @ X # (N, 2, 2)
        
        # Step 11: Transpose
        J_uv_st = J_uv_st.permute(0, 2, 1) # (N, 2, 2)
        J_uv_st_all.append(J_uv_st)
        
    # Step 12: Aggregation
    return torch.stack(J_uv_st_all) # (B, N, 2, 2)

def build_scaling_rotation(scaling, rot):
    """
    Standard 3D Gaussian Splatting conversion from scale and quaternion to 3x3 matrix.
    """
    # Normalize quaternions
    rot = rot / rot.norm(dim=-1, keepdim=True)
    
    # Convert quaternion to rotation matrix
    q0, q1, q2, q3 = rot[..., 0], rot[..., 1], rot[..., 2], rot[..., 3]
    
    R = torch.stack([
        1 - 2*(q2**2 + q3**2), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2),
        2*(q1*q2 + q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 - q0*q1),
        2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1**2 + q2**2)
    ], dim=-1).reshape(rot.shape[0], rot.shape[1], 3, 3)
    
    # Apply scaling
    S = torch.diag_embed(scaling)
    L = torch.matmul(R, S)
    
    return L
```

**Parameters:**
- `j_uv_st_warmup`: Number of iterations to skip UV Jacobian computation. Typical value: Not given in the sources.
- `lstsq` solver: Preferred over `pinv` for numerical stability and speed [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Warmup Phase:** During the warmup phase, the Jacobian is explicitly returned as a zero tensor of shape `(B, N, 2, 2)` [S1, unofficial].
- **Numerical Stability:** Using `torch.linalg.pinv` instead of `torch.linalg.lstsq` is discouraged due to lower numerical stability and slower performance [S1, unofficial].
- **Degenerate Triangles:** If the mesh triangle is degenerate (e.g., collinear vertices), `J_tri` will be rank-deficient, leading to an ill-posed least squares problem. Not given in the sources.
- **UV Mismatch:** The method assumes that the UV indices (`mesh_uvfaces`) correctly correspond to the 3D vertex indices (`mesh_faces`) [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] KelianB/GTAvatar, https://github.com/KelianB/GTAvatar, fetched 2026-11-03 (unofficial)

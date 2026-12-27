# DeltaMic Fourier Mesh NUFT

Also called: DeltaMic Mesh NUFT, Fourier Mesh Non-Uniform Fast Fourier Transform

## Overview
DeltaMic Fourier Mesh NUFT computes the Fourier transform of a piecewise linear function defined on a triangle mesh by integrating over the mesh surface using analytical closed-form solutions for triangle contributions in the frequency domain [S1, unofficial]. It operates directly on mesh geometry (vertices and faces) rather than a voxelized volume [S1, unofficial].

## How it works
**Inputs:**
- `nodes`: A 2D tensor of shape $(N_v, 3)$ storing the 3D coordinates of each vertex [S1, unofficial].
- `tris`: A 2D tensor of shape $(N_t, 3)$ storing the indices of the three vertices for each triangle [S1, unofficial].
- `faces_coeff`: A 1D tensor of shape $(N_t)$ storing coefficients for each face [S1, unofficial].
- `box_shape`: A tuple $(n_0, n_1, n_2)$ defining the resolution of the output frequency grid [S1, unofficial].
- `box_size`: A scalar or 1D tensor representing the spatial extent denominator for frequency coordinate calculation [S1, unofficial].

**Outputs:**
- `ftmesh_list`: A 1D tensor of complex numbers storing the Fourier transform values for each frequency point in the grid [S1, unofficial].

**Data Structures:**
- `trisar`: A 1D tensor of shape $(N_t)$ storing the weighted area of each triangle [S1, unofficial].
- `edgenor`: A 3D tensor of shape $(N_t, 3, 3)$ storing edge normals for each triangle [S1, unofficial].
- `gradmeshar`: A 2D tensor of shape $(N_v, 3)$ accumulating vertex gradients [S1, unofficial].

**Parameters:**
- `Seps`: A threshold value for detecting degenerate triangles in the frequency domain (when projected vertex differences are near zero) [S1, unofficial]. Typical value not specified in sources [S1, unofficial].

**Steps:**

1.  **Compute Frequency Grid Coordinates:**
    For each dimension $d \in \{0, 1, 2\}$ and index $k \in \{0, \dots, n_d-1\}$, compute the spatial frequency coordinate $\xi_d$:
    $$ \xi_d = \frac{2k - (n_d - 1)}{\text{box\_size}[d]} \pi $$
    This creates a grid of frequency points $(\xi_0, \xi_1, \xi_2)$ [S1, unofficial].

2.  **Precompute Triangle Geometry:**
    For each triangle $t$ with vertices $v_0, v_1, v_2$ (indices from `tris[t]`):
    a. Compute the unit normal vector:
       $$ \mathbf{n}_t = \frac{(v_1 - v_0) \times (v_2 - v_0)}{\|(v_1 - v_0) \times (v_2 - v_0)\|} $$
    b. Compute the weighted area contribution:
       $$ \text{trisar}[t] = 0.5 \cdot \|(v_1 - v_0) \times (v_2 - v_0)\| \cdot \text{faces\_coeff}[t] $$
    c. Compute edge normals for the triangle:
       $$ \text{edgenor}[t][0] = (v_2 - v_1) \times \mathbf{n}_t \cdot \text{faces\_coeff}[t] $$
       $$ \text{edgenor}[t][1] = (v_0 - v_2) \times \mathbf{n}_t \cdot \text{faces\_coeff}[t] $$
       $$ \text{edgenor}[t][2] = (v_1 - v_0) \times \mathbf{n}_t \cdot \text{faces\_coeff}[t] $$
       [S1, unofficial].

3.  **Accumulate Vertex Gradients:**
    Initialize `gradmeshar` to zeros. For each triangle $t$:
    $$ \text{gradmeshar}[v_0] \ -= \ \frac{\text{edgenor}[t][0]}{2} $$
    $$ \text{gradmeshar}[v_1] \ -= \ \frac{\text{edgenor}[t][1]}{2} $$
    $$ \text{gradmeshar}[v_2] \ -= \ \frac{\text{edgenor}[t][2]}{2} $$
    [S1, unofficial].

4.  **Compute Fourier Transform:**
    Initialize `ftmesh_list` to zeros. Iterate over each frequency point $(\xi_0, \xi_1, \xi_2)$ and each triangle $t$:
    a. Project triangle vertices onto the frequency direction $\boldsymbol{\xi} = (\xi_0, \xi_1, \xi_2)$:
       $$ x_{ia} = v_a \cdot \boldsymbol{\xi}, \quad x_{ib} = v_b \cdot \boldsymbol{\xi}, \quad x_{ic} = v_c \cdot \boldsymbol{\xi} $$
       where $a,b,c$ are the indices of the triangle's vertices [S1, unofficial].
    b. Compute the Fourier contribution $F_t(\boldsymbol{\xi})$ using the analytical formula:
       Let $\xi_{ab} = x_{ib} - x_{ia}$, $\xi_{bc} = x_{ic} - x_{ib}$, $\xi_{ca} = x_{ia} - x_{ic}$ [S1, unofficial].
       Let $e_{ix} = \exp(-i x_{ix})$ for $x \in \{a, b, c\}$ [S1, unofficial].
       
       Handle degenerate cases based on `Seps`:
       - **Case 1: Degenerate (two or more edge differences $< \text{Seps}$):**
         Use the centroid formula:
         $$ x_d = \frac{x_{ia} + x_{ib} + x_{ic}}{3} $$
         $$ F_t(\boldsymbol{\xi}) = \frac{\exp(-i x_d)}{2} $$
       - **Case 2: Exactly one edge difference $< \text{Seps}$ (e.g., $\xi_{ab}$):**
         Use the midpoint formula:
         $$ x_d = \frac{x_{ia} + x_{ib}}{2} $$
         $$ e_{id} = \exp(-i x_d) $$
         $$ F_t(\boldsymbol{\xi}) = \frac{i e_{id} + \frac{e_{id} - e_{ic}}{x_d}}{x_d} $$
         Permute indices cyclically for $\xi_{bc}$ or $\xi_{ca}$ [S1, unofficial].
       - **Case 3: Non-degenerate:**
         $$ F_t(\boldsymbol{\xi}) = \frac{e_{ia}}{\xi_{ab} \xi_{ca}} + \frac{e_{ib}}{\xi_{bc} \xi_{ab}} + \frac{e_{ic}}{\xi_{ca} \xi_{bc}} $$
       
    c. Accumulate the result into `ftmesh_list` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def deltamic_fourier_mesh_nuft(nodes, tris, faces_coeff, box_shape, box_size, Seps=1e-6):
    """
    Compute Fourier transform of a piecewise linear function on a triangle mesh.
    
    Args:
        nodes: (N_v, 3) tensor of vertex coordinates.
        tris: (N_t, 3) tensor of vertex indices for each triangle.
        faces_coeff: (N_t,) tensor of face coefficients.
        box_shape: tuple (n0, n1, n2) of frequency grid dimensions.
        box_size: (3,) tensor or scalar representing the spatial extent denominator.
        Seps: threshold for degenerate frequency projections.
        
    Returns:
        ftmesh_list: (n0*n1*n2,) complex tensor.
    """
    N_v, N_t = nodes.shape[0], tris.shape[0]
    n0, n1, n2 = box_shape
    
    # 1. Compute frequency grid coordinates
    box_size = torch.as_tensor(box_size, dtype=nodes.dtype, device=nodes.device)
    if box_size.ndim == 0:
        box_size = box_size.expand(3)
    freq_coords = []
    for d, n in enumerate(box_shape):
        k = torch.arange(n, device=nodes.device)
        xi = (2 * k - (n - 1)) * torch.pi / box_size[d]
        freq_coords.append(xi)
    xi0, xi1, xi2 = torch.meshgrid(freq_coords[0], freq_coords[1], freq_coords[2], indexing='ij')
    xi0, xi1, xi2 = xi0.flatten(), xi1.flatten(), xi2.flatten()
    num_freqs = len(xi0)
    
    ftmesh_list = torch.zeros(num_freqs, dtype=torch.complex128, device=nodes.device)
    
    # 2. Precompute triangle geometry
    v0 = nodes[tris[:, 0]]
    v1 = nodes[tris[:, 1]]
    v2 = nodes[tris[:, 2]]
    
    cross = torch.cross(v1 - v0, v2 - v0)
    norms = torch.norm(cross, dim=1, keepdim=True)
    norms = torch.clamp(norms, min=1e-9)
    unit_normals = cross / norms
    
    trisar = 0.5 * norms.squeeze() * faces_coeff
    
    edgenor_0 = torch.cross(v2 - v1, unit_normals) * faces_coeff.unsqueeze(1)
    edgenor_1 = torch.cross(v0 - v2, unit_normals) * faces_coeff.unsqueeze(1)
    edgenor_2 = torch.cross(v1 - v0, unit_normals) * faces_coeff.unsqueeze(1)
    
    # 3. Accumulate vertex gradients
    gradmeshar = torch.zeros(N_v, 3, dtype=nodes.dtype, device=nodes.device)
    gradmeshar.scatter_add_(0, tris[:, 0].unsqueeze(1).expand(-1, 3), -edgenor_0 / 2)
    gradmeshar.scatter_add_(0, tris[:, 1].unsqueeze(1).expand(-1, 3), -edgenor_1 / 2)
    gradmeshar.scatter_add_(0, tris[:, 2].unsqueeze(1).expand(-1, 3), -edgenor_2 / 2)
    
    # 4. Compute Fourier Transform
    for f_idx in range(num_freqs):
        xi = torch.tensor([xi0[f_idx], xi1[f_idx], xi2[f_idx]], dtype=nodes.dtype, device=nodes.device)
        
        xia = torch.sum(v0 * xi, dim=1)
        xib = torch.sum(v1 * xi, dim=1)
        xic = torch.sum(v2 * xi, dim=1)
        
        xiab = xib - xia
        xibc = xic - xib
        xica = xia - xic
        
        emia = torch.exp(-1j * xia)
        emib = torch.exp(-1j * xib)
        emic = torch.exp(-1j * xic)
        
        deg_count = (torch.abs(xiab) < Seps).int() + (torch.abs(xibc) < Seps).int() + (torch.abs(xica) < Seps).int()
        
        ft_tri = torch.zeros(N_t, dtype=torch.complex128, device=nodes.device)
        
        # Non-degenerate
        non_degen = deg_count == 0
        ft_tri[non_degen] = (
            emia[non_degen] / (xiab[non_degen] * xica[non_degen]) +
            emib[non_degen] / (xibc[non_degen] * xiab[non_degen]) +
            emic[non_degen] / (xica[non_degen] * xibc[non_degen])
        )
        
        # Degenerate: centroid (>=2 edges)
        centroid_mask = deg_count >= 2
        if torch.any(centroid_mask):
            xd = (xia[centroid_mask] + xib[centroid_mask] + xic[centroid_mask]) / 3.0
            ft_tri[centroid_mask] = torch.exp(-1j * xd) / 2.0
            
        # Degenerate: one edge
        mask_ab = (torch.abs(xiab) < Seps) & (deg_count == 1)
        if torch.any(mask_ab):
            xd = (xia[mask_ab] + xib[mask_ab]) / 2.0
            eid = torch.exp(-1j * xd)
            ft_tri[mask_ab] = (1j * eid + (eid - emic[mask_ab]) / xd) / xd
            
        mask_bc = (torch.abs(xibc) < Seps) & (deg_count == 1)
        if torch.any(mask_bc):
            xd = (xib[mask_bc] + xic[mask_bc]) / 2.0
            eid = torch.exp(-1j * xd)
            ft_tri[mask_bc] = (1j * eid + (eid - emia[mask_bc]) / xd) / xd
            
        mask_ca = (torch.abs(xica) < Seps) & (deg_count == 1)
        if torch.any(mask_ca):
            xd = (xic[mask_ca] + xia[mask_ca]) / 2.0
            eid = torch.exp(-1j * xd)
            ft_tri[mask_ca] = (1j * eid + (eid - emib[mask_ca]) / xd) / xd
            
        ftmesh_list[f_idx] = torch.sum(trisar * ft_tri)
        
    return ftmesh_list
```

## Operating characteristics

## Background

## Sources
[S1] VirtualEmbryo/deltaMic, https://github.com/VirtualEmbryo/deltaMic, fetched 2026-11-08 (unofficial)

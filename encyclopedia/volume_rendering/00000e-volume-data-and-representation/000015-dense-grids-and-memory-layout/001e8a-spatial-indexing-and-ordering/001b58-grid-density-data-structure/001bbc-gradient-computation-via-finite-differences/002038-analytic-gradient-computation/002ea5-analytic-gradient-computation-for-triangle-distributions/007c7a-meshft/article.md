# MeshFT

Also called: Fourier transform of a triangulated surface, meshFT

## Overview
MeshFT computes the 3D Fourier transform of a closed triangulated surface mesh [S1, unofficial]. It uses a differentiable analytic formulation for triangulated surfaces, combined with a narrow-band filtering scheme that restricts computation to physically meaningful frequencies defined by an Optical Transfer Function (OTF), thereby reducing runtime without loss of accuracy [S1, unofficial].

## How it works
**Inputs:**
- `Verts`: Vertex positions, shape $(N_v, 3)$ [S1, unofficial].
- `Faces`: Face indices, shape $(N_f, 3)$ [S1, unofficial].
- `box_size`: Spatial extent of the mesh bounding box, shape $(3, 2)$, where each row is $[min, max]$ for $x, y, z$ dimensions [S1, unofficial].
- `box_shape`: Resolution of the output Fourier grid, shape $(3,)$, e.g., $[x_{res}, y_{res}, z_{res}]$ in voxels [S1, unofficial].
- `OTF`: Optical Transfer Function, a complex tensor of shape `box_shape` defining the frequency response. If `None`, defaults to ones [S1, unofficial].
- `narrowband_thresh`: Threshold for OTF magnitude to determine which frequency components are computed. Default $0.01$ [S1, unofficial].

**Outputs:**
- `ftmesh`: The 3D Fourier transform of the mesh, shape `box_shape` [S1, unofficial].

**Data Structures:**
- Frequency grids `xi0`, `xi1`, `xi2`: 1D arrays of length $n_0, n_1, n_2$ respectively [S1, unofficial].
- Active frequency masks: Boolean tensors identifying grid points where $|OTF| > \text{narrowband\_thresh}$ [S1, unofficial].
- Region masks `R1` through `R5`: Boolean tensors indicating which analytic formula applies to each frequency-triangle pair based on edge phase differences [S1, unofficial].

**Steps:**

1.  **Compute Spatial Frequency Grids:**
    For dimensions $n_0, n_1, n_2$ and box sizes $s_0, s_1, s_2$ (where $s_i = \pi / (\max_i - \min_i)$), compute indices $K_n = 2 \cdot \text{arange}(n) - (n-1)$ [S1, unofficial]. Then $\xi = K_n \cdot s$ [S1, unofficial].

2.  **Identify Active Frequencies:**
    Identify active frequency grid points where $|OTF| > \text{narrowband\_thresh}$ [S1, unofficial]. Extract corresponding coordinates $N\_Grid\xi_0, N\_Grid\xi_1, N\_Grid\xi_2$ [S1, unofficial].

3.  **Compute Phase Terms:**
    For each active frequency and each triangle vertex, compute:
    $$ x_{iv} = N\_Grid\xi_0 \otimes \text{Verts}[:,0] + N\_Grid\xi_1 \otimes \text{Verts}[:,1] + N\_Grid\xi_2 \otimes \text{Verts}[:,2] $$
    Compute $e^{ix_{iv}} = \exp(-1j \cdot x_{iv})$ [S1, unofficial].

4.  **Compute Edge Phase Differences:**
    Let $x_{ia}, x_{ib}, x_{ic}$ be the phase terms for vertices 0, 1, 2 of the triangle [S1, unofficial].
    Compute differences:
    $$ x_{ia} = x_{iv}[:,v_0], \quad x_{ib} = x_{iv}[:,v_1], \quad x_{ic} = x_{iv}[:,v_2] $$
    $$ x_{iab} = x_{ib} - x_{ia}, \quad x_{ibc} = x_{ic} - x_{ib}, \quad x_{ica} = x_{ia} - x_{ic} $$
    Compute corresponding exponentials $e^{ix_{ia}}, e^{ix_{ib}}, e^{ix_{ic}}$ from $e^{ix_{iv}}$ [S1, unofficial].

5.  **Resolve Mutually Exclusive Regions:**
    Create masks $C_1, C_2, C_3, C_4$ based on edge differences being close to zero (see Pitfalls) [S1, unofficial].
    Resolve regions $R_1$ through $R_5$:
    $$ R_1 = C_1 $$
    $$ R_2 = C_2 \cdot (1 - R_1) $$
    $$ R_3 = C_3 \cdot (1 - R_2) \cdot (1 - R_1) $$
    $$ R_4 = C_4 \cdot (1 - R_3) \cdot (1 - R_2) \cdot (1 - R_1) $$
    $$ R_5 = \text{ones} \cdot (1 - R_4) \cdot (1 - R_3) \cdot (1 - R_2) \cdot (1 - R_1) $$
    Convert to boolean [S1, unofficial].

6.  **Compute Grid Results:**
    Compute `Grid_results` for each region [S1, unofficial]:
    - **R1** (all edges small):
      $$ \frac{\exp(-1j \cdot (x_{ia} + x_{ib} + x_{ic}) / 3)}{2} $$
    - **R2** ($x_{iab}$ small):
      $$ \frac{1j \cdot \exp(-1j \cdot (x_{ia} + x_{ib}) / 2) + \frac{\exp(-1j \cdot (x_{ia} + x_{ib}) / 2) - e^{ix_{ic}}}{(x_{ia} + x_{ib}) / 2 - x_{ic}}}{(x_{ia} + x_{ib}) / 2 - x_{ic}} $$
    - **R3** ($x_{ibc}$ small): Cyclic permutation of R2 [S1, unofficial].
    - **R4** ($x_{ica}$ small): Cyclic permutation of R2 [S1, unofficial].
    - **R5** (general):
      $$ \frac{e^{ix_{ia}}}{x_{iab} \cdot x_{ica}} + \frac{e^{ix_{ib}}}{x_{ibc} \cdot x_{iab}} + \frac{e^{ix_{ic}}}{x_{ica} \cdot x_{ibc}} $$

7.  **Compute Triangle Areas:**
    Compute triangle areas `trisar` and total mesh area `meshar` [S1, unofficial].
    $$ \text{tom} = \frac{2}{\text{meshar}} $$
    Scale `trisar` by `tom` [S1, unofficial]. Compute complex area `trisar_complex = complex(trisar, 0)` [S1, unofficial].

8.  **Compute Final Fourier Transform:**
    Initialize `ftmesh` to zeros [S1, unofficial]. For active grid points:
    $$ \text{ftmesh} = \text{Grid\_results} \otimes \text{trisar\_complex} $$
    (Matrix multiplication over the triangle dimension) [S1, unofficial].

**Pitfalls:**
- Handle near-singular cases where edge differences are close to zero [S1, unofficial]. Use epsilon $\epsilon = 1.19209 \times 10^{-7}$ (float) or $2.22045 \times 10^{-16}$ (double), and $S_{eps} = \sqrt{\epsilon}$ [S1, unofficial].
- Create masks $C_1$ (all three edges $< S_{eps}$), $C_2$ ($x_{iab} \le S_{eps}$), $C_3$ ($x_{ibc} \le S_{eps}$), $C_4$ ($x_{ica} \le S_{eps}$) [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_mesh_ft(verts, faces, box_size, box_shape, otf=None, narrowband_thresh=0.01):
    """
    Compute the 3D Fourier transform of a triangulated surface mesh.
    
    Args:
        verts: Vertex positions, shape (N_v, 3).
        faces: Face indices, shape (N_f, 3).
        box_size: Spatial extent of the mesh bounding box, shape (3, 2).
        box_shape: Resolution of the output Fourier grid, shape (3,).
        otf: Optical Transfer Function, shape box_shape. Defaults to ones.
        narrowband_thresh: Threshold for OTF magnitude.
        
    Returns:
        ftmesh: The 3D Fourier transform of the mesh, shape box_shape.
    """
    # 1. Compute Spatial Frequency Grids
    n0, n1, n2 = box_shape
    s0 = np.pi / (box_size[0, 1] - box_size[0, 0])
    s1 = np.pi / (box_size[1, 1] - box_size[1, 0])
    s2 = np.pi / (box_size[2, 1] - box_size[2, 0])
    
    k0 = (2 * np.arange(n0) - (n0 - 1)) * s0
    k1 = (2 * np.arange(n1) - (n1 - 1)) * s1
    k2 = (2 * np.arange(n2) - (n2 - 1)) * s2
    
    xi0, xi1, xi2 = np.meshgrid(k0, k1, k2, indexing='ij')
    
    # 2. Identify Active Frequencies
    if otf is None:
        otf = np.ones(box_shape, dtype=np.complex128)
    
    active_mask = np.abs(otf) > narrowband_thresh
    if not np.any(active_mask):
        return np.zeros(box_shape, dtype=np.complex128)
    
    active_xi0 = xi0[active_mask]
    active_xi1 = xi1[active_mask]
    active_xi2 = xi2[active_mask]
    
    # 3. Compute Phase Terms
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    
    x_iv0 = active_xi0[:, None] * v0[:, 0][None, :] + \
            active_xi1[:, None] * v0[:, 1][None, :] + \
            active_xi2[:, None] * v0[:, 2][None, :]
            
    x_iv1 = active_xi0[:, None] * v1[:, 0][None, :] + \
            active_xi1[:, None] * v1[:, 1][None, :] + \
            active_xi2[:, None] * v1[:, 2][None, :]
            
    x_iv2 = active_xi0[:, None] * v2[:, 0][None, :] + \
            active_xi1[:, None] * v2[:, 1][None, :] + \
            active_xi2[:, None] * v2[:, 2][None, :]
            
    e_ix_iv0 = np.exp(-1j * x_iv0)
    e_ix_iv1 = np.exp(-1j * x_iv1)
    e_ix_iv2 = np.exp(-1j * x_iv2)
    
    # 4. Compute Edge Phase Differences
    x_ia = x_iv0
    x_ib = x_iv1
    x_ic = x_iv2
    
    x_iab = x_ib - x_ia
    x_ibc = x_ic - x_ib
    x_ica = x_ia - x_ic
    
    e_ix_ia = e_ix_iv0
    e_ix_ib = e_ix_iv1
    e_ix_ic = e_ix_iv2
    
    # 5. Resolve Mutually Exclusive Regions
    eps = 1.19209e-07
    s_eps = np.sqrt(eps)
    
    c1 = (np.abs(x_iab) < s_eps) & (np.abs(x_ibc) < s_eps) & (np.abs(x_ica) < s_eps)
    c2 = np.abs(x_iab) <= s_eps
    c3 = np.abs(x_ibc) <= s_eps
    c4 = np.abs(x_ica) <= s_eps
    
    r1 = c1
    r2 = c2 & (~r1)
    r3 = c3 & (~r2) & (~r1)
    r4 = c4 & (~r3) & (~r2) & (~r1)
    r5 = ~(r4 | r3 | r2 | r1)
    
    # 6. Compute Grid Results
    grid_results = np.zeros((len(active_mask.flat[active_mask]), len(faces)), dtype=np.complex128)
    
    # R1: all edges small
    grid_results[r1] = np.exp(-1j * (x_ia + x_ib + x_ic) / 3)[r1] / 2
    
    # R2: x_iab small
    denom_r2 = (x_ia + x_ib) / 2 - x_ic
    term1_r2 = 1j * np.exp(-1j * (x_ia + x_ib) / 2)
    term2_r2 = (np.exp(-1j * (x_ia + x_ib) / 2) - e_ix_ic) / denom_r2
    grid_results[r2] = (term1_r2 + term2_r2) / denom_r2
    
    # R3: x_ibc small
    denom_r3 = (x_ib + x_ic) / 2 - x_ia
    term1_r3 = 1j * np.exp(-1j * (x_ib + x_ic) / 2)
    term2_r3 = (np.exp(-1j * (x_ib + x_ic) / 2) - e_ix_ia) / denom_r3
    grid_results[r3] = (term1_r3 + term2_r3) / denom_r3
    
    # R4: x_ica small
    denom_r4 = (x_ic + x_ia) / 2 - x_ib
    term1_r4 = 1j * np.exp(-1j * (x_ic + x_ia) / 2)
    term2_r4 = (np.exp(-1j * (x_ic + x_ia) / 2) - e_ix_ib) / denom_r4
    grid_results[r4] = (term1_r4 + term2_r4) / denom_r4
    
    # R5: general
    grid_results[r5] = (e_ix_ia / (x_iab * x_ica) + 
                        e_ix_ib / (x_ibc * x_iab) + 
                        e_ix_ic / (x_ica * x_ibc))[r5]
    
    # 7. Compute Triangle Areas
    cross_prod = np.cross(v1 - v0, v2 - v0)
    trisar = 0.5 * np.linalg.norm(cross_prod, axis=1)
    meshar = np.sum(trisar)
    
    if meshar == 0:
        return np.zeros(box_shape, dtype=np.complex128)
        
    tom = 2 / meshar
    trisar_scaled = trisar * tom
    trisar_complex = trisar_scaled.astype(np.complex128)
    
    # 8. Compute Final Fourier Transform
    ftmesh_active = grid_results @ trisar_complex
    
    ftmesh = np.zeros(box_shape, dtype=np.complex128)
    ftmesh[active_mask] = ftmesh_active
        
    return ftmesh
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** The narrow-band filtering scheme dramatically reduces runtime without loss of accuracy by restricting computation to physically meaningful frequencies defined by the OTF [S1, unofficial].
- **Strengths:** Analytic formulation avoids numerical integration errors; narrow-band filtering improves efficiency; fully differentiable for optimization [S1, unofficial].
- **Limitations:** Requires handling of near-singular cases; performance depends on the number of active frequencies and triangles [S1, unofficial].
- **When to use:** When rendering triangulated surfaces in a frequency domain, especially for microscopy simulations where the OTF is known and narrow-band filtering is applicable [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
MeshFT is based on an original idea of F. Delbary to generate synthetic fluorescence microscopy images from triangle meshes, and was further developed by A. Sinha during his PhD thesis [S1, unofficial]. It is part of the `deltaMic` library, which provides a differentiable rendering pipeline for 3D fluorescence microscopy [S1, unofficial]. The method was presented in the paper "Inverse 3D microscopy rendering for cell shape inference with active mesh" by Ichbiah, Sinha, Delbary, and Turlier at ICCV 2025 [S1, unofficial].

## Sources
[S1] VirtualEmbryo/deltaMic, https://github.com/VirtualEmbryo/deltaMic, fetched 2026-11-08 (unofficial)

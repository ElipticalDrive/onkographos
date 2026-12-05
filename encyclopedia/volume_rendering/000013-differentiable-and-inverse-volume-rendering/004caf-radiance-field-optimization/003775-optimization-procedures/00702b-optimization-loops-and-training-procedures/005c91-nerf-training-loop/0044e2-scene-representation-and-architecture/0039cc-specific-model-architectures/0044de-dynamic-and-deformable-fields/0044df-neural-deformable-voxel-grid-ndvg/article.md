# Neural Deformable Voxel Grid (NDVG)
## Overview
Neural Deformable Voxel Grid (NDVG) is a fast optimization method for dynamic scene view synthesis that replaces heavy Multi-Layer Perceptron (MLP) computations with fast voxel-grid feature interpolation [S1]. It solves the problem of efficiently learning space-time radiance fields from monocular image sequences by integrating voxel-grid optimization with a deformable radiance field framework [S1]. Unlike static scene applications where occlusion is determined solely by viewing direction, NDVG explicitly models occlusion in dynamic scenes, which is determined by both view direction and motion (time) [S1]. It achieves comparable performance to D-NeRF but trains more than 70× faster [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of images $\{I_t\}_{t=1}^T$ with corresponding camera poses $\{T_t\}_{t=1}^T$ from a monocular camera capturing a dynamic scene [S1].
*   **Output:** A rendered color $C(\mathbf{r})$ for a ray $\mathbf{r}$ defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ at a specific time $t$ [S1].

**Data Structures:**
The method uses three primary 3D feature grids and two light-weight MLPs [S1]. All grids are accessed via trilinear interpolation [S1].

1.  **Deformation Feature Grid ($G_d$):**
    *   Layout: Tensor of shape $(N_x, N_y, N_z, N_c)$ [S1].
    *   Content: Stores 3D dynamic features for deformation estimation [S1].
    *   Resolution: Varies by stage (see Parameters) [S1].
2.  **Density Grid ($G_\sigma$):**
    *   Layout: Tensor of shape $(N'_x, N'_y, N'_z)$ [S1].
    *   Content: Stores scalar density values [S1].
    *   Resolution: Varies by stage [S1].
3.  **Color Feature Grid ($G_c$):**
    *   Layout: Tensor of shape $(H', W', D', N'_c)$ [S1].
    *   Content: Stores view-dependent color features [S1].
    *   Resolution: Varies by stage [S1].
4.  **Deformation MLP ($F_{\theta^d_1}$):**
    *   Architecture: 4 layers, width 64 [S1].
    *   Input: Concatenation of positional encoding of $\mathbf{p}$, positional encoding of $t$, and feature $\mathbf{f}^d$ from $G_d$ [S1].
    *   Output: Deformation offset $\Delta \mathbf{p}$ and occlusion weight $w^{occ}$ [S1].
5.  **Canonical MLP ($F_{\theta^c_2}$):**
    *   Architecture: 3 layers, width 128 [S1].
    *   Input: Concatenation of positional encoding of $\mathbf{p}'$, positional encoding of $\mathbf{d}$, and feature $\mathbf{f}^c$ from $G_c$ [S1].
    *   Output: Color $\mathbf{c}$ [S1].

**Positional Encoding:**
Time $t$ and spatial coordinates $\mathbf{p}$ use frequency 5 [S1]. View direction $\mathbf{d}$ uses frequency 4 [S1].

**Algorithm Steps:**

1.  **Ray Sampling:** Sample $K$ points $\{\mathbf{p}_k\}_{k=1}^K$ along the ray $\mathbf{r}$ in the observation space, with inter-sample distances $\{\delta_k\}_{k=1}^K$ [S1].
2.  **Deformation Query (for each $\mathbf{p}_k$ at time $t$):**
    *   Perform trilinear interpolation on $G_d$ to get feature $\mathbf{f}^d_k = \text{interp}(\mathbf{p}_k, G_d)$ [S1].
    *   If $t = t_{can}$ (canonical time), set $\Delta \mathbf{p}_k = \mathbf{0}$ and $w^{occ}_k = 1$ [S1].
    *   Otherwise, input $\mathbf{p}_k$, $t$, and $\mathbf{f}^d_k$ into $F_{\theta^d_1}$ to regress $\Delta \mathbf{p}_k$ and $w^{occ}_k$ [S1].
    *   Compute canonical position: $\mathbf{p}'_k = \mathbf{p}_k + \Delta \mathbf{p}_k$ [S1].
3.  **Canonical Query (for each $\mathbf{p}'_k$):**
    *   **Density:** Perform trilinear interpolation on $G_\sigma$: $\sigma_{raw} = \text{interp}(\mathbf{p}'_k, G_\sigma)$. Apply softplus activation: $\sigma_k = \text{softplus}(\sigma_{raw})$ [S1].
    *   **Color:** Perform trilinear interpolation on $G_c$ to get feature $\mathbf{f}^c_k = \text{interp}(\mathbf{p}'_k, G_c)$ [S1]. Input $\mathbf{p}'_k$, $\mathbf{d}$, and $\mathbf{f}^c_k$ into $F_{\theta^c_2}$ to get color $\mathbf{c}_k$ [S1].
4.  **Occlusion Filtering:**
    *   Apply occlusion mask: $\sigma'_k = \sigma_k \times w^{occ}_k$ and $\mathbf{c}'_k = \mathbf{c}_k \times w^{occ}_k$ [S1].
    *   If a point is empty in observation space but maps to an occupied location in canonical space, $w^{occ}$ becomes 0 to prevent artifacts [S1].
5.  **Volume Rendering:**
    *   Compute transmittance $T_k = \exp(-\sum_{j=1}^{k-1} \sigma'_j \delta_j)$ [S1].
    *   Compute opacity $\alpha_k = 1 - \exp(-\sigma'_k \delta_k)$ [S1].
    *   Render color: $C(\mathbf{r}) = \sum_{k=1}^K T_k \alpha_k \mathbf{c}'_k$ [S1].

**Formulas:**
*   **Photometric Loss:** $L_{\text{photo}} = \frac{1}{|\mathcal{R}|} \sum_{r \in \mathcal{R}} \| \hat{C}(r) - C(r) \|_2^2$, where $\mathcal{R}$ is the set of rays sampled in one batch [S1].
*   **Deformation L1 Regularization:** $L_{d\_norm} = \frac{1}{|\mathcal{R}|} \sum_{r \in \mathcal{R}} \sum_{i=1}^{K} \| \Delta \mathbf{p}_i \|_1$, where $i$ indexes sampled points on ray $r$ [S1].
*   **Total Variation Loss on Deformation Grid:** $L_{d\_tv} = \frac{1}{|\mathcal{V}|} \sum_{\mathbf{v} \in \mathcal{V}} \sum_{c \in [N_c]} \sqrt{\Delta_x^2(\mathbf{v},c) + \Delta_y^2(\mathbf{v},c) + \Delta_z^2(\mathbf{v},c)}$, where $\Delta_x^2(\mathbf{v},c)$ is the squared difference between the $c$-th element in voxel $\mathbf{v}(i,j,k)$ and voxel $\mathbf{v}(i+1,j,k)$ [S1].
*   **Total Loss:** $L = L_{\text{photo}} + w_{ptc} L_{ptc} + w_{bg} L_{bg} + w_{d\_norm} L_{d\_norm} + w_{d\_tv} L_{d\_tv}$, where $w$ terms are balancing weights [S1].

**Parameters:**
*   **Deformation MLP:** 4 layers, width 64 [S1].
*   **Canonical MLP:** 3 layers, width 128 [S1].
*   **Coarse Stage Grid Voxel Count:** Deformation module 1,664k voxels; Canonical module 1,024k voxels [S1].
*   **Fine Stage Grid Voxel Count:** Deformation module $190^3$ voxels; Canonical module $160^3$ voxels [S1].
*   **Coarse Stage Color Grid Dimension:** 3 (RGB) [S1].
*   **Training Iterations (Full Res):** 10k for coarse stage, 20k for fine stage [S1].
*   **Training Iterations (Half Res):** 5k for coarse stage, 10k for fine stage [S1].
*   **Positional Encoding Frequency:** 5 for position and time, 4 for direction [S1].
*   **Optimizer:** Adam [S1].
*   **Rays per Iteration:** 8,192 [S1].

**Edge Cases and Pitfalls:**
*   **Occlusion Artifacts:** If an empty point in observation space is static ($\Delta \mathbf{p}=0$) but maps to an occupied location in canonical space, it retrieves non-zero density/color, causing artifacts [S1].
*   **Inefficient 4D Grid:** Directly storing offsets in a 4D feature grid (3 for $\mathbf{p}$, 1 for $t$) is inefficient [S1].
*   **Resolution Sensitivity:** Deformation is more sensitive to resolution than radiance (density and color) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def positional_encoding(x, freq):
    """Standard positional encoding returning a tensor."""
    # x: (N, D) tensor
    # Returns: (N, D * 2 * freq) tensor
    pe = torch.cat([torch.sin(x * (2**i)) for i in range(freq)], dim=-1)
    pe = torch.cat([pe, torch.cos(x * (2**i)) for i in range(freq)], dim=-1)
    return pe

def trilinear_interpolate(grid, coords):
    """Trilinear interpolation using normalized coordinates."""
    # grid: (H, W, D, C) tensor
    # coords: (N, 3) tensor in normalized space [-1, 1]
    # grid_sample expects (N, C, D, H, W) and grid of shape (N, H_out, W_out, D_out, 3)
    grid_perm = grid.permute(3, 2, 0, 1).unsqueeze(0) # (1, C, D, H, W)
    coords_4d = coords.unsqueeze(0).unsqueeze(0) # (1, 1, 1, 3)
    out = F.grid_sample(grid_perm, coords_4d, align_corners=True, mode='trilinear')
    return out.squeeze(0).squeeze(0).squeeze(0) # (N, C)

def ndvg_forward(p, t, d, G_d, G_sigma, G_c, F_d, F_c, t_can, freq_pos=5, freq_dir=4):
    """
    Forward pass for NDVG.
    p: (N, 3) query points in observation space
    t: (N,) time instances
    d: (N, 3) view directions
    G_d: (Nx, Ny, Nz, Nc) deformation grid
    G_sigma: (Nx', Ny', Nz') density grid
    G_c: (H', W', D', Nc') color grid
    F_d: Deformation MLP (4 layers, width 64)
    F_c: Canonical MLP (3 layers, width 128)
    """
    # 1. Positional Encoding
    pe_p = positional_encoding(p, freq_pos)
    pe_t = positional_encoding(t.unsqueeze(1), freq_pos).squeeze(1)
    pe_d = positional_encoding(d, freq_dir)
    
    # 2. Deformation Module
    f_d = trilinear_interpolate(G_d, p)
    input_d = torch.cat([pe_p, pe_t, f_d], dim=-1)
    
    # Forward through deformation MLP
    # Output: (N, 3) for delta_p, (N, 1) for w_occ
    delta_p, w_occ = F_d(input_d)
    
    # If at canonical time, offset is zero and occlusion is 1
    is_canonical = (t == t_can)
    delta_p = torch.where(is_canonical.unsqueeze(1).expand_as(delta_p), torch.zeros_like(delta_p), delta_p)
    w_occ = torch.where(is_canonical.unsqueeze(1).expand_as(w_occ), torch.ones_like(w_occ), w_occ)
    
    # Compute canonical position
    p_prime = p + delta_p
    
    # 3. Canonical Module
    # Density Query
    f_sigma = trilinear_interpolate(G_sigma, p_prime)
    sigma = F.softplus(f_sigma.squeeze(-1))
    
    # Color Query
    f_c = trilinear_interpolate(G_c, p_prime)
    pe_p_prime = positional_encoding(p_prime, freq_pos)
    input_c = torch.cat([pe_p_prime, pe_d, f_c], dim=-1)
    color = F_c(input_c)
    
    # 4. Occlusion Filtering
    sigma_filtered = sigma * w_occ.squeeze(-1)
    color_filtered = color * w_occ.unsqueeze(-1).expand_as(color)
    
    return sigma_filtered, color_filtered, w_occ.squeeze(-1)

def volume_render(p_samples, deltas, t, ray_dirs, G_d, G_sigma, G_c, F_d, F_c, t_can):
    """
    Render a single ray given pre-sampled points.
    p_samples: (K, 3)
    deltas: (K,) distances between samples
    """
    sigma_f, color_f, _ = ndvg_forward(p_samples, t, ray_dirs, G_d, G_sigma, G_c, F_d, F_c, t_can)
    
    # Compute opacity and transmittance
    alpha = 1.0 - torch.exp(-sigma_f * deltas)
    sigma_delta = sigma_f * deltas
    # T_k = exp(-sum_{j=1}^{k-1} sigma_j * delta_j)
    T = torch.exp(-torch.cat([torch.zeros_like(sigma_delta[:1]), torch.cumsum(sigma_delta, dim=0)[:-1]]))
    
    # Render color
    weights = alpha * T
    rendered_color = torch.sum(weights.unsqueeze(-1) * color_f, dim=0)
    
    return rendered_color
```

**Subtopics:**
*   **Dynamic Neural Radiance Fields (TöRF):** Uses a time-conditioned network to map observed coordinates to canonical space [G]. NDVG differs by using voxel-grid interpolation for faster training and explicit occlusion modeling [S1, 11355-dynamic-and-deformable-fields-t-rf.md].
*   **Fast Per-subject Fine-tuning:** Focuses on per-subject adaptation [G]. NDVG focuses on global fast optimization of dynamic scenes from monocular input [S1, 13107-fast-per-subject-fine-tuning.md].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than MLP-based dynamic NeRFs. NDVG achieves comparable performance to D-NeRF using only 20 minutes for training, which is more than 70× faster than D-NeRF [S1].
*   **Memory Complexity:** Memory usage is dominated by the voxel grids [G]. The deformation module grid resolution is set higher than the canonical module grid resolution to account for deformation sensitivity [S1].
*   **Strengths:** Fast optimization, efficient space-time view synthesis from monocular data, explicit occlusion handling [S1].
*   **Limitations:** Relies on voxel grid resolution; may struggle with very high-frequency details compared to dense MLPs if grid resolution is limited [G]. Monocular setup can be challenging for complex motions compared to multi-view setups (e.g., DeVRF) [S1].
*   **When to use:** When fast training of dynamic scenes from monocular video is required [S1].
*   **When not to use:** When multi-view data is available and higher geometric accuracy is prioritized over training speed (e.g., DeVRF) [S1].

## Background
NDVG was proposed by X. Guo et al. in the paper "Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis" [S1]. It builds on the canonical space framework introduced in methods like D-NeRF [S1, 39] and integrates voxel-grid optimization techniques from static NeRF acceleration methods [S1, 48, 63]. It addresses the lack of fast optimization methods for dynamic NeRFs and the challenge of designing compact deformation models with sufficient capacity [S1].

## Sources
[S1] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26

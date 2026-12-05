# Quadri-Plane Radiance Fields

Also called: 4-Plane Representation, Quadri-Plane Model

## Overview
Quadri-Plane Radiance Fields represent a 3D scene using four multi-channel 2D feature planes coupled with a decoder MLP, designed to allow computationally efficient volumetric super-resolution by leveraging 2D image super-resolution techniques [S1, unofficial]. It diverges from standard NeRF by replacing positional encoding and global MLPs with explicit, learnable feature planes, enabling the use of 2D SR architectures for scene enhancement [S1, unofficial]. It sets itself apart from sibling methods like [AdaNeRF](6195-adanerf.md) and [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) by using a fixed, global set of four planes rather than adaptive or spatially partitioned grids, relying on the view-direction plane to handle non-uniform lighting and reflections [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point $p \in \mathbb{R}^3$ and its viewing direction defined by azimuth $\theta_p$ and elevation $\phi_p$ [S1, unofficial].
*   **Output:** Volume density $\sigma$ and RGB radiance $\{r, g, b\}$.

**Data Structures:**
The scene representation $P_s$ consists of four planes:
1.  Three positional planes: $P_{xy}, P_{xz}, P_{yz}$ [S1, unofficial].
2.  One view-direction plane: $P_{dir}$ [S1, unofficial].

Each positional plane has dimensions $N \times N \times C$ [S1, unofficial]. The view-direction plane has dimensions $N_{dir} \times N_{dir} \times C$ [S1, unofficial].
*   $N$: Positional plane resolution. Typical value for low-resolution (LR) training is $N=200$ (learned from 100px images) [S1, unofficial].
*   $N_{dir}$: View-direction plane resolution. Set smaller than positional planes ($N_{dir} < N$) [S1, unofficial]. Typical value: $N_{dir}=32$ [S1, unofficial].
*   $C$: Channel dimension. Typical value: $C=48$ [S1, unofficial].

**Decoders:**
Two fully-connected MLPs are used, both with 128 channels and 4 layers [S1, unofficial]:
1.  **Coarse Decoder ($D_c$):** Computes density $\sigma$ [S1, unofficial].
2.  **Fine Decoder ($D_f$):** Computes density $\sigma$ (used for super-resolution refinement) [S1, unofficial].
3.  **Radiance Decoder ($D_r$):** Computes RGB radiance [S1, unofficial]. Identical architecture to density MLPs (128 channels, 4 layers) [S1, unofficial].

**Algorithm:**
For a query point $p$ and viewing direction $(\theta_p, \phi_p)$:

1.  **Positional Feature Retrieval:**
    Project $p$ onto the three positional planes to get 2D coordinates:
    $$
    \begin{aligned}
    c_{xy} &= (p_x, p_y) \\
    c_{xz} &= (p_x, p_z) \\
    c_{yz} &= (p_y, p_z)
    \end{aligned}
    $$
    Retrieve feature vectors via bilinear interpolation from the respective planes:
    $$
    \begin{aligned}
    v_{xy} &= \text{Bilinear}(P_{xy}, c_{xy}) \\
    v_{xz} &= \text{Bilinear}(P_{xz}, c_{xz}) \\
    v_{yz} &= \text{Bilinear}(P_{yz}, c_{yz})
    \end{aligned}
    $$
    Aggregate into the positional feature vector $v_p$ by averaging:
    $$
    v_p = \frac{1}{3} (v_{xy} + v_{xz} + v_{yz})
    $$

2.  **View-Direction Feature Retrieval:**
    Retrieve the view-direction feature vector via bilinear interpolation from $P_{dir}$ at coordinates $(\theta_p, \phi_p)$:
    $$
    v_{pdir} = \text{Bilinear}(P_{dir}, (\theta_p, \phi_p))
    $$
    *Note: $\theta_p$ and $\phi_p$ must be normalized to the range $[0, 1]$ or mapped appropriately to the plane's coordinate system for bilinear interpolation.* [G]

3.  **Density Computation:**
    Feed $v_p$ into the coarse decoder $D_c$ (and optionally the fine decoder $D_f$ for SR contexts) to obtain density:
    $$
    \sigma = D_c(v_p)
    $$
    *Note: The source specifies $D_c$ and $D_f$ take the average of positional feature vectors $v_p$ as input [S1, unofficial].*

4.  **Radiance Computation:**
    Concatenate the positional feature vector $v_p$ and the view-direction feature vector $v_{pdir}$:
    $$
    v_{concat} = \text{Concat}(v_p, v_{pdir})
    $$
    Feed $v_{concat}$ into the radiance decoder $D_r$ to obtain RGB values:
    $$
    \{r, g, b\} = D_r(v_{concat})
    $$
    *Note: Features from $P_{dir}$ only affect radiance, not density, as volume density is view-independent in the real world [S1, unofficial].*

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def quadri_plane_query(p, theta, phi, P_xy, P_xz, P_yz, P_dir, N, N_dir):
    """
    Query the Quadri-Plane Radiance Field for density and radiance.
    
    Args:
        p: numpy array of shape (3,), 3D point coordinates (x, y, z).
        theta: float, viewing azimuth angle.
        phi: float, viewing elevation angle.
        P_xy, P_xz, P_yz: numpy arrays of shape (N, N, C), positional feature planes.
        P_dir: numpy array of shape (N_dir, N_dir, C), view-direction feature plane.
        N: int, resolution of positional planes.
        N_dir: int, resolution of view-direction plane.
        
    Returns:
        sigma: float, volume density.
        rgb: numpy array of shape (3,), radiance values.
    """
    C = P_xy.shape[2]
    
    def normalize_coord(val, plane_size):
        # Map val from [-1, 1] to [0, plane_size - 1]
        return (val + 1.0) / 2.0 * (plane_size - 1)

    idx_xy = np.array([normalize_coord(p[0], N), normalize_coord(p[1], N)])
    idx_xz = np.array([normalize_coord(p[0], N), normalize_coord(p[2], N)])
    idx_yz = np.array([normalize_coord(p[1], N), normalize_coord(p[2], N)])
    
    def bilinear_interp(plane, idx):
        x, y = idx
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        x1, y1 = x0 + 1, y0 + 1
        x0 = np.clip(x0, 0, plane.shape[1] - 1)
        y0 = np.clip(y0, 0, plane.shape[0] - 1)
        x1 = np.clip(x1, 0, plane.shape[1] - 1)
        y1 = np.clip(y1, 0, plane.shape[0] - 1)
        dx = x - x0
        dy = y - y0
        v00 = plane[y0, x0, :]
        v01 = plane[y0, x1, :]
        v10 = plane[y1, x0, :]
        v11 = plane[y1, x1, :]
        v0 = v00 * (1 - dx) + v01 * dx
        v1 = v10 * (1 - dx) + v11 * dx
        return v0 * (1 - dy) + v1 * dy

    v_xy = bilinear_interp(P_xy, idx_xy)
    v_xz = bilinear_interp(P_xz, idx_xz)
    v_yz = bilinear_interp(P_yz, idx_yz)
    v_p = (v_xy + v_xz + v_yz) / 3.0
    
    theta_norm = (theta + np.pi) / (2 * np.pi)
    phi_norm = phi / np.pi
    idx_dir = np.array([theta_norm * (N_dir - 1), phi_norm * (N_dir - 1)])
    v_pdir = bilinear_interp(P_dir, idx_dir)
    
    # [G] The sources do not specify the exact MLP implementation; a standard 4-layer, 128-channel MLP with ReLU is used.
    sigma = mlp_density(v_p)
    
    v_concat = np.concatenate([v_p, v_pdir])
    # [G] The sources do not specify the exact MLP implementation; a standard 4-layer, 128-channel MLP with ReLU is used.
    rgb = mlp_radiance(v_concat)
    
    return sigma, rgb
```

**Parameters:**
*   $N=200$: Positional plane resolution for LR training from 100px images [S1, unofficial].
*   $N_{dir}=32$: View-direction plane resolution [S1, unofficial].
*   $C=48$: Channel dimension [S1, unofficial].
*   Learning rate: 0.0005 for decoders and feature planes, 0.00005 for SR model $F$ [S1, unofficial].
*   Rays sampled per step: 4096 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **View-Direction Dependency:** Omitting $P_{dir}$ causes significant performance drops, especially for shiny/reflective objects with non-uniform lighting. PSNR drops from 29.6 dB to 23.7 dB in reported experiments [S1, unofficial].
*   **Plane Resolution:** Too small $N$ prohibits high-frequency representation. Too large $N$ causes artifacts due to insufficient information in LR training images [S1, unofficial].
*   **Coordinate Normalization:** The viewing direction $(\theta_p, \phi_p)$ must be correctly mapped to the $P_{dir}$ plane coordinates. Incorrect mapping leads to incorrect view-dependent features [G].

## Operating characteristics
*   **Time Complexity:** Rendering time is dominated by the bilinear interpolations and the small MLP evaluations. It is generally faster than standard NeRF due to the lack of positional encoding and the efficiency of 2D plane lookups. [G]
*   **Memory Complexity:** Memory usage is $O(N^2 C)$ for the four planes. With $N=200, N_{dir}=32, C=48$, the memory footprint is small compared to dense voxel grids or large MLPs. [G]
*   **Performance:** On an NVIDIA A100 GPU, the method achieves high PSNR (e.g., 29.6 dB) for LR scenes [S1, unofficial].
*   **Strengths:** Efficient volumetric super-resolution; leverages 2D SR techniques; handles view-dependent effects via $P_{dir}$ [S1, unofficial].
*   **Limitations:** Fixed global representation may not scale as well as sparse methods for extremely large scenes; requires careful tuning of plane resolution $N$ [S1, unofficial].

## Background
Quadri-Plane Radiance Fields were introduced in "Neural Volume Super-Resolution" [S1, unofficial]. The method builds on the idea of using feature planes for scene representation, originally proposed for human faces by Chan et al. [9], and extends it to general scenes by adding a view-direction plane and using coarse/fine decoders [S1, unofficial]. It is designed to work with low-resolution training images and enable super-resolution of the resulting 3D scene [S1, unofficial].

## Sources
[S1] Neural Volume Super-Resolution, https://doi.org/10.48550/arXiv.2212.04666, fetched 2026-10-30 (unofficial)

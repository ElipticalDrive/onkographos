# D-TensoRF
Also called: Dynamic Tensorial Radiance Fields
## Overview
D-TensoRF is a dynamic radiance field model that maps 3D location $\mathbf{x}$, viewing direction $\mathbf{d}$, and time instant $t$ to emitted color $c$ and volume density $\sigma$ using factorized 4D/5D tensor grids [S1, unofficial]. It extends Tensorial Radiance Fields for dynamic scenes by representing the radiance field as a 5D tensor with axes corresponding to X, Y, Z coordinates and time, decomposing it via Matrix-Matrix (MM) decomposition to reduce computational overhead [S2, unofficial]. Unlike its sibling [Deformable Neural Radiance Fields (Nerfies)](13428-deformable-neural-radiance-fields-nerfies.md) which relies on a deformation field to warp a static canonical volume, D-TensoRF directly optimizes spatiotemporal feature grids without explicit geometric warping [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:** 3D location $\mathbf{x} = (x, y, z)$, viewing direction $\mathbf{d} = (\theta, \phi)$, time instant $t$, and training images with known camera poses and timestamps [S1, unofficial].
**Outputs:** Volume density $\sigma$ and view-dependent color $c$ [S1, unofficial].

### Data Structures
The model uses two primary grids, factorized using Matrix-Matrix (MM) decomposition [S1, unofficial].
1. **Geometry Grid ($G_\sigma$):** A 4D tensor with dimensions $I \times J \times K \times N$, where $I, J, K$ are spatial resolutions along X, Y, Z axes and $N$ is the time axis resolution [S1, unofficial]. Decomposed into 6 matrices per component $r$: $M_{\sigma,r}^{X,Y} \in \mathbb{R}^{I \times J}$, $M_{\sigma,r}^{Z,T} \in \mathbb{R}^{K \times N}$, $M_{\sigma,r}^{X,Z} \in \mathbb{R}^{I \times K}$, $M_{\sigma,r}^{Y,T} \in \mathbb{R}^{J \times N}$, $M_{\sigma,r}^{Y,Z} \in \mathbb{R}^{J \times K}$, $M_{\sigma,r}^{X,T} \in \mathbb{R}^{I \times N}$ [S1, unofficial].
2. **Appearance Grid ($G_c$):** A 5D tensor with dimensions $I \times J \times K \times N \times P$, where $P$ is the number of feature channels [S1, unofficial]. Decomposed into 6 matrices per component $r$ and 3 vectors per component $r$: Matrices: $M_{c,r}^{X,Y} \in \mathbb{R}^{I \times J}$, $M_{c,r}^{Z,T} \in \mathbb{R}^{K \times N}$, $M_{c,r}^{X,Z} \in \mathbb{R}^{I \times K}$, $M_{c,r}^{Y,T} \in \mathbb{R}^{J \times N}$, $M_{\sigma,r}^{Y,Z} \in \mathbb{R}^{J \times K}$, $M_{c,r}^{X,T} \in \mathbb{R}^{I \times N}$ [S1, unofficial]. Vectors: $\mathbf{b}_{3r-2}, \mathbf{b}_{3r-1}, \mathbf{b}_{3r} \in \mathbb{R}^3$ [S1, unofficial]. The vectors $\mathbf{b}$ are concatenated to form a vector of dimension $3R_c$ before multiplication [S1, unofficial].

### Parameters
- **$R_\sigma$:** Number of geometry components [S1, unofficial].
- **$R_c$:** Number of appearance components, set to $3 \times R_\sigma$ [S1, unofficial].
- **$N_t$:** Time axis resolution, set to $0.25 \times (\text{number of training images})$ [S1, unofficial].
- **Initial Grid Resolution:** $64^3 \times N_t$ [S1, unofficial].
- **Converting Function $S$:** A small MLP with two fully-connected layers and 128-channel hidden layers [S1, unofficial].
- **Smoothing Window Size $S$:** 3 [S1, unofficial].
- **Smoothing Degree $\sigma$:** 0.5 [S1, unofficial].

### Steps
1. **Query Geometry:** Compute density $\sigma$ by quadrilinearly interpolating features from the geometry grid $G_\sigma$ at location $\mathbf{x}$ and time $t$ [S1, unofficial].
2. **Query Appearance:** Compute appearance features by quadrilinearly interpolating features from the appearance grid $G_c$ at location $\mathbf{x}$ and time $t$ [S1, unofficial].
3. **Convert to Color:** Pass the appearance features $\mathbf{f}_c$ and viewing direction $\mathbf{d}$ through the converting function $S$ to get color $c$ [S1, unofficial].
4. **Rendering:** Use differentiable volume rendering to render images from $\sigma$ and $c$ [S1, unofficial].
5. **Optimization:** Minimize L2 rendering loss with 2D image supervision via gradient descent [S1, unofficial]. Apply L1 regularization on vector and matrix factors to prevent overfitting [S1, unofficial]. Apply temporal smoothing regularization $L_{smooth}$ (see Formulas) [S1, unofficial].

### Formulas
**MM Decomposition:**
$$
\sigma = \sum_{r=1}^{R_\sigma} \left( M_{\sigma,r}^{X,Y}(x,y) \cdot M_{\sigma,r}^{Z,T}(z,t) + M_{\sigma,r}^{X,Z}(x,z) \cdot M_{\sigma,r}^{Y,T}(y,t) + M_{\sigma,r}^{Y,Z}(y,z) \cdot M_{\sigma,r}^{X,T}(x,t) \right)
$$
$$
\mathbf{f}_c = \bigoplus_{r=1}^{R_c} \left[ \left( M_{c,r}^{X,Y}(x,y) \cdot M_{c,r}^{Z,T}(z,t) \right) \mathbf{b}_{3r-2} + \left( M_{c,r}^{X,Z}(x,z) \cdot M_{c,r}^{Y,T}(y,t) \right) \mathbf{b}_{3r-1} + \left( M_{\sigma,r}^{Y,Z}(y,z) \cdot M_{c,r}^{X,T}(x,t) \right) \mathbf{b}_{3r} \right]
$$
where $M^{A,B}(a,b)$ denotes the element of the matrix factor evaluated at coordinates $a$ and $b$ [S1, unofficial].

**Temporal Smoothing Regularization:**
For CP decomposition (vector factors $v$):
$$
L_{smooth} = \sum_{r=1}^{R} \sum_{it=0}^{N} \left\| ev_{it} - \sum_{iw \in \text{window}(it,S)} w(it, iw) ev_{iw} \right\|^2
$$
For MM decomposition (matrix factors $m$ along time axis):
$$
L_{smooth} = \sum_{r=1}^{R} \sum_{m \in [M_{X,T}, M_{Y,T}, M_{Z,T}]} \sum_{l=0}^{L} \sum_{it=0}^{N} \left\| em_{l,it} - \sum_{iw \in \text{window}(it,S)} w(it, iw) em_{l,iw} \right\|^2
$$
Where $w(it, iw)$ is the Gaussian weight:
$$
w(it, iw) = \frac{K(it, iw)}{\sum_{i'w \in \text{window}(it,S)} K(it, i'w)}, \quad K(it, iw) = \exp\left(-\frac{(it - iw)^2}{2\sigma^2}\right)
$$
$R$ is $R_\sigma$ or $R_c$, $N$ is the time resolution, $L$ is the resolution of other axes, $S$ is window size (3), and $\sigma$ is smoothing degree (0.5) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bilinear_interp(M, u, v):
    """Bilinear interpolation for matrix factors M of shape (R, D1, D2).
    u, v are batched coordinates in [0, D-1]. Returns shape (B, R)."""
    u0, u1 = floor(u), ceil(u)
    v0, v1 = floor(v), ceil(v)
    u0 = clamp(u0, 0, M.shape[1]-1)
    u1 = clamp(u1, 0, M.shape[1]-1)
    v0 = clamp(v0, 0, M.shape[2]-1)
    v1 = clamp(v1, 0, M.shape[2]-1)
    w_u = u - u0
    w_v = v - v0
    return (1-w_u)*(1-w_v)*M[:, u0, v0] + (1-w_u)*w_v*M[:, u0, v1] + w_u*(1-w_v)*M[:, u1, v0] + w_u*w_v*M[:, u1, v1]

def query_geometry(x, y, z, t, I, J, K, N, R_sigma, M_sigma_XY, M_sigma_ZT, M_sigma_XZ, M_sigma_YT, M_sigma_YZ, M_sigma_XT):
    ix, iy, iz, it = x*I, y*J, z*K, t*N
    t1 = bilinear_interp(M_sigma_XY, ix, iy) * bilinear_interp(M_sigma_ZT, iz, it)
    t2 = bilinear_interp(M_sigma_XZ, ix, iz) * bilinear_interp(M_sigma_YT, iy, it)
    t3 = bilinear_interp(M_sigma_YZ, iy, iz) * bilinear_interp(M_sigma_XT, ix, it)
    return t1 + t2 + t3

def query_appearance(x, y, z, t, I, J, K, N, R_c, M_c_XY, M_c_ZT, M_c_XZ, M_c_YT, M_sigma_YZ_for_c, M_c_XT, b):
    ix, iy, iz, it = x*I, y*J, z*K, t*N
    t1 = bilinear_interp(M_c_XY, ix, iy) * bilinear_interp(M_c_ZT, iz, it)
    t2 = bilinear_interp(M_c_XZ, ix, iz) * bilinear_interp(M_c_YT, iy, it)
    t3 = bilinear_interp(M_sigma_YZ_for_c, iy, iz) * bilinear_interp(M_c_XT, ix, it)
    # b shape: (R_c, 3, 3) where b[r, k, :] is vector b_{3r+k}
    t1 = t1[:, :, None]
    t2 = t2[:, :, None]
    t3 = t3[:, :, None]
    b0 = b[:, 0, :][None, :, :]
    b1 = b[:, 1, :][None, :, :]
    b2 = b[:, 2, :][None, :, :]
    out = t1 * b0 + t2 * b1 + t3 * b2
    return out.view(out.shape[0], -1)

def convert_color(f_c, d_theta, d_phi, S):
    d = stack([d_theta, d_phi], dim=1)
    return S(concat([f_c, d], dim=1))
```

### Edge Cases and Pitfalls
- **Time Axis Upsampling:** Do not upsample the feature grid along the time axis during training [S1, unofficial].
- **Bounding Box:** Calculate a binary occupancy mask grid at training step 2000 to create a more accurate bounding box, preventing unnecessary computation [S1, unofficial].
- **Precision:** Quadrilinear interpolation is used for grid queries. Ensure coordinate normalization is consistent [G].
- **Factor Reuse:** The appearance grid decomposition reuses the geometry matrix $M_{\sigma,r}^{Y,Z}$ in its third term; do not substitute it with an appearance matrix [S1, unofficial].
## Operating characteristics
- **Memory Complexity:** MM decomposition reduces memory complexity from $O(n^4)$ to $O(n^2)$ compared to a naive 4D grid representation [S1, unofficial].
- **Performance:** The MLP for function $S$ performs better than Spherical Harmonics (SH) [S1, unofficial].
- **Strengths:** Compact representation for dynamic scenes; reduced computational overhead via MM decomposition [S1, unofficial].
- **Limitations:** Requires temporal smoothing regularization to handle continuous motion; not suitable for scenes with discontinuous temporal changes without careful regularization tuning [S1, unofficial].
## Background
D-TensoRF was introduced to extend Tensorial Radiance Fields to dynamic scenes [S1, unofficial]. It addresses the limitation of TensoRF, which only handles static objects, by incorporating a time axis into the tensor grids [S1, unofficial]. The method was evaluated on the extended Synthetic NeRF dataset provided by D-NeRF [S1, unofficial].
## Sources
[S1] D-TensoRF: Tensorial Radiance Fields for Dynamic Scenes, https://doi.org/10.48550/arxiv.2212.02375, fetched 2026-10-26 (unofficial)
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)

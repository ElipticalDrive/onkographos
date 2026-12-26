# Neural Deformable Voxel Grid (NDVG)


## Overview
Neural Deformable Voxel Grid (NDVG) is a fast optimization method for dynamic scene view synthesis that replaces heavy Multi-Layer Perceptron (MLP) computations with fast voxel-grid feature interpolation [S1]. It solves the problem of efficiently learning and rendering dynamic scenes from monocular image sequences by integrating a deformable radiance field with voxel-grid optimization [S1]. Unlike static scene methods where occlusion is determined solely by viewing direction, NDVG explicitly models occlusion determined by both view direction and motion (time) to prevent artifacts where static empty points in observation space map to occupied locations in canonical space [S1]. It achieves comparable performance to D-NeRF but trains more than 70× faster [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of images $\{I_t\}_{t=1}^T$ with corresponding camera poses $\{T_t\}_{t=1}^T$ from a monocular camera [S1]. A query consists of a 3D point $\mathbf{p}$, viewing direction $\mathbf{d}$, and time instance $t$ [S1].
*   **Output:** Density $\sigma$ and color $\mathbf{c}$ for the query, which are used to render pixel colors via volume rendering [S1].

**Data Structures:**
The method uses a hybrid explicit-implicit representation consisting of three 3D feature grids and two light-weight MLPs [S1]. All grids are accessed via trilinear interpolation [S1].
1.  **Deformation Feature Grid ($G_d$):** Layout is a tensor of shape $(N_x, N_y, N_z, N_c)$ storing 3D dynamic features for deformation [S1]. Resolution varies by stage (e.g., $190^3$ in fine stage) [S1].
2.  **Density Grid ($G_\sigma$):** Layout is a tensor of shape $(N'_x, N'_y, N'_z)$ storing density values [S1]. Resolution varies by stage (e.g., $160^3$ in fine stage) [S1].
3.  **Color Feature Grid ($G_c$):** Layout is a tensor of shape $(H', W', D', N'_c)$ storing view-dependent color features [S1]. Resolution matches $G_\sigma$ dimensions [S1]. Feature dimension $N'_c$ is 3 in the coarse stage (RGB) and higher in the fine stage [S1].

**Networks:**
1.  **Deformation MLP ($F_{\theta_{d1}}$):** Architecture has 4 layers with width 64 [S1]. Input consists of positional encoded $\mathbf{p}$, positional encoded $t$, and interpolated feature $\mathbf{f}^d$ [S1]. Output is deformation offset $\Delta \mathbf{p}$ and occlusion weight $w^{occ}$ [S1].
2.  **Canonical MLP ($F_{\theta_{c2}}$):** Architecture has 3 layers with width 128 [S1]. Input consists of positional encoded canonical position $\mathbf{p}'$, positional encoded $\mathbf{d}$, and interpolated feature $\mathbf{f}^c$ [S1]. Output is color $\mathbf{c}$ [S1].

**Positional Encoding:**
Inputs $\mathbf{p}$ and $t$ use frequency 5; $\mathbf{d}$ uses frequency 4 [S1]. The encoding is defined as:
$$
\gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
$$
where $L$ is the number of frequency bands [G].

**Algorithm Steps:**
1.  **Deformation Query:** For a query point $\mathbf{p}$ at time $t$, perform trilinear interpolation on $G_d$ to get feature $\mathbf{f}^d = \text{interp}(\mathbf{p}, G_d)$ [S1]. If $t = t_{can}$ (canonical time), set $\Delta \mathbf{p} = \mathbf{0}$ and $w^{occ} = 1$ [S1]. Otherwise, input $\mathbf{p}$, $t$, and $\mathbf{f}^d$ into $F_{\theta_{d1}}$ to regress $\Delta \mathbf{p}$ and $w^{occ}$ [S1]:
    $$
    (\Delta \mathbf{p}, w^{occ}) = F_{\theta_{d1}}(\gamma(\mathbf{p}), \gamma(t), \mathbf{f}^d)
    $$
2.  **Canonical Position:** Compute the canonical position:
    $$
    \mathbf{p}' = \mathbf{p} + \Delta \mathbf{p}
    $$
3.  **Density Query:** For canonical point $\mathbf{p}'$, perform trilinear interpolation on $G_\sigma$: $v = \text{interp}(\mathbf{p}', G_\sigma)$ [S1]. Apply softplus activation:
    $$
    \sigma = \text{softplus}(v)
    $$
4.  **Color Query:** For canonical point $\mathbf{p}'$ and direction $\mathbf{d}$, perform trilinear interpolation on $G_c$: $\mathbf{f}^c = \text{interp}(\mathbf{p}', G_c)$ [S1]. Input $\mathbf{p}'$, $\mathbf{d}$, and $\mathbf{f}^c$ into $F_{\theta_{c2}}$ to get color $\mathbf{c}$ [S1]:
    $$
    \mathbf{c} = F_{\theta_{c2}}(\gamma(\mathbf{p}'), \gamma(\mathbf{d}), \mathbf{f}^c)
    $$
5.  **Occlusion Filtering:** Filter density and color using the occlusion mask to handle empty points in observation space that map to occupied canonical space:
    $$
    \sigma' = \sigma \times w^{occ}, \quad \mathbf{c}' = \mathbf{c} \times w^{occ}
    $$
6.  **Volume Rendering:** Render ray color $C(\mathbf{r})$ using standard volume rendering with filtered values:
    $$
    C(\mathbf{r}) = \sum_{i=1}^K T_i \alpha_i \mathbf{c}'_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma'_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$
    where $K$ is the number of sampled points and $\delta_i$ is the distance between samples [S1].

**Training Procedure:**
*   **Progressive Training:** Start training with images close to canonical time $t_{can}$, then progressively add images with further time steps to reduce learning difficulty for large deformations [S1].
*   **Coarse-to-Fine Optimization:**
    1.  **Coarse Stage:** Optimize a coarse model with no view-dependence (color grid dimension 3) to roughly recover deformation and geometry [S1]. This filters empty space [S1].
    2.  **Fine Stage:** Use the coarse model to locate object regions and filter empty space [S1]. Initialize the fine model with coarse weights [S1]. Optimize with higher resolution grids and view-dependent color [S1].
*   **Loss Function:**
    $$
    L = L_{photo} + w_{ptc} L_{ptc} + w_{bg} L_{bg} + w_{d\_norm} L_{d\_norm} + w_{d\_tv} L_{d\_tv}
    $$
    *   $L_{photo}$: Photometric loss (MSE between rendered and ground truth color) [S1].
    *   $L_{ptc}$: Sampled point color supervision (optimizes color of top N contributing points) [S1].
    *   $L_{bg}$: Background entropy loss (encourages foreground/background concentration) [S1].
    *   $L_{d\_norm}$: Deformation L1 regularization ($\sum \|\Delta \mathbf{p}\|_1$) to enforce static points [S1].
    *   $L_{d\_tv}$: Total Variation loss on deformation grid to smooth voxel features [S1].

**Parameters:**
*   **Deformation MLP:** 4 layers, width 64 [S1].
*   **Canonical MLP:** 3 layers, width 128 [S1].
*   **Coarse Stage Voxels:** Deformation $1,664k$; Canonical $1,024k$ [S1].
*   **Fine Stage Voxels:** Deformation $190^3$; Canonical $160^3$ [S1].
*   **Iterations:** 10k coarse / 20k fine (full res); 5k coarse / 10k fine (half res) [S1].
*   **Optimizer:** Adam [S1].
*   **Rays per Iteration:** 8,192 [S1].

**Edge Cases and Pitfalls:**
*   **Occlusion Artifacts:** If an empty point in observation space is static ($\Delta \mathbf{p}=0$) but maps to an occupied location in canonical space, it retrieves non-zero density/color, causing artifacts [S1]. This is solved by the occlusion mask $w^{occ}$ [S1].
*   **Inefficient 4D Grid:** Directly storing offsets in a 4D feature grid (3D pos + 1D time) is inefficient [S1]. NDVG uses a 3D feature grid + MLP instead [S1].
*   **Resolution Sensitivity:** Deformation is more sensitive to resolution than radiance; thus, the deformation grid resolution is set higher than the canonical grid resolution [S1].

## Operating characteristics
*   **Speed:** NDVG achieves comparable performance to D-NeRF using only 20 minutes for training, which is more than 70× faster than D-NeRF [S1].
*   **Memory:** Uses voxel grids which are more memory-efficient than large MLPs for high-frequency details, though grid resolution scales with memory usage [S1].
*   **Strengths:** Fast optimization, suitable for monocular dynamic scenes, explicit occlusion handling [S1].
*   **Limitations:** Performance depends on grid resolution; coarse-to-fine strategy adds complexity [S1].
*   **Comparison:** Faster training than D-NeRF [S1]; uses monocular images unlike DeVRF which uses multi-view data [S1]; focuses on training speed unlike V4D which focuses on image quality [S1]; uses deformation feature grid unlike TiNeuVox which uses multi-distance interpolation [S1].

## Background
NDVG was proposed by X. Guo et al. in the paper "Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis" [S1]. It is based on the canonical scene framework where a deformation module maps observation space to canonical space [S1]. It builds on voxel-grid optimization techniques used in static radiance fields [S1].

## Sources
[S1] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26

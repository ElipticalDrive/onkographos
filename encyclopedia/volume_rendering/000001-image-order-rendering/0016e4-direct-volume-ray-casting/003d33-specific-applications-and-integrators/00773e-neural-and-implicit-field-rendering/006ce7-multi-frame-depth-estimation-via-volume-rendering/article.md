# Multi-frame Depth Estimation via Volume Rendering

Also called: Occupancy Volume Rendering

## Overview
Multi-frame Depth Estimation via Volume Rendering projects 3D occupancy fields into multi-camera depth maps by casting rays, sampling points in a parameterized coordinate system, and computing depth using accumulated weights and densities [S1]. It differs from standard NeRF-based rendering by explicitly addressing the imbalance of sampling points in large-scale scenes through a parameterized coordinate system and by predicting rendering weights directly rather than densities [S1].

## How it works
**Inputs:**
- Camera center $o$ and direction $d$ for each pixel [S1].
- Inside region lengths $l_x, l_y, l_z$ defining the parameterized grid bounds [S1].
- Voxel size $d_v$ [S1].
- Scaling factor $\alpha$ (typical value: 0.667) [S1].
- Occupancy field features (from a 3D convolution network) [S1].

**Outputs:**
- Depth map $D(v)$ for each pixel [S1].

**Data Structures:**
- Ray parameterization: $v(t) = o + td$, where $t \in [t_n, t_f]$ [S1].
- Sample points $\{t_k\}_{k=1}^{L(v)}$ in ego coordinates [S1].
- Density $\sigma(t_k)$ or rendering weight at sampled points [S1].

**Steps:**
1. **Ray Definition:** For a given pixel, define the ray originating from the camera center $o$ along direction $d$: $v(t) = o + td$, with $t \in [t_n, t_f]$ [S1].
2. **Region Bound Calculation:** Calculate the bound $r_b(v)$ of the inside region for the ray using unit vectors $i, j, k$ in x, y, z directions:
   $$ r_b(v) = \frac{\sqrt{(d \cdot i l_x)^2 + (d \cdot j l_y)^2 + (d \cdot k l_z)^2}}{2 \|d\|} $$
   [S1].
3. **Sample Count Calculation:** Determine the number of samples $L(v)$ required:
   $$ L(v) = \frac{2 r_b(v)}{\alpha d_v} $$
   [S1].
4. **Parameterized Sampling:** Sample $L(v)$ points from a uniform distribution $U[0, 1]$ in the parameterized coordinate system [S1].
5. **Coordinate Mapping:** Use the inverse function of the parameterization (Equation 1 in [S1]) to calculate the sampled points $\{t_k\}_{k=1}^{L(v)}$ in ego coordinates [S1].
6. **Density/Weight Prediction:** Query the occupancy field to get density $\sigma(t_k)$ at each sampled point. The method predicts rendering weight directly instead of density to better adapt to the occupancy representation [S1].
7. **Depth Computation:** Compute the depth $D(v)$ for the pixel using the volume rendering equation:
   $$ D(v) = \sum_{k=1}^{L(v)} T(t_k)(1 - \exp(-\sigma(t_k)\delta_k))t_k $$
   where $T(t_k) = \exp\left(-\sum_{k'=1}^{k-1} \sigma(t_{k'})\delta_{k'}\right)$ and $\delta_k = t_{k+1} - t_k$ are the intervals between sampled points [S1].

**Pitfalls:**
- Uniform sampling in depth or disparity space results in an unbalanced series of points in either the outside or inside region of the parameterized grid, which is detrimental to the optimization process [S1]. This is solved by sampling in the parameterized coordinate space $U[0,1]$ and mapping back [S1].

## Subtopics

### Semantic Volume Rendering
Semantic Volume Rendering extends the depth estimation method to predict semantic labels from volume features [S1]. It uses the same volume rendering equation but replaces depth with semantic values $S(t_k)$ [S1]. A semantic head with $c$ output channels maps volume features to semantic outputs $S(x)$ [S1]. To save memory and improve efficiency, pixels assigned with 'uncertain' labels are not rendered [S1]. Additionally, only the central frame is rendered instead of multiple frames, and the sample ratio is reduced to $L_s = L/4$ [S1]. The per-pixel semantic rendering output is:
$$ \hat{S}_{pix}(r) = \sum_{k=1}^{L_s} T(t_k)(1 - \exp(-\sigma(t_k)\delta_k))S(t_k) $$
[S1]. The total loss function is $L_{total} = \sum_i L_i^{pe} + \lambda L_i^{sem}(\hat{S}_{pix}, S_{pix})$, where $L_{sem}$ is the cross-entropy loss and $\lambda$ is the semantic loss weight (typical value: 0.05) [S1].

## Operating characteristics
- **Time Complexity:** Depends on the number of samples $L(v)$, which scales with the ray length and voxel size [S1]. The method requires querying the occupancy field for each sample point [S1].
- **Memory Complexity:** Requires storing the occupancy field features and intermediate rendering results [S1]. Semantic rendering reduces memory usage by skipping 'uncertain' pixels and reducing sample ratio [S1].
- **Performance:** Evaluated on nuScenes and SemanticKITTI datasets [S1]. The method produces visually appealing depth maps with texture details and fine-grained occupancy [S1].
- **Strengths:** Handles large-scale scenes effectively by using a parameterized coordinate system to balance sampling points [S1]. Direct weight prediction adapts well to occupancy representation [S1].
- **Limitations:** Photometric loss alone does not work well for large-scale scenes with few view supervision [S1]. Requires multi-frame supervision for better results [S1].

## Background
The method originates from OccNeRF, which advances 3D occupancy prediction in LiDAR-free environments [S1]. It builds on the foundational mechanism of Direct Volume Ray Casting [19-direct-volume-ray-casting.md], including ray definition, sampling, interpolation, and transfer function mapping, but diverges in the Compositing (Integration) step by using a parameterized coordinate system and direct weight prediction [S1, Parent]. It is used in autonomous driving scenarios for depth estimation and semantic segmentation [S1].

## Sources
[S1] OccNeRF: Advancing 3D Occupancy Prediction in LiDAR-Free Environments, https://doi.org/10.1109/tip.2025.3567828, fetched 2026-10-29

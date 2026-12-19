# NeuTex

Also called: Neural Texture Mapping

## Overview
NeuTex is a neural scene representation that explicitly disentangles scene geometry from appearance by representing geometry as a continuous 3D volume and appearance as a continuous 2D texture map in an automatically discovered UV space [S1]. Unlike NeRF, which uses a single MLP to regress both density and radiance in a 3D volume, NeuTex uses three separate MLPs for geometry, texture mapping, and texture, enabling disentangled modeling [S1]. This separation allows users to edit appearance by simply editing 2D texture maps, a capability not supported by standard volumetric NeRF [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images of a scene, camera poses, and optionally a coarse point cloud for initialization [S1].
*   **Outputs:** A rendered image for a given camera pose, and a set of neural networks representing the scene [S1].

**Data Structures:**
The method consists of four Multi-Layer Perceptron (MLP) networks [S1]:
1.  **Geometry Network ($F_\sigma$):** Maps 3D position $\mathbf{x}$ to volume density $\sigma$ [S1].
2.  **Texture Mapping Network ($F_{\mathbf{uv}}$):** Maps 3D position $\mathbf{x}$ to 2D UV coordinates $\mathbf{u}$ [S1].
3.  **Texture Network ($F_{\text{tex}}$):** Maps 2D UV coordinates $\mathbf{u}$ and view direction $\mathbf{d}$ to radiance $\mathbf{c}$ [S1].
4.  **Inverse Texture Mapping Network ($F_{\mathbf{uv}}^{-1}$):** Maps 2D UV coordinates $\mathbf{u}$ back to 3D position $\mathbf{x}$ [S1].

The input coordinates $\mathbf{x}$ and view directions $\mathbf{d}$ are processed using positional encoding as defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [S1]. The UV coordinates $\mathbf{u}$ are represented as unit vectors on a 2D unit sphere for most results [S1]. Positional encoding is not applied to the inputs of the mapping networks ($F_{\mathbf{uv}}$ and $F_{\mathbf{uv}}^{-1}$) because the texture mapping is expected to be smooth and uniform [S1].

**Numbered Steps:**

1.  **Initialization:** Normalize the scene space to a unit box [S1]. Initialize the inverse mapping network $F_{\mathbf{uv}}^{-1}$ using a coarse point cloud (e.g., from COLMAP) by minimizing a Chamfer loss [S1].
2.  **Ray Marching:** For each pixel in a training image, generate a ray [S1]. Sample $N=256$ shading points $\mathbf{x}_i$ along the ray inside the unit box using stratified sampling [S1].
3.  **Geometry Regression:** For each shading point $\mathbf{x}_i$, compute the volume density $\sigma_i = F_\sigma(\mathbf{x}_i)$ [S1].
4.  **Texture Mapping:** For each shading point $\mathbf{x}_i$, compute the 2D UV coordinate $\mathbf{u}_i = F_{\mathbf{uv}}(\mathbf{x}_i)$ [S1].
5.  **Radiance Regression:** For each shading point $\mathbf{x}_i$, compute the radiance $\mathbf{c}_i = F_{\text{tex}}(\mathbf{u}_i, \mathbf{d})$, where $\mathbf{d}$ is the view direction [S1].
6.  **Volume Rendering:** Compute the pixel radiance $\mathbf{I}$ by accumulating the radiance values along the ray:
    $$ \mathbf{I} = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    where $\delta_i$ is the distance between consecutive points, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance [S1].
7.  **Inverse Mapping:** For each shading point $\mathbf{x}_i$, compute the inverse mapped point $\mathbf{x}'_i = F_{\mathbf{uv}}^{-1}(\mathbf{u}_i)$ [S1].
8.  **Loss Computation:** Compute the total loss $L$ as a weighted sum of rendering, cycle, and mask losses (see Formulas below) [S1].
9.  **Optimization:** Update the weights of all four networks using gradient descent [S1].

**Formulas:**

The full radiance field is composed of three functions [S1]:
$$ (\sigma, \mathbf{c}) = (F_\sigma(\mathbf{x}), F_{\text{tex}}(F_{\mathbf{uv}}(\mathbf{x}), \mathbf{d})) \quad [S1] $$

The appearance function is [S1]:
$$ F_{\mathbf{c}}(\mathbf{x}, \mathbf{d}) = F_{\text{tex}}(F_{\mathbf{uv}}(\mathbf{x}), \mathbf{d}) \quad [S1] $$

The rendering loss is the L2 distance between ground truth pixel radiance $\mathbf{I}_{\text{gt}}$ and rendered radiance $\mathbf{I}$ [S1]:
$$ L_{\text{render}} = \|\mathbf{I}_{\text{gt}} - \mathbf{I}\|_2^2 \quad [S1] $$

The cycle loss enforces correspondence between texture and world spaces, weighted by radiance contribution weights $w_i = T_i(1 - \exp(-\sigma_i \delta_i))$ [S1]:
$$ L_{\text{cycle}} = \sum_{i=1}^{N} w_i \|F_{\mathbf{uv}}^{-1}(F_{\mathbf{uv}}(\mathbf{x}_i)) - \mathbf{x}_i\|_2^2 \quad [S1] $$

The mask loss supervises the foreground-background mask using the transmittance of the last shading point $T_N$ [S1]:
$$ L_{\text{mask}} = \|M_{\text{gt}} - (1 - T_N)\|_2^2 \quad [S1] $$

The full loss function is [S1]:
$$ L = L_{\text{render}} + a_1 L_{\text{cycle}} + a_2 L_{\text{mask}} \quad [S1] $$

**Parameters:**
*   **Shading points per ray:** 256 [S1].
*   **Batch size:** 600 to 800 pixels, with 2/3 from foreground and 1/3 from background [S1].
*   **Cycle loss weight ($a_1$):** 1 for all scenes [S1].
*   **Mask loss weight ($a_2$):** 1 for most scenes; 0 for scenes with good view coverage [S1].
*   **Training Iterations:**
    *   Initial phase (Chamfer + Rendering loss): 50,000 iterations [S1].
    *   Full training (Rendering + Cycle + Mask loss): ~500,000 iterations [S1].
    *   Fine-tuning: Freeze $F_\sigma, F_{\mathbf{uv}}, F_{\mathbf{uv}}^{-1}$ and train only $F_{\text{tex}}$ until convergence [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Mapping:** Naively adding a texture mapping network to NeRF and supervising only with rendering loss leads to a degenerate texture mapping that does not unwrap the surface [S1].
*   **Empty Space Cycle Loss:** Enforcing cycle mapping in empty space away from the surface is meaningless; it is weighted by radiance contribution to focus on surface points [S1].
*   **Mask Loss Necessity:** Mask loss is necessary when viewpoints do not cover the object entirely to prevent the network from faking shading effects via volume density [S1].

## Operating characteristics
*   **Time Complexity:** Training takes 2-3 days on a single RTX 2080Ti GPU for the full process (50k + 500k iterations + fine-tuning) [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Evaluated on DTU scenes for novel view synthesis, achieving a PSNR of 28.23 and SSIM of 0.894 [S1].
*   **Strengths:** Disentangles geometry and appearance, allowing for texture editing; discovers more uniform surface parameterization than AtlasNet [S1].
*   **Limitations:** Requires multi-view images; performance is lower than standard NeRF on DTU (PSNR 30.73 for NeRF vs 28.23 for NeuTex) [S1].

## Background
NeuTex was introduced by F. Xiang et al. at Adobe Research [S1]. It was presented at the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) in 2021 [S1]. The work builds on the differentiable volume rendering framework established by NeRF [S1].

## Sources
[S1] NeuTex: Neural Texture Mapping for Volumetric Neural Rendering, https://doi.org/10.1109/cvpr46437.2021.00704, fetched 2026-10-26

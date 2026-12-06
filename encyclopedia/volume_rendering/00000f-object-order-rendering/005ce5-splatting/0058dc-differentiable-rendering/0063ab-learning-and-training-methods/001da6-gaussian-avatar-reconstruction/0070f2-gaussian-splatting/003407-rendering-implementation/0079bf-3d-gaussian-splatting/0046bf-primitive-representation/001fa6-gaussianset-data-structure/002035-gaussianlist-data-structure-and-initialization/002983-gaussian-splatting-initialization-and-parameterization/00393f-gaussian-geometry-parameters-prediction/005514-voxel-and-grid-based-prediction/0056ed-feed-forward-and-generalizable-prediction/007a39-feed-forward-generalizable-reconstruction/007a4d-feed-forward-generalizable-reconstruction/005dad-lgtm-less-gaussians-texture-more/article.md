# LGTM (Less Gaussians, Texture More)
Also called: Feed-Forward Prediction of Textured Gaussians, Feed-Forward Textured Splatting

## Overview
LGTM is a feed-forward framework that predicts compact 2D Gaussian primitives coupled with per-primitive texture maps to enable high-fidelity 4K novel view synthesis without per-scene optimization [S1, unofficial]. It solves the quadratic growth in primitive count inherent in existing feed-forward 3DGS methods, which makes high-resolution synthesis intractable due to memory and compute limits [S1, unofficial]. By decoupling geometric complexity from rendering resolution, LGTM uses significantly fewer Gaussians than standard 3DGS or its feed-forward siblings [S1, unofficial].

## How it works
**Inputs and Outputs:**
The network $f$ takes a set of input images $\{I^v\}_{v=1}^N$ and their low-resolution counterparts $\{I^v_{low}\}_{v=1}^N$ as input [S1, unofficial]. It outputs a set of textured 2D Gaussians:
$$ f : (I^v, I^v_{low}) \rightarrow \{\mu_i, s_i, r_i, c_i, T^i_c, T^i_\alpha\} $$
where $\mu_i$ is the center, $s_i$ is the scale, $r_i$ is the rotation (quaternion), $c_i$ is the base color SH coefficients, $T^i_c$ is the per-primitive color texture, and $T^i_\alpha$ is the per-primitive alpha texture [S1, unofficial].

**Data Structures:**
*   **Primitive Grid:** The primitive network predicts a grid of $h \times w$ 2DGS primitives [S1, unofficial]. Each primitive $i$ has parameters $\mu_i \in \mathbb{R}^3$, $s_i \in \mathbb{R}^3$, $r_i \in \mathbb{R}^4$, $o_i \in [0,1]$ (base opacity), and $c_i$ (SH coefficients) [S1, unofficial].
*   **Per-Primitive Texture Maps:** Each primitive $i$ has two learnable texture maps [S1, unofficial]:
    *   Color texture: $T^i_c \in \mathbb{R}^{T \times T \times 3}$ [S1, unofficial].
    *   Alpha texture: $T^i_\alpha \in \mathbb{R}^{T \times T}$ [S1, unofficial].
    *   $T$ is the texture resolution, a tunable parameter trading off primitive size and texture size [S1, unofficial].
    *   $T^i_c$ is zero-initialized [S1, unofficial].

**Rendering Equation:**
For a ray-splat intersection point $u$ on primitive $i$, the alpha and color are retrieved from the texture maps using bilinear sampling, denoted by $T[u]$ [S1, unofficial]. The alpha value and color are redefined as:
$$ a_i(u) = o_i \cdot T^i_\alpha[u] $$
$$ \hat{c}_i(u, d_i) = T^i_c[u] + SH(c_i, d_i) $$
where $d_i$ is the view direction, $o_i$ is the base opacity, and $SH(c_i, d_i)$ is the spherical harmonic evaluation of the base color [S1, unofficial]. The alpha texture replaces the standard Gaussian falloff $G(u)$, and the color texture adds high-frequency detail to the SH base color [S1, unofficial]. The final pixel color $C$ is computed by alpha-blending contributions from all primitives sorted by depth:
$$ C = \sum_{i} a_i(u_i) \hat{c}_i(u_i, d_i) \prod_{j=1}^{i-1} (1 - a_j(u_j)) $$
[S1, unofficial].

**Architecture:**
The network consists of two submodules [S1, unofficial]:
1.  **Primitive Network ($f_{prim}$):** Processes low-resolution images $I^v_{low}$ to predict compact geometric primitives [S1, unofficial]. It uses a ViT encoder-decoder to predict a primitive grid of size $h \times w$ [S1, unofficial]. It also produces feature maps $F^{v}_{prim}$ shared with the texture network [S1, unofficial].
2.  **Texture Network ($f_{texture}$):** Processes high-resolution images $I^v$ and primitive features $F^{v}_{prim}$ to predict per-primitive texture maps [S1, unofficial]. It combines three complementary features [S1, unofficial]:
    *   $F^{v}_{patch}$: High-resolution features from $I^v$ via image patchification and convolutions [S1, unofficial].
    *   $F^{v}_{proj}$: Projective features computed by mapping source image pixels back to primitive local coordinates [S1, unofficial].
    *   $F^{v}_{prim}$: Geometric features from the primitive network [S1, unofficial].
These features are aggregated to predict $T^i_\alpha$ and $T^i_c$ [S1, unofficial].

**Projective Feature Computation:**
To compute projective features $F^{v}_{proj}$, LGTM performs projective texture mapping from the image back to the textured Gaussian primitives [S1, unofficial]. For each primitive $i$, a projective prior texture $T^{i, proj}_c$ is computed using the inverse transformation $M^{-1}_{i,v}$ that maps primitive local coordinates $u$ to source image pixel coordinates $x$ [S1, unofficial]:
$$ T^{i, proj}_c[u] = I^v[x] = I^v[M^{-1}_{i,v}(u)] $$
Features $F^{v}_{proj}$ are extracted from $T^{i, proj}_c[u]$ to provide strong high-frequency appearance features for texture prediction [S1, unofficial].

**Training Strategy:**
LGTM uses a staged training strategy [S1, unofficial]:
1.  **Stage 1:** Pre-train the primitive network $f_{prim}$ to predict 2DGS parameters from low-resolution inputs with high-resolution supervision [S1, unofficial]. This establishes a robust geometric foundation [S1, unofficial]. The network takes $I^v_{low}$ and predicts an $h \times w$ primitive grid, but renders and supervises at full resolution $H \times W$ [S1, unofficial]. Without high-resolution supervision, predicted Gaussians may result in areas with holes as they are not anti-aliased [S1, unofficial].
2.  **Stage 2:** Jointly train $f_{prim}$ and $f_{texture}$ [S1, unofficial]. The learning rate of $f_{prim}$ is reduced by 0.1x to maintain geometric stability [S1, unofficial]. The color texture $T_c$ is zero-initialized [S1, unofficial]. Both stages are supervised with standard photometric losses (MSE + LPIPS) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lgtm_forward(input_images, low_res_images, camera_params):
    # Stage 1: Primitive Network
    primitives, prim_features = f_prim(low_res_images)
    
    # Stage 2: Texture Network
    textures = f_texture(input_images, prim_features)
    
    # Rendering
    rendered_images = []
    for view in novel_views:
        intersections = compute_ray_splat_intersections(primitives, view.camera_params)
        pixel_colors = []
        for pixel in view.resolution:
            contributing_primitives = sort_by_depth(intersections[pixel])
            alpha_accum = 1.0
            color_accum = [0.0, 0.0, 0.0]
            
            for prim in contributing_primitives:
                u = prim.local_coords[pixel]
                alpha_tex = bilinear_interpolation(prim.texture_alpha, u)
                color_tex = bilinear_interpolation(prim.texture_color, u)
                
                alpha = prim.opacity * alpha_tex
                sh_color = spherical_harmonics_evaluate(prim.sh_coeffs, view.direction)
                color = [color_tex[k] + sh_color[k] for k in range(3)]
                
                weight = alpha * alpha_accum
                color_accum = [color_accum[k] + weight * color[k] for k in range(3)]
                alpha_accum *= (1.0 - alpha)
                
                if alpha_accum < 1e-5:
                    break
            
            pixel_colors.append(color_accum)
        rendered_images.append(pixel_colors)
    return rendered_images

def lgtm_train_step(input_images, low_res_images, gt_images, camera_params, stage):
    rendered_images = lgtm_forward(input_images, low_res_images, camera_params)
    loss = 0.0
    for rendered, gt in zip(rendered_images, gt_images):
        loss += mean_squared_error(rendered, gt)
        loss += lpips_metric(rendered, gt)
    
    if stage == 1:
        optimizer_step(f_prim, loss, lr=base_lr)
    else:
        optimizer_step(f_prim, loss, lr=base_lr * 0.1)
        optimizer_step(f_texture, loss, lr=base_lr)
    return loss

# Standard helper operations
def compute_ray_splat_intersections(primitives, camera_params):
    # Returns intersection points u for each primitive per pixel
    pass
def sort_by_depth(intersections):
    # Sorts primitives by depth along the camera ray
    pass
def bilinear_interpolation(texture_map, u):
    # Returns interpolated value at local coordinate u
    pass
def spherical_harmonics_evaluate(sh_coeffs, direction):
    # Evaluates spherical harmonics for base color
    pass
def mean_squared_error(rendered, gt):
    # Computes pixel-wise MSE
    pass
def lpips_metric(rendered, gt):
    # Computes learned perceptual image patch similarity
    pass
def optimizer_step(model, loss, lr):
    # Performs gradient descent update
    pass
```

**Parameters:**
*   $T$: Resolution of per-primitive texture maps. Tunable trade-off between primitive size and texture size [S1, unofficial].
*   Learning Rate: Reduced by 0.1x for $f_{prim}$ in Stage 2 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Constraints:** Standard feed-forward methods fail to train at 2K or higher due to memory constraints (e.g., NoPoSplat fails at 2K) [S1, unofficial]. LGTM trains successfully at 2K and 4K using under 30 GB of memory [S1, unofficial].
*   **Holes in Rendering:** Without high-resolution supervision, predicted Gaussians may result in areas with holes as they are not anti-aliased [S1, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** LGTM scales efficiently at inference; a 64x pixel increase adds only modest memory and time overhead [S1, unofficial]. It uses significantly fewer Gaussian primitives than prior feed-forward methods [S1, unofficial].
*   **Measured Performance:** LGTM trains successfully at 2K and 4K resolutions using under 30 GB of memory, whereas NoPoSplat fails to train at 2K or higher due to memory constraints (OOM) [S1, unofficial].
*   **Strengths:** Enables high-fidelity 4K novel view synthesis without per-scene optimization; decouples geometry and appearance; versatile across monocular, posed two-view, unposed two-view, and multi-view inputs [S1, unofficial].
*   **Limitations:** Requires a two-stage training process; relies on the quality of the baseline feed-forward method (e.g., Flash3D, DepthSplat, NoPoSplat, VGGT) for geometric initialization [S1, unofficial].
*   **When to Use:** When high-resolution (4K) novel view synthesis is required without per-scene optimization, and computational resources are limited compared to standard 3DGS [S1, unofficial].
*   **When Not to Use:** When per-scene optimization is acceptable and higher fidelity is needed than what feed-forward methods can provide, or when the input does not support the required baselines [S1, unofficial].

## Background
LGTM was published as a conference paper at ICLR 2026 by Yixing Lao, Xuyang Bai, Xiaoyang Wu, Nuoyuan Yan, Zixin Luo, Jean-Daniel Nahmias, Yanghai Tsin, Shiwei Li, and Hengshuang Zhao from HKU and Apple [S1, unofficial]. It addresses the resolution scalability bottleneck of feed-forward 3DGS methods and the per-scene optimization requirement of existing textured Gaussian techniques [S1, unofficial]. It is applicable to monocular (Flash3D), posed two-view (DepthSplat), unposed two-view (NoPoSplat), and multi-view (VGGT) input baselines [S1, unofficial].

## Sources
[S1] Less Gaussians, Texture More: 4K Feed-Forward Textured Splatting, https://doi.org/10.48550/arXiv.2603.25745, fetched 2026-10-30 (unofficial)

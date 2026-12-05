# LGTM (Less Gaussians, Texture More)

Also called: Feed-Forward Prediction of Textured Gaussians, Feed-Forward Textured Splatting

## Overview
LGTM is a feed-forward framework that predicts compact 2D Gaussian primitives coupled with per-primitive texture maps to enable high-fidelity 4K novel view synthesis without per-scene optimization [S1, unofficial]. It solves the quadratic growth in primitive count inherent in existing feed-forward 3DGS methods, which makes high-resolution synthesis intractable due to memory and compute limits [S1, unofficial]. Unlike standard 3DGS which couples appearance and geometry within each primitive, LGTM decouples them, allowing a compact set of geometric primitives to represent rich texture regions via per-primitive textures [S1, unofficial].

## How it works
**Inputs and Outputs:**
The network $f$ takes a set of input images $\{I^v\}_{v=1}^N$ and their low-resolution counterparts $\{I^v_{low}\}_{v=1}^N$ as input [S1, unofficial]. It outputs a set of textured 2D Gaussians:
$$ f : (I^v, I^v_{low}) \rightarrow \{\mu_i, s_i, r_i, c_i, T^i_c, T^i_\alpha\} $$
where $\mu_i$ is the mean, $s_i$ and $r_i$ define the scale and rotation (covariance $\Sigma_i$), $c_i$ is the base color, and $T^i_c \in \mathbb{R}^{T \times T \times 3}$ and $T^i_\alpha \in \mathbb{R}^{T \times T}$ are the per-primitive color and alpha texture maps, respectively [S1, unofficial]. $T$ is the texture resolution, a tunable parameter trading off primitive size and texture size [S1, unofficial].

**Data Structures:**
*   **Primitive Grid:** The primitive network predicts a grid of $h \times w$ 2DGS primitives, where $h \times w$ corresponds to the resolution of the low-resolution input $I^v_{low}$ [S1, unofficial].
*   **Texture Maps:** Each primitive $i$ has an associated color texture $T^i_c$ and alpha texture $T^i_\alpha$ of resolution $T \times T$ [S1, unofficial].

**Algorithm Steps:**
The architecture consists of two submodules: a primitive network $f_{prim}$ and a texture network $f_{texture}$ [S1, unofficial].

1.  **Primitive Network ($f_{prim}$):**
    *   Input: Low-resolution image $I^v_{low} \in \mathbb{R}^{h \times w \times 3}$ [S1, unofficial].
    *   Process: Pass $I^v_{low}$ through a Vision Transformer (ViT) encoder-decoder [S1, unofficial].
    *   Output: Predict primitive grid parameters $\{\mu_i, s_i, r_i, o_i, c_i\}$ and feature maps $F^{v}_{prim}$ [S1, unofficial]. Here, $o_i$ is the base opacity [S1, unofficial].

2.  **Texture Network ($f_{texture}$):**
    *   Input: High-resolution image $I^v$ and primitive features $F^{v}_{prim}$ [S1, unofficial].
    *   Feature Extraction:
        *   Compute patch features $F^{v}_{patch}$ from $I^v$ via image patchification and convolutions [S1, unofficial].
        *   Compute projective features $F^{v}_{proj}$ by mapping source image pixels back to primitive local coordinates using the inverse transformation $M^{-1}_{i,v}$ [S1, unofficial]. Specifically, for each primitive $i$, compute a projective prior texture $T^{i,c,proj}$:
            $$ T^{i,c,proj}_i[u] = I^v[x] = I^v[M^{-1}_{i,v}(u)] $$
            where $u$ is the local coordinate on the primitive and $x$ is the pixel coordinate in the source image [S1, unofficial]. Extract features $F^{v}_{proj}$ from this projection [S1, unofficial].
    *   Fusion and Prediction: Aggregate $F^{v}_{prim}$, $F^{v}_{patch}$, and $F^{v}_{proj}$ to predict per-primitive texture maps $T^i_\alpha$ and $T^i_c$ [S1, unofficial].

3.  **Rendering:**
    *   For a ray-splat intersection point $u$ on primitive $i$, retrieve color and alpha from the texture maps using bilinear sampling, denoted by $T[u]$ [S1, unofficial].
    *   The alpha value $a_i(u)$ and color $\hat{c}_i(u, d_i)$ for a sample at local coordinate $u$ are redefined as:
        $$ a_i(u) = o_i \cdot T^i_\alpha[u] $$
        $$ \hat{c}_i(u, d_i) = T^i_c[u] + SH(c_i, d_i) $$
        where $d_i$ is the view direction, $o_i$ is the base opacity, and $SH(c_i, d_i)$ is the spherical harmonic color component [S1, unofficial]. The alpha texture replaces the Gaussian falloff, and the color texture adds detail to the SH base color [S1, unofficial].
    *   The final pixel color $C$ is computed by alpha-blending contributions from all primitives sorted by depth:
        $$ C = \sum_i a_i(u_i) \hat{c}_i(u_i, d_i) \prod_{j=1}^{i-1} (1 - a_j(u_j)) $$
        [S1, unofficial].

**Training Strategy:**
LGTM uses a staged training strategy [S1, unofficial]:
1.  **Stage 1 (Primitive Pre-training):** Train $f_{prim}$ in isolation to predict 2DGS parameters using low-resolution inputs with high-resolution supervision [S1, unofficial]. The network takes $I^v_{low}$ and predicts an $h \times w$ primitive grid, but renders and supervises them at full resolution $H \times W$ to prevent holes and ensure anti-aliasing [S1, unofficial].
2.  **Stage 2 (Joint Training):** Jointly train $f_{prim}$ and $f_{texture}$ [S1, unofficial]. Freeze or reduce the learning rate of $f_{prim}$ by 0.1x to maintain geometric stability [S1, unofficial]. Initialize color texture $T_c$ to zero [S1, unofficial]. Supervise with standard photometric losses (MSE + LPIPS) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lgtm_forward(input_images, low_res_images, camera_poses):
    # input_images: List of N high-res RGB images [H, W, 3]
    # low_res_images: List of N low-res RGB images [h, w, 3]
    # camera_poses: List of N camera pose matrices [4, 4]
    # Returns: Rendered images [N, H, W, 3]

    # Stage 1: Primitive Network (f_prim)
    # ViT encoder-decoder processes low-res images to predict primitives and features
    primitives, prim_features = predict_primitives(low_res_images, camera_poses)

    # Stage 2: Texture Network (f_texture)
    # Processes high-res images and prim_features to predict texture maps
    texture_maps = predict_textures(input_images, prim_features, primitives, camera_poses)

    # Rendering
    rendered_images = []
    for v in range(len(input_images)):
        img = render_textured_gaussians(
            primitives[v], texture_maps[v], camera_poses[v],
            input_images[v].shape[0], input_images[v].shape[1]
        )
        rendered_images.append(img)
    return rendered_images

def predict_primitives(low_res_images, camera_poses):
    primitives = []
    prim_features = []
    for img, pose in zip(low_res_images, camera_poses):
        # ViT Encoder: patchify, linear projection, transformer blocks
        enc_feat = standard_vit_encoder(img)
        # ViT Decoder: transformer blocks, linear projection to primitive grid
        prim_attrs, f_prim = standard_vit_decoder(enc_feat, pose)
        primitives.append(prim_attrs)
        prim_features.append(f_prim)
    return primitives, prim_features

def predict_textures(high_res_images, prim_features, primitives, camera_poses):
    texture_maps = []
    for v in range(len(high_res_images)):
        # Extract patch features via image patchification and convolutions
        f_patch = standard_patchify_conv(high_res_images[v])

        # Compute projective features via inverse homography mapping
        f_proj = standard_projective_mapping(high_res_images[v], primitives[v], camera_poses[v])

        # Aggregate features and predict per-primitive texture maps
        T_c, T_alpha = standard_aggregate_predict(prim_features[v], f_patch, f_proj)
        texture_maps.append({'T_c': T_c, 'T_alpha': T_alpha})
    return texture_maps

def standard_vit_encoder(image):
    # [G] Standard ViT encoder: splits image into patches, projects to embedding, applies transformer blocks
    return image  # Returns feature tensor

def standard_vit_decoder(features, pose):
    # [G] Standard ViT decoder: applies transformer blocks, projects to primitive grid
    return {'mu': None, 's': None, 'r': None, 'c': None, 'o': None}, features  # Returns primitive attributes and F_prim

def standard_patchify_conv(image):
    # [G] Standard operation: splits image into patches, applies 2D convolutions
    return image  # Returns F_patch

def standard_projective_mapping(image, primitives, pose):
    # [G] Standard operation: for each primitive, computes inverse homography M^-1_{i,v}
    # maps local coordinates u to image pixel coordinates x, samples image RGB at x, applies convolutions
    return image  # Returns F_proj

def standard_aggregate_predict(F_prim, F_patch, F_proj):
    # [G] Standard operation: concatenates F_prim, F_patch, F_proj, applies prediction head
    return image, image  # Returns T_c and T_alpha

def render_textured_gaussians(primitives, textures, pose, H, W):
    # For each pixel, compute ray-splat intersection u
    # Retrieve alpha: a_i(u) = o_i * T_alpha[u]
    # Retrieve color: c_i(u, d) = T_c[u] + SH(c_i, d)
    # Alpha blend sorted by depth
    return image  # [G] Standard differentiable 2D Gaussian rasterization
```

**Edge Cases and Pitfalls:**
*   **Memory Constraints:** Standard feed-forward methods fail to train at 2K or higher resolutions due to memory constraints (OOM) [S1, unofficial]. LGTM mitigates this by decoupling geometry and appearance [S1, unofficial].
*   **Holes in Rendering:** High-resolution supervision in Stage 1 prevents holes and ensures anti-aliasing [S1, unofficial].
*   **Geometric Stability:** In Stage 2, the primitive network must be trained with a reduced learning rate (0.1x) to maintain geometric stability [S1, unofficial].

## Operating characteristics
*   **Memory:** LGTM trains successfully at 2K and 4K resolutions using under 30 GB of memory, whereas NoPoSplat fails to train at 2K or higher due to memory constraints (OOM) [S1, unofficial].
*   **Scalability:** LGTM scales efficiently at inference; a 64x pixel increase adds only modest memory and time overhead [S1, unofficial].
*   **Performance:** Enables high-fidelity 4K novel view synthesis, a capability previously out of reach for feed-forward methods [S1, unofficial].
*   **Strengths:** Decouples geometry and appearance, allowing compact primitives to represent rich textures. Feed-forward, no per-scene optimization required. Applicable to monocular, posed two-view, unposed two-view, and multi-view inputs [S1, unofficial].
*   **Limitations:** Requires a staged training strategy. Texture resolution $T$ is a tunable parameter that trades off primitive size and texture size [S1, unofficial].

## Background
LGTM was published as a conference paper at ICLR 2026 [S1, unofficial]. It addresses the limitations of existing feed-forward 3DGS methods, which suffer from quadratic growth in primitive count as resolution increases, and textured Gaussian methods that require per-scene optimization [S1, unofficial]. It builds on the principles of feed-forward generalizable reconstruction [24390-feed-forward-generalizable-reconstruction.md].

## Sources
[S1] Less Gaussians, Texture More: 4K Feed-Forward Textured Splatting, https://doi.org/10.48550/arXiv.2603.25745, fetched 2026-10-30 (unofficial)

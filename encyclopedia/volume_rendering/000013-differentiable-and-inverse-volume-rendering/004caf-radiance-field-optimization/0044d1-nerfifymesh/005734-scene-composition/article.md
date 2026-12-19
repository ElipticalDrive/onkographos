# Scene Composition

Also called: Composed iVR-GS

## Overview
Scene Composition is a method for assembling multiple independent NeRF or Gaussian Splatting models into a unified global scene without retraining the underlying radiance fields [S1, S2, S3]. It solves the problem of scalable scene building and editing, where traditional cross-scene training imparts inductive biases (such as texture bleeding) and prevents the addition of new objects without full retraining [S3]. It sets itself apart from siblings like [NeuMesh Texture Filling](13246-neumesh-texture-filling.md) by focusing on the post-hoc assembly of pre-trained models rather than texture synthesis, and from [Vosh Hybrid Rendering](15204-vosh-hybrid-rendering.md) by utilizing explicit depth-based or mask-based compositing rather than hybrid rasterization [S2, S3].

## How it works
The method operates on two primary representations: NeRFifyMesh (geometry-based NeRFs) and iVR-GS (editable Gaussian Splatting) [S1, S2]. The core logic involves transforming local model coordinates to a global frame, rendering each model independently, and combining the results [S2, S3].

### Inputs and Outputs
- **Inputs**: A set of $N$ pre-trained local models $\{M_1, \dots, M_N\}$, each with a defined pose $T_{wi} \in SE(3)$ in the global world frame [S2]. For NeRFifyMesh, inputs include the local NeRF functions and depth buffers [S2]. For iVR-GS, inputs include quantized Gaussian attributes and palette colors [S1].
- **Outputs**: A single composite image and depth map for a given camera view in the global frame [S2].

### Data Structures
1.  **NeRFifyMesh Model**:
    -   Local coordinate frame normalized to a unit cube [S2].
    -   Pose $T_{wi}$: $4 \times 4$ transformation matrix mapping local to world coordinates [S2].
    -   Radiance field function $f_i(\mathbf{x})$ returning RGB and density/depth [S2].
2.  **iVR-GS Model**:
    -   **Editable Gaussians**: Explicit primitives [S1].
    -   **Attributes**: Mean $\mu$, covariance $n$, and other attributes stored with shared codebooks for compression [S1].
    -   **Palette Color $c_p$**: A global parameter for each basic scene, allowing color editing without modifying individual Gaussian colors [S1].
    -   **Quantization State**: Indices for shared codebooks and exact values for $\mu$ and $n$ saved for decompression [S1].

### Algorithm Steps

#### Variant A: NeRFifyMesh Composition (Depth-Based Blending)
This variant composes NeRF models by resolving occlusions via depth sorting in the 2D image plane [S2].

1.  **Ray Casting**: For each pixel in the target image, cast a ray $r_w(t)$ from the virtual camera in the global world frame:
    $$ r_w(t) = o_w + t\vec{d}_w $$
    where $o_w$ is the ray origin and $\vec{d}_w$ is the ray direction [S2].

2.  **Local Transformation**: For each model $i$, transform the ray into the model's local coordinate frame using the inverse of the model's pose $T_{wi}$:
    $$ r_i(t) = T^{-1}_{wi} r_w(t) $$
    where $T_{wi} \in SE(3)$ is the pose of model $i$ in the world frame [S2].

3.  **Local Rendering**: Evaluate the local NeRF model $i$ along the transformed ray $r_i(t)$ to obtain the local RGB color $C_i$ and depth $D_i$ [S2].

4.  **Depth-Based Compositing**:
    -   Collect all $(C_i, D_i)$ pairs for the pixel from all models that intersect the ray.
    -   Sort the models by depth $D_i$ in back-to-front order.
    -   Blend the RGB outputs back-to-front using the corresponding depth values to resolve occlusions [S2].

#### Variant B: iVR-GS Composition (Mask-Based Blending)
This variant composes Gaussian Splatting models using pixel-level masks to prevent texture bleeding and allow independent editing [S3].

1.  **Preparation**:
    -   Decompress each model from its quantized format.
    -   Append the attribute values of primitives from all basic iVR-GS models into a single parameter list to form the composed model [S1].
    -   Store the palette color $c_p$ for each scene [S1].

2.  **Rasterization and Masking**:
    -   Rasterize the combined point clouds of all scenes to determine which pixel belongs to which scene [S3].
    -   Generate a binary mask $M_i$ for each scene $i$, where $M_i(p) = 1$ if pixel $p$ belongs to scene $i$, and $0$ otherwise [S3].

3.  **Independent Rendering**:
    -   Render each scene separately using its respective attribute field network (AFNet) and a shared U-Net for refinement [S3].
    -   Let $I_i$ be the rendered image for scene $i$.

4.  **Masked Combination**:
    -   Multiply each rendered image by its corresponding scene mask: $I'_i = I_i \times M_i$.
    -   Sum the masked images to obtain the final result: $I_{final} = \sum_{i=1}^{N} I'_i$ [S3].

#### Variant C: iVR-GS Editing
After composition, the scene can be edited by modifying the global parameters [S1].
-   **Color Editing**: Replace the palette color $c_p$ of a specific basic iVR-GS model with a new color $c'_p$ [S1].
-   **Opacity/Light Editing**: Scale opacity or adjust light magnitude/direction by modifying the editable Gaussian attributes directly [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def transform_ray_to_local(ray_origin, ray_direction, T_wi_inv):
    """Apply inverse SE(3) transformation to ray origin and direction."""
    origin_h = np.append(ray_origin, 1.0)
    dir_h = np.append(ray_direction, 0.0)
    local_origin = (T_wi_inv @ origin_h)[:3]
    local_direction = (T_wi_inv @ dir_h)[:3]
    return local_origin, local_direction

def generate_scene_masks(models, image_shape):
    """Rasterize combined point clouds to determine scene membership per pixel."""
    H, W = image_shape
    masks = np.zeros((len(models), H, W), dtype=np.float32)
    # [G] Standard rasterization projects 3D primitives to 2D image plane.
    for i, model in enumerate(models):
        for point in model.point_cloud:
            u, v = project_to_image(point, image_shape)
            if 0 <= u < W and 0 <= v < H:
                masks[i, int(v), int(u)] = 1.0
    return masks

def project_to_image(point, image_shape):
    """Simplified perspective projection to image coordinates."""
    H, W = image_shape
    u = (point[0] * W) + W / 2
    v = (point[1] * H) + H / 2
    return u, v

def compose_nerfify_mesh(rays_global, models, image_shape):
    H, W = image_shape
    composite_rgb = np.zeros((H, W, 3))
    composite_depth = np.full((H, W), np.inf)

    for y in range(H):
        for x in range(W):
            ray_origin = rays_global[y, x, :3]
            ray_direction = rays_global[y, x, 3:]
            contributions = []
            for model in models:
                T_wi_inv = np.linalg.inv(model.T_wi)
                local_origin, local_direction = transform_ray_to_local(ray_origin, ray_direction, T_wi_inv)
                # [G] Local NeRF evaluation along ray
                rgb_local, depth_local = model.evaluate(local_origin, local_direction)
                contributions.append({'rgb': rgb_local, 'depth': depth_local})
            # Sort back-to-front (largest depth to smallest depth)
            contributions.sort(key=lambda k: k['depth'], reverse=True)
            accumulated_alpha = 0.0
            final_rgb = np.zeros(3)
            for contrib in contributions:
                rgb = contrib['rgb']
                depth = contrib['depth']
                # [G] Standard volumetric alpha blending
                alpha = 1.0 - np.exp(-contrib.get('density', 0.1) * 0.1)
                weight = alpha * (1.0 - accumulated_alpha)
                final_rgb += weight * rgb
                accumulated_alpha += weight
                if depth < composite_depth[y, x]:
                    composite_depth[y, x] = depth
            composite_rgb[y, x] = final_rgb
    return composite_rgb, composite_depth

def compose_ivr_gs(models, image_shape):
    H, W = image_shape
    composite_rgb = np.zeros((H, W, 3))
    masks = generate_scene_masks(models, image_shape)
    rendered_images = []
    for model in models:
        img = model.render()
        rendered_images.append(img)
    for i, img in enumerate(rendered_images):
        composite_rgb += img * masks[i]
    return composite_rgb

def edit_ivr_gs_color(composed_model, scene_id, new_palette_color):
    composed_model.palette_colors[scene_id] = new_palette_color
```

### Parameters and Edge Cases
-   **Pose Accuracy**: The accuracy of $T_{wi}$ is critical [S2].
-   **Coordinate Normalization**: NeRFifyMesh models must be normalized to a unit cube before composition to ensure consistent scaling in the global frame [S2].
-   **Texture Bleeding**: In mask-based composition, if masks are not precise (e.g., due to overlapping bounding boxes or imprecise rasterization), texture bleeding can occur between scenes [S3].
-   **Occlusion Handling**: The NeRFifyMesh depth-based method handles inter-object occlusions correctly [S2]. The iVR-GS mask-based method assumes disjoint pixel ownership and does not handle occlusions between overlapping scenes unless the masks are generated via depth testing [S3].

## Subtopics

### Composite Scene Rendering (NeRF + MuJoCo)
A variant where dynamic objects rendered by a physics engine (MuJoCo) are overlaid on a static scene rendered by NeRF [S4]. It assumes dynamic objects are always in the foreground [S4]. **Pitfall**: This overlay approach does not handle occlusions between the dynamic objects and the static NeRF scene [S4].

## Operating characteristics
-   **Time Complexity**: Linear with respect to the number of models $N$ and pixels $P$ [S2, S3]. For NeRFifyMesh, each pixel requires $N$ ray evaluations. For iVR-GS, it requires $N$ full renders plus rasterization [S3].
-   **Memory Complexity**: Linear with respect to the number of models [S1]. No additional global network weights are needed; only the individual model weights and composed attribute lists are stored [S1].
-   **Strengths**:
    -   **Editability**: Allows adding new scenes or editing existing ones (color, opacity) without retraining the entire composition [S1, S3].
    -   **No Texture Bleeding**: The pixel-level masking in iVR-GS avoids the inductive bias issues of shared U-Nets in cross-scene training [S3].
    -   **Modularity**: Supports integrating standard NeRF scenes with NeRFifyMesh models [S2].
-   **Limitations**:
    -   **Mask Precision**: The iVR-GS mask method requires precise rasterization to avoid artifacts when scenes overlap in 3D space [S3].
    -   **Performance**: Rendering multiple models per pixel scales linearly with $N$, requiring optimized rasterization (e.g., OpenGL) for real-time performance [S3].
-   **When to Use**: Ideal for robotics scene building, simulation environments, and dynamic editing where models are pre-trained and need to be assembled or modified [S2, S4].

## Background
Scene Composition was introduced as part of the NeRFifyMesh pipeline [S2] and the iVR-GS framework [S1]. NeRFifyMesh (2026) focused on converting textured meshes to NeRFs and composing them for robotics [S2]. iVR-GS (2025) introduced editable Gaussians and a mask-based composition method to solve texture bleeding and editing flexibility issues inherent in cross-scene training [S1]. A related approach, NeRF2Real (2023), used simple overlay composition for MuJoCo simulations [S4].

## Sources
[S1] iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3567121, fetched 2026-10-26
[S2] NeRFifyMesh: Optimizing Neural Radiance Fields from Textured Meshes for Robotics Scene Building, https://doi.org/10.48550/arxiv.2610.10387, fetched 2026-10-26
[S3] Frequency-Modulated Point Cloud Rendering with Easy Editing, https://doi.org/10.1109/cvpr52729.2023.00020, fetched 2026-10-29
[S4] NeRF2Real: Sim2real Transfer of Vision-guided Bipedal Motion Skills using Neural Radiance Fields, https://doi.org/10.1109/icra48891.2023.10161544, fetched 2026-10-29

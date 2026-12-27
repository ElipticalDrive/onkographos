# GO-NeRF

Also called: Generating Objects in Neural Radiance Fields

## Overview
GO-NeRF is a pipeline that generates text-prompt-controlled 3D virtual objects at user-specified locations within an existing 3D environment represented as a NeRF, preserving unchanged scene content and maintaining compatibility with various NeRF representations [S1]. It distinguishes itself from general NeRF editing methods by using a compositional rendering formulation with optimized 3D-aware opacity maps to handle occlusions and prevent unintended modifications to the original scene, while leveraging 2D text-guided image inpainting priors from diffusion models for context-aware generation [S1].

## How it works
**Inputs:**
1. A pre-trained NeRF representation of an existing 3D scene [S1].
2. A text prompt describing the object to generate [S1].
3. Three 2D points selected by the user on a rendered image of the scene to define the region of interest [S1].
4. Optional: A reference image for style guidance [S1].

**Outputs:**
1. A new NeRF representation for the generated object, defined within a 3D bounding box [S1].
2. A composited final image $I_v$ containing the original scene and the generated object [S1].

**Data Structures:**
*   **Scene NeRF:** Standard MLP-based or grid-based NeRF representation (e.g., InstantNGP or vanilla NeRF) storing density $\sigma$ and color $c$ [S1].
*   **Object NeRF:** A separate NeRF representation defined only within the 3D bounding box, storing density $\sigma_o$ and color $c_o$ [S1].
*   **3D Bounding Box:** Defined by 3D coordinates derived from user input [S1].

**Numbered Steps:**
1.  **User Interface & Region Definition:** The user selects three 2D points on a rendered image of the pre-trained scene. These points are converted into a 3D bounding box within the scene using depth information, perspective projection, and cross-product operations [S1].
2.  **Scene Rendering:** Render the pre-trained scene NeRF using pre-defined cameras $C$ to generate RGB-D images $(S, D)$ of the 3D scene, where $S$ is the scene color and $D$ is the depth [S1].
3.  **Object Generation (Optimization):** Optimize the Object NeRF within the 3D bounding box. This involves volume rendering to produce RGB images $G_v$ and opacity maps $O_v$ [S1]. The optimization is guided by text prompts using Score Distillation Sampling (SDS) distilled from 2D text-guided image inpainting priors [S1].
4.  **Compositional Rendering:** Composite the rendered scene and the generated object using the 3D-aware opacity map to handle occlusions and create the final output $I_v$ [S1].

**Formulas:**
*   **Object Volume Rendering:** The object's RGB image $G_v$ and opacity map $O_v$ are computed via standard volume rendering along rays passing through the 3D bounding box [S1].
    $$ G_v = \int_{t_n}^{t_f} T(t) \mathbf{c}_o(t) \alpha(t) dt $$
    $$ O_v = \int_{t_n}^{t_f} T(t) \alpha(t) dt $$
    Where $T(t) = \exp(-\int_{t_n}^{t} \sigma_o(s) ds)$ is the accumulated transmittance, $\mathbf{c}_o(t)$ is the object color, and $\alpha(t)$ is the differential opacity [S1].
*   **Compositional Rendering:** The final image $I_v$ is created by blending the scene $S$ and the generated object $G_v$ using the opacity map $O_v$ [S1].
    $$ I_v = S \cdot (1 - O_v) + G_v $$
    This formulation ensures that pixels occluded by the object are replaced by the object's color, while unoccluded pixels retain the original scene content [S1].

**Optimization Strategy & Loss Functions:**
*   **Score Distillation Sampling (SDS):** Distill 2D text-guided image inpainting priors from diffusion models to optimize the object's NeRF [S1]. This allows leveraging scene context for synthesis [S1].
*   **Saturation Regularizer:** To address SDS-based oversaturation, a regularizer aligns the saturation of synthesized objects with the overall tone of the scene [S1].
*   **Random Background Replacement:** To eliminate artifacts that share color with the scene background (e.g., floaters), the scene context is randomly replaced with a random background at a certain ratio during training [S1].
*   **Style Guidance:** A reference-image-guided feature space loss uses feature space similarity to guide the style of the generated objects [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def go_nerf_pipeline(scene_nerf, text_prompt, user_points_2d, reference_image=None, cameras=None, num_iterations=1000, background_ratio=0.5):
    # Step 1 & 2: Region Definition
    # Render depth map for the scene using provided cameras
    scene_depth = scene_nerf.render_depth(cameras)
    # Convert 2D points to 3D bounding box using depth and camera intrinsics
    bounding_box_3d = convert_2d_to_3d_box(user_points_2d, scene_depth, cameras.intrinsics)
    
    # Step 3: Scene Rendering
    scene_rgb, scene_opacity, scene_depth = scene_nerf.render(cameras)
    
    # Initialize Object NeRF parameters (e.g., random weights)
    object_nerf_params = torch.zeros_like(scene_nerf.params)
    
    # Step 4: Object Generation (Optimization Loop)
    for iteration in range(num_iterations):
        # Sample rays passing through the bounding box
        rays = sample_rays_through_box(bounding_box_3d, cameras)
        
        # Render object RGB and opacity along rays
        object_rgb, object_opacity = volume_render_object(object_nerf_params, rays)
        
        # Composite with scene
        final_image = composite(scene_rgb, object_rgb, object_opacity)
        
        loss = 0.0
        
        # SDS Loss from Diffusion Model
        diffusion_loss = compute_sds_loss(final_image, text_prompt)
        loss += diffusion_loss
        
        # Saturation Regularizer
        saturation_loss = compute_saturation_regularization(object_rgb, scene_rgb)
        loss += saturation_loss
        
        # Random Background Replacement for Artifact Mitigation
        if random() < background_ratio:
            random_bg = torch.rand_like(scene_rgb)
            final_image_bg = composite(random_bg, object_rgb, object_opacity)
            artifact_loss = compute_sds_loss(final_image_bg, text_prompt)
            loss += artifact_loss
        
        # Style Guidance (if reference image provided)
        if reference_image is not None:
            style_loss = compute_feature_space_similarity(object_rgb, reference_image)
            loss += style_loss
            
        # Update Object NeRF parameters
        object_nerf_params = optimize(object_nerf_params, loss)
        
    return object_nerf_params, bounding_box_3d

def convert_2d_to_3d_box(points_2d, depth_map, intrinsics):
    # Backproject 2D points to 3D using depth and intrinsics
    points_3d = [backproject(p, depth_map, intrinsics) for p in points_2d]
    # Compute axis-aligned bounding box from 3D points
    min_coords = torch.min(torch.stack(points_3d), dim=0).values
    max_coords = torch.max(torch.stack(points_3d), dim=0).values
    return (min_coords, max_coords)

def sample_rays_through_box(box, cameras):
    # Generate rays from camera origins through image pixels
    rays = generate_rays(cameras)
    # Filter rays that intersect the 3D bounding box
    return [r for r in rays if ray_box_intersect(r, box)]

def volume_render_object(params, rays):
    # Standard discrete volume rendering along rays
    rgb = torch.zeros_like(rays.colors)
    opacity = torch.zeros_like(rays.depth)
    for ray in rays:
        t_vals = torch.linspace(ray.t_near, ray.t_far, steps=128)
        z_vals = t_vals
        sigma = params.density(ray.origins, z_vals)
        alpha = 1.0 - torch.exp(-sigma * torch.diff(z_vals, prepend=torch.tensor(0.0)))
        transmittance = torch.cumprod(torch.exp(-sigma * torch.diff(z_vals, prepend=torch.tensor(0.0))), dim=-1)
        weights = alpha * transmittance
        rgb = torch.sum(weights.unsqueeze(-1) * params.color(ray.origins, z_vals), dim=-1)
        opacity = torch.sum(weights, dim=-1)
    return rgb, opacity

def compute_sds_loss(image, prompt):
    # Standard Score Distillation Sampling formulation [G]
    # Computes gradient of diffusion model noise prediction w.r.t. NeRF parameters
    t = torch.randint(0, 1000, (1,)).item()
    noise = torch.randn_like(image)
    x_t = image * torch.sqrt(alphas_cumprod[t]) + noise * torch.sqrt(1 - alphas_cumprod[t])
    pred_noise = diffusion_model.predict_noise(x_t, prompt)
    grad = pred_noise - noise
    return torch.mean(grad ** 2)

def compute_saturation_regularization(object_rgb, scene_rgb):
    # Align object saturation with scene tone [G]
    obj_sat = torch.mean(torch.std(object_rgb, dim=-1))
    scene_sat = torch.mean(torch.std(scene_rgb, dim=-1))
    return torch.mean((obj_sat - scene_sat) ** 2)

def compute_feature_space_similarity(object_rgb, reference_image):
    # Feature space similarity loss [G]
    obj_feat = feature_extractor(object_rgb)
    ref_feat = feature_extractor(reference_image)
    return torch.mean((obj_feat - ref_feat) ** 2)

def composite(scene_rgb, object_rgb, object_opacity):
    # Compositional rendering using 3D-aware opacity map
    return scene_rgb * (1 - object_opacity) + object_rgb
```

**Edge Cases and Pitfalls:**
*   **Oversaturation:** SDS-based optimization can lead to oversaturated objects. The saturation regularizer is required to align object tone with the scene [S1].
*   **Background Artifacts:** Artifacts may arise that share color with the scene background. Randomly replacing the scene context with a random background during training helps eliminate these artifacts [S1].
*   **Occlusion Handling:** Incorrect opacity maps can lead to unintended modifications of the original scene. The 3D-aware opacity map and compositional rendering formulation are critical for handling occlusions correctly [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Extensive experiments on public datasets including forward-facing and 360° scenes show superior performance in both quantitative and qualitative evaluations [S1].
*   **Strengths:** Preserves unchanged scene content, handles occlusions via 3D-aware opacity maps, compatible with various NeRF representations (e.g., InstantNGP, NeRF), leverages 2D diffusion priors for high-quality text-guided generation [S1].
*   **Limitations:** Requires user interaction to define the region of interest (three points). SDS optimization can suffer from oversaturation and artifacts if not properly regularized [S1].
*   **When to use:** When generating context-compatible 3D virtual objects from text prompts at specific locations within an established 3D scene is required [S1].
*   **When not to use:** When automatic region selection is preferred over user-defined regions, or when the scene representation is not compatible with NeRF-based volume rendering [S1].

## Background
GO-NeRF was proposed to address the relatively unexplored domain of generating high-quality 3D objects and seamlessly integrating them into existing 3D scenes for Virtual Reality (VR) content creation [S1]. The method was introduced in the paper "GO-NeRF: Generating Objects in Neural Radiance Fields for Virtual Reality Content Creation" [S1]. It builds on the principles of NeRF [S1] and Score Distillation Sampling (SDS) [S1], extending them with compositional rendering and context-aware learning objectives [S1].

## Sources
[S1] GO-NeRF: Generating Objects in Neural Radiance Fields for Virtual Reality Content Creation, https://doi.org/10.1109/tvcg.2025.3549558, fetched 2026-10-29

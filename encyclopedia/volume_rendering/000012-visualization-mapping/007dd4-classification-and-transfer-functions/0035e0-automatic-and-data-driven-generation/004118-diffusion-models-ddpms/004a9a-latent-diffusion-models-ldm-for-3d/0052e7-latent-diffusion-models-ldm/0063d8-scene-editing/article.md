# Scene Editing

Also called: 3D Latent Region Resampling, Editing scenes by changing trained neural descriptors, Interactive Editing, Latent Inpainting, Neural descriptor editing, Scene manipulation

## Overview
Scene editing modifies specific spatial regions of a generated 3D scene without retraining the underlying representation or regenerating the entire scene [S3, S4]. It enables localized modifications such as moving, removing, or adding objects by directly manipulating trained neural descriptors [S3] or resampling regions in a 3D coarse latent [S4]. Unlike global latent resampling which regenerates the entire scene, this method allows localized modifications by inpainting only a selected region of the coarse latent $c$ [S4].

## How it works
The method operates on three primary paradigms: diffusion-based latent resampling for neural field representations [S4], direct attribute manipulation for neural descriptor/point cloud representations [S3, S1], and semantic object-aware editing [S2].

### Inputs and Outputs
*   **Inputs:**
    *   A trained 3D scene representation. This may be a **3D coarse latent** $c$ [S4], a set of **neural descriptors** $D$ associated with a **point cloud** $P$ [S3], or **editable Gaussian attributes** [S1].
    *   A **mask** or spatial range defining the region to edit. For point clouds, this is defined as $\{(x, y, z) | x \in (x_{min}, x_{max}), y \in (y_{min}, y_{max}), z \in (z_{min}, z_{max})\}$ [S3].
    *   **Conditional inputs** for the diffusion model (e.g., text prompts, reference images) or new attribute values (e.g., new palette color $c'_p$) [S1, S4].
*   **Outputs:**
    *   An edited scene representation (updated $c$, updated $D$, or updated Gaussian attributes) [S1, S3, S4].
    *   Rendered images $I_{x,y}$ from novel viewpoints [S3].

### Data Structures
1.  **3D Coarse Latent ($c$):** A 3D grid or tensor representing the scene's coarse geometry and appearance, used as the target for region resampling in diffusion models [S4].
2.  **Neural Descriptors ($D$):** Feature vectors associated with points in the point cloud $P$, learned to represent scene appearance [S3].
3.  **Point Cloud ($P$):** A set of 3D coordinates $\{(x, y, z)\}$ representing the scene geometry [S3].
4.  **Editable Gaussian Attributes:** Parameters including color palette $c_p$, opacity, and shading coefficients $k_a, k_d, k_s, \beta$ [S1].

### Steps

#### Paradigm A: Diffusion-Based Latent Resampling (Neural Field-LDM)
This approach uses a pre-trained Latent Diffusion Model (LDM) to inpaint a region of the 3D coarse latent $c$ [S4].

1.  **Define Edit Region:** Identify the spatial region in the 3D coarse latent $c$ to be modified [S4].
2.  **Iterative Denoising with Masking:**
    *   At each denoising step $t$ of the diffusion process:
        *   **Noise Kept Region:** Add noise to the spatial region of $c$ that is intended to be *kept* (unchanged) [S4].
        *   **Concatenate:** Concatenate the noised "kept" region with the region being newly sampled (the "edit" region) [S4].
        *   **Diffusion Step:** Pass the concatenated latent representation through the diffusion model [S4].
        *   **Reconstruction Guidance:** Apply reconstruction guidance to harmonize the boundary between the sampled (new) and kept (original) regions [S4].
3.  **Update Coarse Latent:** After the diffusion process converges, obtain the updated coarse latent $c$ [S4].
4.  **Fine Latent Resampling:** Re-sample the fine latent conditioned on the new coarse latent $c$ to refine details [S4].

#### Paradigm B: Neural Descriptor/Point Cloud Editing (READ)
This approach modifies trained neural descriptors without retraining [S3].

1.  **Define Spatial Range:** Define the bounding box for the object to edit, e.g., $\{(x, y, z) | x \in (x_{min}, x_{max}), y \in (y_{min}, y_{max}), z \in (z_{min}, z_{max})\}$ [S3].
2.  **Modify Descriptors/Geometry:**
    *   **Move/Remove:** Change the position $p' = (x', y', z')$ of the neural descriptors $D$ within the defined range [S3].
    *   **Add/Remove Objects:** Add or remove new objects into the scene representation by modifying the point cloud $P$ and descriptors $D$ [S2].
    *   **Clone:** Replicate the MLP parameters for all objects in the scene to clone objects [S2].
3.  **Render:** Synthesize novel views using the projection function:
    $$ I_{x,y} = \psi_{pr}(P, D, C, \theta) $$
    where $\psi_{pr}$ denotes projection and rasterization, $P$ is the point cloud, $D$ is the neural descriptors, $C$ is camera parameters, and $\theta$ are network parameters [S3].

#### Paradigm C: Gaussian Splatting Attribute Editing (iVR-GS)
This approach directly adjusts editable Gaussian attributes [S1].

1.  **Color Editing:** Replace the global palette color $c_p$ with a new palette color $c'_p$ [S1].
2.  **Opacity Editing:** Adjust opacity by directly scaling the opacity term [S1].
3.  **Lighting Editing:** Scale attributes $k_a, k_d, k_s$, and $\beta$ to adjust the magnitudes of shading terms [S1].
4.  **Light Direction Editing:** Render with a new light direction using the Blinn-Phong equation based on primitive normals $n$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def edit_scene_diffusion(coarse_latent_c, mask, diffusion_model, guidance_strength=1.0, num_steps=50):
    """Edit a 3D scene using latent diffusion inpainting."""
    current_latent = [row[:] for row in coarse_latent_c]  # Deep copy
    # Standard DDPM noise schedule parameters [G]
    sqrt_alpha_bars = [math.sqrt(alpha_bar(t, num_steps)) for t in range(num_steps, 0, -1)]
    sqrt_alphas = [math.sqrt(alpha(t, num_steps)) for t in range(num_steps, 0, -1)]
    sqrt_one_minus_alpha_bars = [math.sqrt(1.0 - alpha_bar(t, num_steps)) for t in range(num_steps, 0, -1)]

    for i, t in enumerate(range(num_steps, 0, -1)):
        # 1. Add noise to the kept region
        noise = [[random.gauss(0, 1) for _ in row] for row in current_latent]
        kept_region = [[current_latent[r][c] for c in range(len(current_latent[0])) if not mask[r][c]] for r in range(len(current_latent))]
        noised_kept = [[kept_region[k][j] + sqrt_alpha_bars[i] * kept_region[k][j] + sqrt_one_minus_alpha_bars[i] * noise[r][c] 
                        for j in range(len(kept_region[0]))] for k, r in enumerate(range(len(current_latent))) for c in range(len(current_latent[0])) if not mask[r][c]]

        # 2. Concatenate with the edit region
        edit_region = [[current_latent[r][c] for c in range(len(current_latent[0])) if mask[r][c]] for r in range(len(current_latent))]
        concatenated = [row[:] for row in current_latent]
        # Reconstruct concatenated tensor from regions (simplified indexing for clarity)
        for r in range(len(current_latent)):
            for c in range(len(current_latent[0])):
                if mask[r][c]:
                    concatenated[r][c] = edit_region[r][c]
                else:
                    concatenated[r][c] = noised_kept[r][c]

        # 3. Pass through diffusion model
        predicted_noise = diffusion_model.predict_noise(concatenated, t)

        # 4. Apply reconstruction guidance [G]
        if guidance_strength > 0:
            # Gradient step to harmonize boundaries between sampled and kept regions [S4]
            reconstructed = diffusion_model.decode(concatenated)
            boundary_loss = compute_boundary_loss(reconstructed, current_latent, mask)
            predicted_noise = [[predicted_noise[r][c] - guidance_strength * boundary_loss.dr[r][c] for c in range(len(predicted_noise[0]))] for r in range(len(predicted_noise))]

        # 5. Update latent for next step (DDIM update [G])
        current_latent = [[current_latent[r][c] - sqrt_one_minus_alpha_bars[i] * predicted_noise[r][c] 
                           for c in range(len(current_latent[0]))] for r in range(len(current_latent))]
        if i < len(sqrt_alphas) - 1:
            current_latent = [[current_latent[r][c] + sqrt_one_minus_alpha_bars[i+1] * 
                               ((current_latent[r][c] - sqrt_alpha_bars[i+1] * current_latent[r][c]) / sqrt_one_minus_alpha_bars[i])
                               for c in range(len(current_latent[0]))] for r in range(len(current_latent))]
    return current_latent

def edit_scene_descriptors(point_cloud_P, descriptors_D, edit_box, new_position=None):
    """Edit a scene by modifying neural descriptors and point cloud positions."""
    xmin, xmax, ymin, ymax, zmin, zmax = edit_box
    mask = [
        (point_cloud_P[i][0] >= xmin) & (point_cloud_P[i][0] <= xmax) &
        (point_cloud_P[i][1] >= ymin) & (point_cloud_P[i][1] <= ymax) &
        (point_cloud_P[i][2] >= zmin) & (point_cloud_P[i][2] <= zmax)
        for i in range(len(point_cloud_P))
    ]
    edited_P = [p[:] for p in point_cloud_P]
    edited_D = [d[:] for d in descriptors_D]
    
    if new_position is not None:
        for i in range(len(mask)):
            if mask[i]:
                edited_P[i] = list(new_position)
    else:
        # Remove or Add objects: set descriptors to background or append new points
        pass
        
    return edited_P, edited_D

def edit_gaussian_attributes(gaussians, color_edit=None, opacity_scale=1.0, light_dir=None):
    """Edit Gaussian Splatting attributes."""
    if color_edit is not None:
        gaussians.palette_color = color_edit
    if opacity_scale != 1.0:
        gaussians.opacity = [o * opacity_scale for o in gaussians.opacity]
    if light_dir is not None:
        # Scale shading attributes based on light direction [S1]
        gaussians.ka = [k * light_dir.magnitude for k in gaussians.ka]
        gaussians.kd = [k * light_dir.magnitude for k in gaussians.kd]
        gaussians.ks = [k * light_dir.magnitude for k in gaussians.ks]
        gaussians.beta = [b * light_dir.magnitude for b in gaussians.beta]
    return gaussians
```

### Parameters
*   **$c$**: The 3D coarse latent representation of the scene, which serves as the target for region resampling and conditioning [S4].
*   **$\psi_{pr}$**: The projection and rasterization function [S3].
*   **$P, D, C, \theta$**: Point cloud, neural descriptors, camera parameters, and network parameters, respectively [S3].
*   **$k_a, k_d, k_s, \beta$**: Shading attributes for ambient, diffuse, specular, and exponent terms in the Blinn-Phong model [S1].
*   **$c_p, c'_p$**: Original and new palette colors [S1].

### Edge Cases and Pitfalls
*   **Boundary Artifacts:** When inpainting, the boundary between the sampled and kept regions can show discontinuities. Reconstruction guidance is required to harmonize these boundaries [S4].
*   **Topology Holes:** The lack of topology information in point clouds can lead to holes and bleeding when editing descriptors [S3].
*   **Precision:** Editing requires precise spatial masking. Incorrect bounding boxes may edit unintended objects or fail to edit the target [S3].
*   **Re-training:** While the method claims to avoid retraining, some approaches (like iVR-GS) may require inverse volume exploration or post-optimization (e.g., Score Distillation Sampling) to achieve high-quality results [S1, S4].

## Operating characteristics
*   **Time Complexity:** Depends on the number of diffusion sampling steps [S4].
*   **Memory Complexity:** Requires storing the coarse latent $c$ or the full point cloud and descriptors $P, D$ [S3, S4].
*   **Strengths:**
    *   Allows localized modifications without regenerating the entire scene [S4].
    *   Enables diverse scene variations (e.g., moving cars, changing weather) without retraining [S3].
    *   Supports complex edits like object cloning and pose changes [S2].
*   **Limitations:**
    *   Quality may suffer at the boundaries of edited regions without guidance [S4].
    *   Topology issues in point-cloud-based methods can cause visual artifacts [S3].
    *   Requires a pre-trained model (LDM or neural field) [S3, S4].
*   **When to Use:** When localized changes (moving, removing, adding objects) are needed in a 3D scene representation, especially for autonomous driving simulations or interactive visualization [S3, S4].
*   **When Not to Use:** When global scene consistency is more critical than localized editability, or when computational resources for diffusion sampling are unavailable [S4].

## Background
Scene editing in neural scene representations emerged alongside the rise of neural fields and Gaussian splatting. The READ method (2023) demonstrated that neural descriptors learned from point clouds could be edited without retraining, enabling dynamic object manipulation for autonomous driving scenes [S3]. Concurrently, NeuralField-LDM (2023) applied latent diffusion models to 3D scene generation, introducing the concept of latent inpainting for scene editing [S4]. iVR-GS (2025) further refined this by making Gaussian splatting attributes directly editable, allowing for inverse volume exploration and precise control over lighting and color [S1]. These methods collectively shift the paradigm from static neural rendering to interactive, editable 3D scenes.

## Sources
[S1] iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3567121, fetched 2026-10-26
[S2] Panoptic Neural Fields: A Semantic Object-Aware Neural Scene Representation, https://doi.org/10.1109/cvpr52688.2022.01253, fetched 2026-10-26
[S3] READ: Large-Scale Neural Scene Rendering for Autonomous Driving, https://doi.org/10.1609/aaai.v37i2.25238, fetched 2026-10-29
[S4] NeuralField-LDM: Scene Generation with Hierarchical Latent Diffusion Models, https://doi.org/10.1109/cvpr52729.2023.00821, fetched 2026-10-29

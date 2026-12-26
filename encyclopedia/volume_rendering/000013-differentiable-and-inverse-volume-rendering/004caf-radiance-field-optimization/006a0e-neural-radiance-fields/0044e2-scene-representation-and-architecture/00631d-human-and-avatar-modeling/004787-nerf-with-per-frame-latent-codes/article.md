# NeRF with Per-Frame Latent Codes

Also called: NeRFace, NeRF with Facial Expression Coefficients

## Overview
NeRFace is a dynamic neural radiance field method for human face reenactment and expression editing from monocular video [S2, unofficial]. It extends the static NeRF formulation by conditioning the radiance field on facial blendshape parameters derived from a morphable model and a learnable per-frame latent code [S1]. Unlike methods that rely solely on geometric deformation fields, NeRFace uses the latent codes to compensate for missing tracking information (such as the shoulders) and tracking errors, allowing the network to implicitly learn appearance variations not captured by the explicit blendshapes [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training views from a monocular video sequence [S2, unofficial].
*   **Outputs:** Novel views of the face with arbitrary expressions; rendered images.
*   **Assumption:** The background is static and known, so the radiance field only models the face [S2, unofficial].

**Data Structures:**
*   **Blendshape Parameters ($\mathbf{b}$):** A 76-dimensional vector representing the facial expression coefficients from a Face2Face morphable model [S1].
*   **Per-Frame Latent Code ($\mathbf{z}_i$):** A learnable vector for each training frame $i$, used to compensate for tracking errors and missing information [S2, unofficial].
*   **Neural Radiance Field ($F$):** An MLP that takes canonical position, blendshape parameters, and the per-frame latent code as input to predict density $\sigma$ and color $\mathbf{c}$ [S2, unofficial].

**Method Steps:**
1.  **Tracking:** Use a face tracker to reconstruct the face blendshape parameters $\mathbf{b}$ and camera pose for each training view [S2, unofficial].
2.  **Canonical Mapping:** Map the 3D position $\mathbf{x}$ from the observation space to a canonical space $\mathbf{x}'$ using the blendshape parameters $\mathbf{b}$ [G].
3.  **Conditioning:** The MLP $F$ is conditioned on the blendshape parameters $\mathbf{b}$ and the per-frame latent code $\mathbf{z}_i$ corresponding to the input image [S2, unofficial].
4.  **Rendering:** Render the image by sampling rays, querying $F$ for density $\sigma$ and color $\mathbf{c}$, and performing volume rendering [S2, unofficial].
5.  **Optimization:** Train the MLP weights and the per-frame latent codes $\mathbf{z}_i$ by minimizing the difference between rendered and ground-truth images [S2, unofficial].

**Formulas:**
*   Canonical mapping: $\mathbf{x}' = \mathcal{D}(\mathbf{x}, \mathbf{b})$, where $\mathcal{D}$ is the deformation function driven by blendshapes [G].
*   Radiance field query: $(\sigma, \mathbf{c}) = F(\mathbf{x}', \mathbf{b}, \mathbf{z}_i)$ [S2, unofficial].

**Parameters:**
*   Blendshape coefficient dimension: 76 [S1].
*   Typical training: Monocular video sequence with per-frame latent codes optimized alongside network weights [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Tracking Errors:** The latent code is explicitly used to compensate for errors in the Face2Face tracking [S2, unofficial].
*   **Missing Information:** The latent code compensates for missing tracking information, such as the shoulders, which are not part of the facial blendshape model [S2, unofficial].
*   **Background:** The method assumes a known static background. If the background changes, the method may fail as it only models the face [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Definitions:
# F: MLP predicting (sigma, color) conditioned on canonical position, blendshapes, and latent codes
# z: list of learnable latent codes, one per training frame
# dataset: list of (image, camera_pose, blendshape_params) tuples
# num_epochs: integer, total training iterations
# optimizer: parameter optimizer for F and z
# near, far: float, ray marching bounds
# num_samples: integer, samples per ray

for epoch in range(num_epochs):
    for i, (image, camera_pose, b) in enumerate(dataset):
        rays = generate_rays_from_image(image.shape, camera_pose)
        rendered_colors = []
        for ray in rays:
            # Sample points along ray in observation space
            t_vals = [near + (far - near) * k / (num_samples - 1) for k in range(num_samples)]
            points_obs = [ray.origin + ray.direction * t for t in t_vals]
            
            # Deform to canonical space using blendshapes
            points_canonical = apply_deformation(points_obs, b)
            
            # Query radiance field
            sigma_list, color_list = F(points_canonical, b, z[i])
            
            # Volume rendering
            delta = [t_vals[k+1] - t_vals[k] for k in range(num_samples - 1)]
            alpha = [1.0 - exp(-sigma * d) for sigma, d in zip(sigma_list, delta)]
            T = [1.0]
            for a in alpha[:-1]:
                T.append(T[-1] * (1.0 - a))
            weights = [a * t for a, t in zip(alpha, T)]
            rendered_color = sum(w * c for w, c in zip(weights, color_list))
            rendered_colors.append(rendered_color)
        
        loss = compute_mse_loss(rendered_colors, image)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def generate_rays_from_image(img_shape, camera_pose):
    # Returns list of Ray objects with origin and direction for each pixel [G]
    pass

def apply_deformation(points, blendshapes):
    # Maps observation points to canonical space using blendshapes [G]
    pass

def compute_mse_loss(rendered, ground_truth):
    # Computes mean squared error between rendered and ground truth [G]
    pass
```

## Subtopics

### Neural Body
Uses skeletal deformation (SMPL) for full-body avatars, whereas NeRFace uses facial blendshapes for faces [G] [12176-neural-body.md].

### NeuMan
Uses a different deformation mechanism for human avatars, potentially handling full-body or different priors [G] [12480-neuman.md].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Not given in the sources [G].
*   **Strengths:** Allows direct control over facial expressions via blendshape parameters; latent codes handle tracking inaccuracies and unmodeled regions (shoulders) [S2, unofficial].
*   **Limitations:** Requires a face tracker; assumes static background; limited to facial regions [S2, unofficial].
*   **When to use:** When reenacting or editing facial expressions from monocular video is required [G].
*   **When not to use:** When full-body avatars are needed, or when the background is dynamic [G].

## Background
NeRFace was introduced in December 2020 as one of the first approaches to use a morphable model to implicitly control a neural radiance field for face reenactment [S1][S2, unofficial]. It was developed concurrently with Nerfies and built upon the concept of per-frame latent codes [S1]. The method uses blendshape parameters from the Face2Face morphable model [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)

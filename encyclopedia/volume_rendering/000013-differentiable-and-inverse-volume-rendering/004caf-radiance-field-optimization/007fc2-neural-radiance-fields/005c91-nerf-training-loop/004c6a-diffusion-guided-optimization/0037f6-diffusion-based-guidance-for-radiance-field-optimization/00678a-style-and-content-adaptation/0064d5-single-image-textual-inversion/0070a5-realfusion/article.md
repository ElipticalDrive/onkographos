# RealFusion

Also called: RealFusion optimization, RealFusion training procedure, Zero-1-to-3, single-image 3D reconstruction via diffusion prior

## Overview
RealFusion reconstructs a full 360° photographic 3D model of an arbitrary object from a single input image without requiring 3D supervision or object category assumptions [S3]. It solves the severe ill-posedness of single-view reconstruction by fitting a neural radiance field to the input view while simultaneously using a pre-trained 2D diffusion model as a prior to "dream up" plausible novel views [S3]. Unlike DreamFusion, which relies on generic text prompts and high classifier-free guidance weights that limit diversity, RealFusion uses single-image textual inversion to generate a specific prompt embedding that conditions the diffusion model to respect the input image's details across all viewpoints [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A single image $I_0$ of an object, an automatic object mask $M$ obtained from an off-the-shelf matting model, and a fixed camera pose $\pi_0$ [S3].
*   **Output:** A trained neural radiance field parameterized by $\sigma, c$ representing the 3D geometry and appearance of the object [S3].

**Data Structures:**
The method uses an InstantNGP grid-based radiance field representation [S3].
*   **Feature Grids:** A set of feature grids $\{G_i\}_{i=1}^L$ at multiple resolutions [S3].
*   **Resolution:** Resolutions are chosen as a geometric progression between the coarsest and finest levels [S3].
*   **Configuration:** The implementation uses $L=16$ resolution levels, a feature dimension of 2, and a maximum resolution of 2048 [S3].
*   **Camera:** The reconstruction camera is fixed looking at the origin on a sphere of radius 1.8, at an angle of 15° above the plane [S3].

**Algorithm Steps:**

1.  **Single-Image Textual Inversion (Prompt Engineering):**
    *   Generate random augmentations $g(I_0)$ of the input image $I_0$, where $g \in \mathcal{G}$ [S3].
    *   Treat these augmentations as a mini-dataset $\mathcal{D}_0 = \{g(I_0)\}$ [S3].
    *   Optimize a new token embedding $e(I_0)$ (denoted as `hei`) with respect to the diffusion loss $L_{diff}$, while freezing all other text embeddings and model parameters [S3].
    *   The prompt template is "An image of a hei" [S3]. This embedding captures specific object details, replacing generic text prompts [S3].

2.  **Radiance Field Optimization:**
    *   Initialize the radiance field parameters $\sigma, c$ [S3].
    *   For each optimization step, perform the following:
        *   **Reconstruction Loss:** Render from the fixed reference viewpoint $\pi_0$ to obtain RGB image and opacity $O$ [S3]. Compute the L2 reconstruction error against the input image $I_0$ and the mask $M$ [S3].
        *   **Novel View Sampling:** Sample a random camera pose $\pi$ to obtain a novel view [S3].
        *   **SDS Prior Loss:** Render the novel view $I = R(\cdot; \sigma, c, \pi)$ [S3]. Compute the Score Distillation Sampling (SDS) loss using the frozen diffusion model $\Phi$ and the optimized prompt embedding $e$ [S3].
        *   **Normal Regularization:** Compute surface normals $N$ for the novel view (using finite differences or density gradient) [S3]. Compute the 2D normal regularization loss [S3].
        *   **Shading:** Apply diffuse and textureless shading stochastically throughout optimization, following an initial warmup period of albedo-only shading [S3].
        *   **Gradient Update:** Compute the total gradient and update $\sigma, c$ [S3].

3.  **Coarse-to-Fine Training:**
    *   For the first half of training, optimize only the lower-resolution feature grids $\{G_i\}_{i=1}^{L/2}$ [S3].
    *   In the second half, optimize all feature grids $\{G_i\}_{i=1}^L$ [S3]. This reduces low-level artifacts and produces smoother surfaces [S3].

**Formulas:**

*   **SDS Loss:**
    $$L_{SDS}(\sigma, c; \pi, e, t) = \mathbb{E}_{t,\epsilon} \left[ w(t) \left( \Phi(\alpha_t I + \sigma_t \epsilon; t, e) - \epsilon \right) \cdot \nabla_{(\sigma,c)} I \right]$$
    Where:
    *   $I = R(\cdot; \sigma, c, \pi)$ is the rendered image from viewpoint $\pi$ [S3].
    *   $\Phi$ is the frozen denoising neural network of the pre-trained 2D diffusion model (Stable Diffusion) [S3].
    *   $t$ is the noise level, $\epsilon \sim \mathcal{N}(0, I)$ is the noise sample [S3].
    *   $\alpha_t, \sigma_t$ are the diffusion schedule coefficients [S3].
    *   $w(t)$ is the weighting function [S3].
    *   The Jacobian term for $\Phi$ is omitted to improve quality and reduce memory [S3].

*   **Normal Regularization Loss:**
    $$L_{normals} = \| N - \text{stopgrad}(\text{blur}(N, k)) \|^2$$
    Where:
    *   $N \in \mathbb{R}^{H \times W \times 3}$ are the aggregated normals for the rendered view [S3].
    *   $\text{stopgrad}$ is the stop-gradient operation [S3].
    *   $\text{blur}(N, k)$ is a Gaussian blur with kernel size $k$ (typical value $k=9$) [S3].
    *   Regularization is performed in 2D rather than 3D to reduce variance [S3].

*   **Mask Loss:**
    $$L_{rec,mask} = \| O - M \|^2$$
    Where:
    *   $O$ is the rendered opacity from the fixed reference viewpoint $R(\sigma, \pi_0)$ [S3].
    *   $M$ is the object mask [S3].

*   **Total Loss:**
    $$\nabla_{\sigma,c} L = \nabla L_{SDS} + \lambda_{normals} \cdot \nabla L_{normals} + \lambda_{image} \cdot \nabla L_{image} + \lambda_{mask} \cdot \nabla L_{mask}$$
    Where:
    *   $\lambda_{image} = 5.0$ [S3].
    *   $\lambda_{mask} = 0.5$ [S3].
    *   $\lambda_{normal} = 0.5$ [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def realfusion_training(I0, M, diffusion_model, num_steps, coarse_steps, num_augmentations=10):
    # 1. Single-Image Textual Inversion
    augmentations = [augment_image(I0) for _ in range(num_augmentations)]
    hei_embedding = optimize_textual_inversion_embedding(augmentations, diffusion_model)
    prompt = f"An image of a {hei_embedding}"

    # 2. Initialize Radiance Field (InstantNGP structure)
    radiance_field = instantiate_instantngp(levels=16, feature_dim=2, max_res=2048)
    ref_camera = Camera(position=sphere_point(radius=1.8, angle_deg=15), look_at=(0, 0, 0))

    # 3. Optimization Loop
    for step in range(num_steps):
        # Coarse-to-fine: only optimize lower half of grids in first half of training
        if step < coarse_steps:
            radiance_field.set_active_grids(slice(0, radiance_field.num_grids // 2))
        else:
            radiance_field.set_active_grids(slice(0, radiance_field.num_grids))

        # --- Reconstruction Loss (Fixed Viewpoint) ---
        ref_render = render_radiance_field(radiance_field, ref_camera)
        ref_rgb = ref_render.rgb
        ref_opacity = ref_render.opacity
        loss_image = l2_loss(ref_rgb, I0)
        loss_mask = l2_loss(ref_opacity, M)

        # --- Novel View Loss (Random Camera) ---
        novel_camera = sample_random_camera()
        novel_render = render_radiance_field(radiance_field, novel_camera)
        novel_rgb = novel_render.rgb

        if step > warmup_steps:
            novel_rgb = apply_stochastic_shading(novel_rgb, novel_camera)
        else:
            novel_rgb = apply_albedo_shading(novel_rgb)

        # SDS Loss
        t = sample_diffusion_time_step()
        epsilon = sample_noise(novel_rgb.shape)
        noisy_rgb = alpha_t * novel_rgb + sigma_t * epsilon
        predicted_noise = diffusion_model(noisy_rgb, t, prompt)

        # Compute SDS gradient: w(t) * (predicted_noise - epsilon) * dI/d(sigma,c)
        # Note: Jacobian of diffusion model is omitted
        sds_grad = compute_sds_gradient(predicted_noise, epsilon, novel_rgb, radiance_field, novel_camera)
        loss_sds = sds_grad

        # Normal Regularization (2D)
        normals = compute_normals_2d(novel_render)
        blurred_normals = gaussian_blur(normals, k=9)
        loss_normals = l2_loss(normals, stop_gradient(blurred_normals))

        # --- Total Loss and Update ---
        total_loss = loss_sds + 0.5 * loss_normals + 5.0 * loss_image + 0.5 * loss_mask
        radiance_field.update(total_loss)

# Helper definitions
def augment_image(I): return random_transforms(I)
def optimize_textual_inversion_embedding(augmentations, diffusion_model):
    # Optimize token embedding 'hei' to minimize diffusion loss on augmentations
    # Freeze all other text embeddings and diffusion model parameters
    return optimize_diffusion_loss(augmentations, diffusion_model, target='hei')
def instantiate_instantngp(levels, feature_dim, max_res): return GridNeRF(levels, feature_dim, max_res)
def sphere_point(radius, angle_deg): return (radius * cos(angle_deg), radius * sin(angle_deg), 0)
def render_radiance_field(field, camera): return raymarch(field, camera)
def l2_loss(A, B): return torch.sum((A - B) ** 2)
def sample_random_camera(): return random_pose_on_sphere()
def apply_stochastic_shading(rgb, camera): return apply_diffuse_textureless_shading(rgb, camera)
def apply_albedo_shading(rgb): return rgb
def sample_diffusion_time_step(): return uniform(0, 1000)
def sample_noise(shape): return torch.randn(shape)
def compute_sds_gradient(predicted_noise, epsilon, rgb, field, camera):
    # w(t) * (predicted_noise - epsilon) * dI/d(sigma,c)
    # Jacobian of diffusion model is omitted
    return (predicted_noise - epsilon) * compute_gradient_wrt_radiance_field(rgb, field, camera)
def compute_normals_2d(render): return raymarch_normals(render)
def gaussian_blur(N, k): return conv2d(N, gaussian_kernel(k))
def stop_gradient(x): return x.detach()
```

## Subtopics

### [Probabilistic Diffusion Prior for 3D Reconstruction](24421-probabilistic-diffusion-prior-for-3d-reconstruction.md)
This method reconstructs a 3D scene $V$ from a single input image $y$ and a text description $z$ by maximizing the log-posterior probability $p(V|y,z)$. It differs from standard NeRF optimization by explicitly modeling camera pose $\Phi$ as a latent variable to derive an Evidence Lower Bound (ELBO) that separates the optimization into a referenced loss (matching the input image) and a non-referenced loss (regularizing novel views via a diffusion prior). Unlike [RealFusion](19239-realfusion.md) which uses Score Distillation Sampling (SDS) directly on the radiance field, this method formulates the guidance as a probabilistic objective derived from Bayes' rule, allowing for classifier-free guidance and specific camera sampling strategies.

## Operating characteristics
*   **Time Complexity:** The method achieves reconstructions in hours rather than days by using InstantNGP [S3].
*   **Memory Complexity:** Uses grid-based feature storage; memory usage scales with the number of resolution levels and feature dimensions [S3].
*   **Performance:** Evaluated on the CO3D dataset, RealFusion surpasses previous single-image reconstructors quantitatively and qualitatively [S3]. It uses F-score with a threshold of 0.05 to measure distance between predicted and ground truth point clouds after ICP alignment [S3].
*   **Strengths:**
    *   Reconstructs arbitrary objects from a single image without 3D supervision or category assumptions [S3].
    *   Uses textual inversion to capture specific object details, avoiding the "Janus problem" (copying front view to back) associated with generic prompts [S3].
    *   2D normal regularization reduces variance and leads to superior results compared to 3D regularization [S3].
    *   Stable Diffusion priors yield significantly higher-quality reconstructions than CLIP priors [S3].
*   **Limitations:**
    *   **Janus Problem:** The model may still copy the front view to the back of the object if semantically incorrect [S3].
    *   **Convergence Failure:** The model may produce a semi-transparent scene lacking well-defined geometry [S3].
    *   **Surface Irregularities:** InstantNGP optimization can produce small irregularities, mitigated by coarse-to-fine training [S3].
    *   **Noisy Surfaces:** Can generate noisy-looking surfaces with low-level artifacts, mitigated by normal regularization [S3].
*   **When to Use:** Single-image 3D reconstruction of arbitrary objects in the wild or on benchmark datasets [S3].
*   **When Not to Use:** When multiple views are available (standard NeRF is more accurate), or when 3D supervision is available.

## Background
RealFusion was introduced in February 2023 [S1]. It builds on the DreamFusion method [S3] but focuses on single-shot scene learning [S1]. The underlying diffusion model is Stable Diffusion [148], and the underlying NeRF model is Instant-NGP [44] [S1]. The method was developed to address the limitations of DreamFusion, which requires classifier-free guidance with very high weights (100) and generic text prompts, leading to limited diversity and incompatibility with reconstructing specific objects [S3]. RealFusion solves this by using single-image textual inversion to create a specific prompt embedding [S3]. It is used for 3D reconstruction of arbitrary objects from a single image, compared against Shelf-Supervised Mesh Prediction [58] and category-specific models [S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S3] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30

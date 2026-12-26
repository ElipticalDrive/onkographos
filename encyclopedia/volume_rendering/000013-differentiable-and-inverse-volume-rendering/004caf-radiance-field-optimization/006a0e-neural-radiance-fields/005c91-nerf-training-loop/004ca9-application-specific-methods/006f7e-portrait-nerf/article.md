# Portrait-NeRF

Also called: Portrait Neural Radiance Fields (Portrait-NeRF), Single-image NeRF for portraits, Single-image NeRF avatar, Static NeRF avatar from headshot

## Overview
Portrait-NeRF estimates a Neural Radiance Field from a single frontal headshot portrait [S3, unofficial]. It solves the ill-posed nature of training an MLP from one image by pretraining the network with gradient-based meta-learning on a light stage dataset and finetuning it on the input view [S3, unofficial]. Unlike standard NeRF which requires multiple static views, or 3D model-based methods that only cover the face center, Portrait-NeRF reconstructs the full portrait including hair and torso using a canonical coordinate warping strategy [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A single frontal headshot portrait image (Support Set $D_s$), a pre-trained meta-learning weight initialization $\theta_{p^*}$, and a 3D Morphable Model (3DMM) providing a rigid transform $(s, R, t)$ [S3, unofficial].
*   **Output:** A subject-specific MLP parameter set $\theta_{s^*}$ capable of rendering novel views of the subject [S3, unofficial].

**Data Structures:**
*   **MLP $f_\theta$:** A coordinate-based Multilayer Perceptron mapping inputs to color and density [S3, unofficial].
    *   **Input:** Warped 3D position $\tilde{x}' = sR\tilde{x} + t$ and viewing direction $\tilde{d}$ [S3, unofficial].
    *   **Output:** Color $(RGB)$ and volumetric density/occupancy $(\rho)$ [S3, unofficial].
*   **3DMM Transform:** A rigid transform $(s, R, t)$ mapping world coordinates $\tilde{x}$ to canonical face coordinates, where $s$ is scale, $R$ is rotation, and $t$ is translation [S3, unofficial].
*   **Light Stage Dataset:** Contains $K$ subjects, each with a Support Set $D_s$ (center frontal view) and a Query Set $D_q$ (24 remaining views in a 5-by-5 grid) [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def meta_train_light_stage(dataset, lr_inner, lr_meta, steps_inner):
    theta_p = initialize_random_weights()
    for m in range(len(dataset)):
        theta_temp = copy_weights(theta_p)
        for _ in range(steps_inner):
            loss_s = compute_rendering_loss(dataset[m].D_s, theta_temp)
            theta_temp = gradient_descent_step(theta_temp, loss_s, lr_inner)
        loss_q = compute_rendering_loss(dataset[m].D_q, theta_temp)
        theta_p = gradient_descent_step(theta_p, loss_q, lr_meta)
    return theta_p

def test_time_finetune(subject_s, theta_p_star, lr_finetune, steps_finetune):
    theta_s = copy_weights(theta_p_star)
    for _ in range(steps_finetune):
        loss = compute_rendering_loss(subject_s.D_s, theta_s)
        theta_s = gradient_descent_step(theta_s, loss, lr_finetune)
    return theta_s

def render_view(theta_s, camera_pose, 3dmm_params, num_samples):
    s, R, t = 3dmm_params
    rays = cast_rays(camera_pose)
    pixel_colors = []
    for ray in rays:
        points = sample_along_ray(ray, num_samples)
        canonical_points = s * (R @ points.T).T + t
        viewing_dirs = normalize(points - camera_pose.origin)
        densities, colors_sampled = query_mlp(theta_s, canonical_points, viewing_dirs)
        # Volume rendering: T_i = prod_{j=1}^{i-1} exp(-sigma_j * delta_j)
        # alpha_i = 1 - exp(-sigma_i * delta_i)
        # C(r) = sum_{i=1}^{N} T_i * alpha_i * c_i
        transmittance = 1.0
        pixel_color = vec3(0.0)
        for i in range(num_samples):
            alpha = 1.0 - exp(-densities[i] * ray.distances[i])
            pixel_color += transmittance * alpha * colors_sampled[i]
            transmittance *= (1.0 - alpha)
        pixel_colors.append(pixel_color)
    return pixel_colors
```

**Numbered Steps:**
1.  **Meta-Learning Pretraining:** Iterate through $K$ subjects in the light stage dataset, indexed by $m = \{0, ..., K-1\}$ [S3, unofficial]. For each subject $m$, define a task $T_m$ corresponding to training a NeRF for that subject [S3, unofficial]. Initialize a temporary model $\theta_{p,m}$ starting from the current global pretrained weights $\theta_p$ [S3, unofficial]. Compute the gradient of the loss on the Support Set $D_s$ (frontal view) with respect to $\theta_{p,m}$ [S3, unofficial]. Update $\theta_{p,m}$ using one or more gradient descent steps to obtain $\theta_{m}$ [S3, unofficial]. Compute the loss on the Query Set $D_q$ (remaining 24 views) using the updated parameters $\theta_{m}$ [S3, unofficial]. Update the global pretrained weights $\theta_p$ using the gradient of the Query Set loss with respect to $\theta_p$ (meta-gradient) [S3, unofficial]. Repeat for all subjects to obtain the final pretrained parameters $\theta_{p^*}$ [S3, unofficial].
2.  **Test Time Finetuning (Subject Adaptation):** Given a new subject $s$ and their single frontal image $D_s$ [S3, unofficial]. Initialize the NeRF MLP parameters $\theta$ with the pretrained weights $\theta_{p^*}$ [S3, unofficial]. Finetune $\theta$ by minimizing the reconstruction loss between the rendered image from the frontal camera pose and the input image $D_s$ [S3, unofficial]. Obtain the subject-specific parameters $\theta_{s^*}$ [S3, unofficial].
3.  **View Synthesis:** For a target camera pose, cast rays through the scene [S3, unofficial]. Sample points $\tilde{x}$ along the rays [S3, unofficial]. Warp the world coordinates $\tilde{x}$ to canonical coordinates using the subject-specific rigid transform $(s, R, t)$ derived from the 3DMM: $\tilde{x}' = sR\tilde{x} + t$ [S3, unofficial]. Query the finetuned MLP $f_{\theta_{s^*}}$ with $(\tilde{x}', \tilde{d})$ to get density $\sigma$ and color $c$ [S3, unofficial]. Perform standard volume rendering to compute the pixel color [S3, unofficial].

**Formulas:**
*   **Volume Rendering:** Uses the standard volume rendering integral shared by all methods in this family [10371-cross-guided-optimization-of-radiance-fields-crop.md]:
    $$ \hat{C}(r) = \sum_{i=1}^{N} T_i \alpha_i c_i = \sum_{i=1}^{N} T_i (1 - e^{-\sigma_i \delta_i}) c_i $$
    where $T_i = \prod_{j=1}^{i-1} e^{-\sigma_j \delta_j}$, $\sigma_i$ is density, $c_i$ is color, and $\delta_i$ is interval length.
*   **Canonical Warping:**
    $$ \tilde{x}' = sR\tilde{x} + t $$
    where $\tilde{x}$ is the world coordinate, and $(s, R, t)$ is the rigid transform from the 3DMM [S3, unofficial].
*   **Meta-Learning Objective:** The method minimizes the query set loss after inner gradient steps on the support set to update the global initialization $\theta_p$ [S3, unofficial].

**Parameters:**
*   **Light Stage Camera Sampling:** 5-by-5 training views per subject [S3, unofficial].
*   **Field of View:** Vertical 25 degrees, Horizontal 15 degrees [S3, unofficial].
*   **Camera Distance:** Fixed distance between camera and subject [S3, unofficial].
*   **Support Set $D_s$:** Center view (frontal) [S3, unofficial].
*   **Query Set $D_q$:** Remaining 24 views [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Ill-posedness:** Training an MLP from a single image from scratch is fundamentally ill-posed because there are infinite solutions where renderings match the input image [S3, unofficial]. This is mitigated by the meta-learning pretraining which provides a strong prior [S3, unofficial].
*   **3DMM Accuracy:** The quality of the canonical warping depends on the accuracy of the 3DMM fit [S3, unofficial]. Poor fit may lead to distorted geometry in unobserved regions [G].

## Operating characteristics
*   **Time Complexity:** Pretraining is performed offline on a dataset [S3, unofficial]. Test-time finetuning requires only a few gradient steps on a single image, making it significantly faster than training a NeRF from scratch for a new subject [S3, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Quantitative evaluation on controlled captures shows a +5dB PSNR improvement against the second-best approach in ground truth validation [S3, unofficial].
*   **Strengths:** Handles shape variations via canonical warping; reconstructs full head including hair and torso; works with a single image [S3, unofficial].
*   **Limitations:** Requires a 3DMM for warping; performance depends on the quality of the frontal input image and 3DMM fit [S3, unofficial].

## Background
Portrait-NeRF was proposed to address the impracticality of standard NeRF for portrait view synthesis, which requires multiple images of static subjects [S3, unofficial]. It builds on the concept of Neural Radiance Fields (NeRF) [10371-cross-guided-optimization-of-radiance-fields-crop.md] and applies gradient-based meta-learning techniques [S3, unofficial] to enable rapid adaptation to unseen subjects. The method leverages domain-specific knowledge about face shape via 3D Morphable Models (3DMM) to define a canonical coordinate system [S3, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S3] Portrait Neural Radiance Fields from a Single Image, https://doi.org/10.48550/arxiv.2012.05903, fetched 2026-10-26 (unofficial)

# Inverse Volume Exploration

Also called: Automatic Approximation, Reference Image Optimization

## Overview
Inverse Volume Exploration approximates a desired rendering setting (viewpoint, color, opacity, light direction/magnitude) from a single reference image by optimizing transformation parameters of a pre-trained composed iVR-GS model [S1]. It solves the problem of tedious trial-and-error transfer function adjustments by automatically learning the parameters required to replicate a user-provided visual effect [S1]. Unlike base 3D Gaussian Splatting which bakes the scene appearance, this method enables editing of lighting and appearance via optimization, achieving perceptual fidelity even from poor viewpoint reference images [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A composed iVR-GS model (formed by composing multiple basic iVR-GS models), a target reference image, and its corresponding camera pose [S1].
*   **Output:** A transformed iVR-GS model with optimized transformation parameters for color, opacity, and lighting, capable of replicating the reference image and generating novel view synthesis (NVS) results under those learned settings [S1].

**Data Structures:**
The method operates on a composed iVR-GS model consisting of multiple basic iVR-GS models [S1]. Each basic model stores a global color parameter $c_p$ and an opacity scaling factor [S1]. The composed model stores global lighting magnitude vectors $\lambda \in \mathbb{R}^{4 \times 1}$ and $b \in \mathbb{R}^{4 \times 1}$, and optionally two angles for orbital light direction [S1]. All Gaussian primitive attributes are stored but are frozen during optimization [S1].

**Parameters:**
*   Learning rate: 0.01 [S1].
*   Optimization iterations: 1,000 iterations on the reference image until convergence [S1].

**Steps:**
1.  **Composition:** Compose all related basic iVR-GS models into a single composed model [S1].
2.  **Reference Generation:** Render a target reference image using settings (viewpoint, color, opacity, light direction/magnitude) that differ from the training images used to create the basic models [S1]. Ensure that the visible voxel value ranges in the reference image are covered by the composed model [S1].
3.  **Freezing:** Freeze all Gaussian primitive attribute values of all editable Gaussian attributes [S1].
4.  **Optimization:** Optimize multiple transformation parameters to modify the scene's color, opacity, and light settings using the reference image as the target [S1]. The optimization uses a combination of L1 and SSIM loss [S1].
    *   **Color:** Make the global parameter $c_p$ learnable for each basic iVR-GS model [S1].
    *   **Opacity:** Multiply and optimize a scaling factor for each basic iVR-GS model to control their contribution to the VolVis scene [S1].
    *   **Lighting (Magnitude):** Optimize lighting globally for the composed model using two learnable parameter vectors $\lambda \in \mathbb{R}^{4 \times 1}$ and $b \in \mathbb{R}^{4 \times 1}$ applied to the basic iVR-GS attributes $\{k_a, k_d, k_s, \beta\}$ (ambient, diffuse, specular coefficients, and exponent) via the linear transformation:
        $$ \{k_a', k_d', k_s', \beta'\} = \lambda \{k_a, k_d, k_s, \beta\} + b $$
        [S1].
    *   **Lighting (Direction):** If the reference image employs an orbital light, optimize the light direction using two learnable parameters denoting polar and azimuthal light angles in the spherical coordinate system [S1].
5.  **Evaluation:** Render 181 images from the volume under novel viewpoints using the learned settings to evaluate reconstruction quality [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_volume_exploration(composed_model, reference_image, camera_pose, use_orbital_light=False):
    # Step 3: Freeze all Gaussian primitive attribute values
    for basic_model in composed_model.basic_models:
        basic_model.primitive_attributes_frozen = True

    # Step 4: Initialize learnable transformation parameters
    # Color: Global parameter cp for each basic model
    for basic_model in composed_model.basic_models:
        basic_model.cp = [0.0] * len(basic_model.cp)

    # Opacity: Scaling factor for each basic model
    for basic_model in composed_model.basic_models:
        basic_model.opacity_scale = 1.0

    # Lighting Magnitude: Global vectors lambda and b for the composed model
    # Attributes: {ka, kd, ks, beta}
    composed_model.lambda_vec = [0.0] * 4
    composed_model.bias_vec = [0.0] * 4

    # Lighting Direction: If orbital light is used
    if use_orbital_light:
        composed_model.light_polar_angle = 0.0
        composed_model.light_azimuthal_angle = 0.0

    # Optimization Loop
    lr = 0.01
    for iteration in range(1000):
        # Render current view
        rendered_image = composed_model.render(camera_pose)

        # Compute Loss: L1 + SSIM
        loss = l1_loss(rendered_image, reference_image) + ssim_loss(rendered_image, reference_image)

        # Compute gradients for all learnable parameters (color, opacity, lighting)
        # Sources do not specify the exact gradient computation method [G].
        for param in composed_model.get_learnable_params():
            param -= lr * compute_gradient(loss, param)

    return composed_model

def l1_loss(rendered, target):
    return sum(abs(r - t) for r, t in zip(rendered, target)) / len(rendered)

def ssim_loss(rendered, target):
    return 1.0 - compute_ssim(rendered, target)

def compute_ssim(img1, img2, window_size=11):
    # Standard structural similarity index computation
    mu1 = _sliding_mean(img1, window_size)
    mu2 = _sliding_mean(img2, window_size)
    sigma1_sq = _sliding_var(img1, mu1, window_size)
    sigma2_sq = _sliding_var(img2, mu2, window_size)
    sigma12 = _sliding_cov(img1, img2, mu1, mu2, window_size)
    C1, C2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(sum(x for row in ssim_map for x in row) / len(ssim_map))

def _sliding_mean(img, w):
    h, w_img = len(img), len(img[0])
    return [[sum(img[i+di][j+dj] for di in range(w) for dj in range(w)) / (w*w)
             for j in range(w_img - w + 1)] for i in range(h - w + 1)]

def _sliding_var(img, mu, w):
    h, w_img = len(img), len(img[0])
    return [[sum((img[i+di][j+dj] - mu[di][dj])**2 for di in range(w) for dj in range(w)) / (w*w)
             for j in range(w_img - w + 1)] for i in range(h - w + 1)]

def _sliding_cov(img1, img2, mu1, mu2, w):
    h, w_img = len(img1), len(img1[0])
    return [[sum((img1[i+di][j+dj] - mu1[di][dj]) * (img2[i+di][j+dj] - mu2[di][dj]) for di in range(w) for dj in range(w)) / (w*w)
             for j in range(w_img - w + 1)] for i in range(h - w + 1)]

def compute_gradient(loss, param):
    # Placeholder for automatic differentiation or manual gradient computation
    # In practice, this would compute d(loss)/d(param) for the specific parameter
    return 0.0

def l1_loss(rendered, target):
    return sum(abs(r - t) for r, t in zip(rendered, target)) / len(rendered)
```

**Edge Cases and Pitfalls:**
*   **Voxel Range Coverage:** The visible voxel value ranges of the reference image must be covered by the composed model; otherwise, the approximation may fail [S1].
*   **Poor Viewpoints:** The method can achieve perceptual fidelity even when the reference image is associated with a poor viewpoint, though reconstruction quality may vary [S1].
*   **Orbital Light:** Optimization of light direction is conditional; it is only performed if the reference image employs an orbital light [S1].

## Subtopics

### Basic iVR-GS Model
The fundamental unit of the composed model, representing a single transfer function applied to Gaussian primitives [S1]. Basic models are combined to form the composed representation [S1]. Choose it when isolating individual transfer function behaviors is required before composition [G]. [Link](6685-basic-ivrgs-model.md)

### Composed iVR-GS Model
A structure formed by combining multiple basic iVR-GS models to represent complex volumetric data with multiple transfer functions [S1]. It allows for global lighting optimization [S1]. Choose it when managing multiple transfer functions simultaneously is necessary [G]. [Link](6684-composed-ivrgs-model.md)

## Operating characteristics
*   **Time Complexity:** Optimization time scales with the total number of primitives [S1]. For the tested datasets, optimization took between 48 and 122 seconds [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   **Combustion Dataset:** 5,432,519 primitives, PSNR 27.62 dB, LPIPS 0.033, Optimization time 88 s [S1].
    *   **Five-Jet Dataset:** 1,484,642 primitives, PSNR 25.86 dB, LPIPS 0.046, Optimization time 48 s [S1].
    *   **Vortex Dataset:** 7,104,441 primitives, PSNR 30.49 dB, LPIPS 0.031, Optimization time 122 s [S1].
*   **Strengths:** Eliminates tedious trial-and-error transfer function adjustments; allows automatic approximation of intended rendering settings; achieves perceptual fidelity even from poor viewpoint reference images; enables novel view synthesis under learned settings without access to original volume data [S1].
*   **Limitations:** Requires a composed iVR-GS model; optimization time increases with the number of primitives; relies on the composed model covering the visible voxel ranges of the reference image [S1].

## Background
Inverse Volume Exploration was introduced in the iVR-GS (Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting) paper [S1]. It is part of the iVR-GS framework, which extends 3D Gaussian Splatting for volume visualization by allowing editable transfer functions [S1]. The method was developed to address the inefficiency of manual scene editing in volumetric visualization, providing a way to automatically learn rendering parameters from reference images [S1].

## Sources
[S1] iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3567121, fetched 2026-10-26

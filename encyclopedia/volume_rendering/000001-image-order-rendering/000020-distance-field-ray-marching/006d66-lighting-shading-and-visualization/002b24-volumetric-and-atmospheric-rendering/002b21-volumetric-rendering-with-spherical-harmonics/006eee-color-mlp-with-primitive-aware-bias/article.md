# Color MLP with Primitive-Aware Bias

Also called: Color MLP, MLP Color Representation, Primitive-Aware Color MLP, tiny MLP for representing color

## Overview
A small Multi-Layer Perceptron (MLP) is used to represent view-dependent color in the linear RAW color space, replacing Spherical Harmonics (SH) to enhance expressiveness and optimization stability [S1]. It addresses the inability of SH to adequately represent RAW linear color data, which causes strange color representations early in training and negatively affects final structural reconstruction [S1].

## How it works
**Inputs and Outputs**
The method takes a camera pose $v$ and a Gaussian index $i$ as input, and outputs the view-dependent color $c_i$ in linear RAW space [S1].

**Data Structures**
Each Gaussian $i$ maintains two learnable parameters: a color feature vector $f_i$ sampled from a normal distribution [S1], and a color bias vector $b_i$ initialized from projected pixel colors [S1].

**Numbered Steps**
1. Initialization: For each Gaussian $i$ derived from the scattered point set $S'$, project the point $s'_i$ onto all training images to obtain the set of pixel colors $\{c^p_{pix}\}_i$ [S1]. Initialize the bias $b_i^{(0)} = \log(\text{avg}(\{c^p_{pix}\}_i))$ [S1]. Initialize the feature $f_i^{(0)} \sim \mathcal{N}(0, \sigma_f)$ [S1].
2. Cloning and Splitting: During Gaussian cloning or splitting operations, copy and assign the current $f_i$ and $b_i$ values to the new Gaussians [S1].
3. Color Computation: Concatenate the camera pose $v$ with the feature vector $f_i$ [S1]. Feed the concatenated vector into the tiny MLP $F_\theta$ [S1]. Add the bias $b_i$ to the MLP output [S1]. Apply the exponential activation function to simulate the unbounded HDR color space [S1].

**Formulas**
The final color $c_i$ is computed as:
$$
c_i = \exp(F_\theta(f_i, v) + b_i)
$$
where:
* $F_\theta$ is the tiny MLP with parameters $\theta$ [S1].
* $f_i$ is the color feature vector [S1].
* $v$ is the camera pose [S1].
* $b_i$ is the color bias vector [S1].
* $\exp$ is the element-wise exponent activation function [S1].

**Parameters**
* $\sigma_f$: Standard deviation for sampling $f_i^{(0)}$. Value not given in the sources [S1].

**Edge Cases and Pitfalls**
* SH Inadequacy: Using Spherical Harmonics instead of the Color MLP results in strange color representations early in training because SH cannot adequately represent the RAW linear color space [S1]. This negatively impacts the final structural reconstruction, even if the rendered image appears similar initially [S1].
* HDR Range: The exponential activation is necessary because the HDR color space theoretically has no upper bound on color values [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def project_point_to_image(point_3d, intrinsics):
    """Returns normalized UV coordinates via standard perspective projection."""
    x, y, z = point_3d
    u = (x * intrinsics[0, 0] / z) + intrinsics[0, 2]
    v = (y * intrinsics[1, 1] / z) + intrinsics[1, 2]
    return np.array([u, v])

def sample_color_at_uv(uv, image):
    """Bilinearly samples the RGB color at normalized UV coordinates."""
    h, w, _ = image.shape
    u_px = (uv[0] + 1) * w / 2
    v_px = (uv[1] + 1) * h / 2
    u_px = int(np.clip(u_px, 0, w - 1))
    v_px = int(np.clip(v_px, 0, h - 1))
    return image[v_px, u_px]

def initialize_color_mlp_gaussian(point_s_prime, training_views):
    """Initialize color feature and bias for a single Gaussian."""
    projected_colors = []
    for view in training_views:
        uv = project_point_to_image(point_s_prime, view.camera_intrinsics)
        color = sample_color_at_uv(uv, view.image)
        projected_colors.append(color)
    
    # b_i^(0) = log(avg({c^p_pix}_i))
    if len(projected_colors) > 0:
        avg_color = np.mean(projected_colors, axis=0)
        b_i = np.log(avg_color + 1e-8) # Guard against log(0) [G]
    else:
        b_i = np.zeros(3) # [G]
        
    # f_i^(0) ~ N(0, sigma_f)
    sigma_f = 0.1 # Not given in sources [G]
    f_i = np.random.normal(0, sigma_f, size=3) # [G]
    
    return f_i, b_i

def render_color_mlp(f_i, b_i, v, mlp_model):
    """Compute view-dependent color using the Color MLP."""
    input_vector = np.concatenate([f_i, v])
    mlp_output = mlp_model(input_vector)
    # c_i = exp(F_theta(f_i, v) + b_i)
    c_i = np.exp(mlp_output + b_i)
    return c_i
```

## Operating characteristics
* Expressiveness: Provides better stability and linear color space representation compared to Spherical Harmonics [S1].
* Optimization: Introduces greater stability during the optimization process [S1].
* HDR Support: Enables realistic exposure variation and HDR tone-mapping in real-time by rendering in the linear color space [S1].
* Structural Impact: Avoids the negative impact on final structural reconstruction caused by SH's inability to handle RAW data [S1].

## Background
This method is part of the LE3D framework, which is based on 3D Gaussian Splatting (3DGS) [S1]. The framework's initialization technique addresses missing distant points in nighttime scenes [S1]. The Color MLP specifically replaces SH to accurately represent the linear color space, enabling realistic exposure variation and HDR tone-mapping in real-time [S1].

## Sources
[S1] Lighting Every Darkness with 3DGS: Fast Training and Real-Time Rendering for HDR View Synthesis, https://doi.org/10.52202/079017-2549, fetched 2026-10-26

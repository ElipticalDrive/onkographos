# Canvas Expansion and Padding for Gaussian Projection

Also called: Attribute Composition with Padding, StereoGaussians Canvas Extension, StereoGaussians Canvas Extension and Attribute Composition

## Overview
This method extends input feature maps (RGB, depth, descriptors) with edge-replicated padding to handle boundary artifacts during the projection of 3D Gaussians onto a 2D canvas, while simultaneously defining a residual-based composition scheme for Gaussian attributes derived from a neural network predictor [S1, unofficial]. It sets itself apart from standard splatting by decoupling geometric projection (handled by the parent [2D Gaussian Projection with Covariance Stabilization](1198-2d-gaussian-projection-with-covariance-stabilization.md)) from attribute generation, using a bounded sigmoid multiplier for scales and linear residuals for rotation to ensure numerical stability and smooth gradients [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Reference RGB image $I$ [S1, unofficial].
*   Processed depth map $Z$ (stereo z-depth) [S1, unofficial].
*   Descriptor map $D$ (e.g., normal, texture features) [S1, unofficial].
*   Camera intrinsics: focal lengths $f_x, f_y$, principal point $(c_x, c_y)$, image width $W$, height $H$ [S1, unofficial].
*   Padding size $P$ (in pixels) [S1, unofficial].

**Outputs:**
*   For each Gaussian layer $\ell \in \{\text{front, back}\}$:
    *   Image-plane center offset $o_\ell$ [S1, unofficial].
    *   Scale $s_\ell$ [S1, unofficial].
    *   Rotation quaternion $q_\ell$ [S1, unofficial].
    *   Opacity $\alpha_\ell$ [S1, unofficial].
    *   Color coefficients $c_{0,\ell}$ (DC term of SH) [S1, unofficial].

### Data Structures
*   **Padded Inputs:** The input tensors $I, Z, D$ are extended by $P$ pixels on all sides using edge replication (nearest border pixel values) [S1, unofficial]. Let the padded tensors be $\tilde{I}, \tilde{Z}, \tilde{D}$ [S1, unofficial].
*   **Layer Indices:** $\ell \in \{\text{front, back}\}$ [S1, unofficial].
*   **Depth Clipping:** Input depth $Z$ is clipped to $[0.1, 10]$ meters before canvas extension [S1, unofficial].

### Numbered Steps
1. Clip stereo z-depth to $[0.1, 10]$ meters [S1, unofficial].
2. Extend RGB, depth, and descriptor inputs using edge replication by padding size $P$ [S1, unofficial].
3. Adjust camera intrinsics for the expanded canvas width $W + 2P$ [S1, unofficial].
4. Compute isotropic base scale $s_{0,\ell}$ from layer depth $z_\ell$ [S1, unofficial].
5. Clamp raw scale residuals $\delta_{s,\ell}$ using layer-specific $s_{cap}$ [S1, unofficial].
6. Compute scale multiplier $\phi(\delta_{s,\ell})$ and final scale $s_\ell$ [S1, unofficial].
7. Compose rotation $q_\ell$, opacity $\alpha_\ell$, and color $c_{0,\ell}$ using predicted residuals [S1, unofficial].
8. Compute image-plane displacement $\sigma(o_\ell) - 0.5$ [S1, unofficial].
9. Assign depth: front layer uses extended depth directly; back layer applies offset to extended depth [S1, unofficial].

### Formulas
**1. Canvas Geometry and Intrinsics:**
The padding shifts the principal point in pixel coordinates:
$$ \tilde{c}_x = c_x + P $$
$$ \tilde{c}_y = c_y + P $$
In normalized intrinsics, the focal length and principal point are adjusted for the expanded canvas width $W + 2P$:
$$ \tilde{f}_{xn} = \frac{f_{xn} W}{W + 2P} $$
$$ \tilde{c}_{nx} = \frac{c_{nx} W + P}{W + 2P} $$
Analogous expressions apply for the vertical axis ($y$) [S1, unofficial].

**2. Base Scale:**
An isotropic base scale is computed from the layer's depth $z_\ell$:
$$ s_{0,\ell} = 0.5 \frac{z_\ell}{f_x f_y} $$
where $f_x, f_y$ are focal lengths in pixels [S1, unofficial].

**3. Scale Multiplier:**
A bounded sigmoid function $\phi(t)$ maps the scale residual $\delta_{s,\ell}$ to a multiplier:
$$ \phi(t) = 4.8 \sigma(1.5t + \ln 0.2) + 0.2 $$
where $\sigma$ is the sigmoid function. Properties: $\phi(0)=1$ and $\phi'(0)=1$ [S1, unofficial].

**4. Scale Composition:**
Raw scale residuals $\delta_{s,\ell}$ are upper-bounded before composition:
$$ \delta_{s,\ell} \leftarrow \min(\delta_{s,\ell}, c) $$
where the clamp value $c$ depends on the layer:
$$ c = 4 + \ln(\exp(s_{cap}) - 1) $$
For front-layer Gaussians, $s_{cap} = 0.3$ within a dilated disparity-edge band; for all back-layer Gaussians, $s_{cap} = 0.5$ [S1, unofficial]. These thresholds bound the scale multipliers to approximately $4.73$ (front) and $4.89$ (back) [S1, unofficial].
Final scale:
$$ s_\ell(p) = \text{clip}(s_{0,\ell}(p) \phi(\delta_{s,\ell}), s_{\min}, s_{\max}) $$ [S1, unofficial].

**5. Rotation Composition:**
$$ q_\ell(p) = \text{normalise}(q_{id} + r \delta_{q,\ell}) $$
where $\delta_{q,\ell}$ is the predicted 4D residual vector [S1, unofficial].

**6. Opacity Composition:**
$$ \alpha_\ell(p) = \sigma(\text{logit}(\alpha_0) + \delta_{\alpha,\ell}) $$
where $\text{logit}(x) = \ln(x / (1-x))$ [S1, unofficial].

**7. Color Composition:**
The DC term of the spherical harmonics (SH) is computed from the reference image color $\tilde{I}_L(p)$:
$$ c_{0,\ell}(p) = \text{RGB2SH}(\tilde{I}_L(p)) + \delta_{c,0,\ell} $$
where $\text{RGB2SH}(c) = (c - 0.5) / C_0$ [S1, unofficial].
Higher-order SH residuals at degree $j$ are scaled by $0.1 \cdot 0.25^j$ [S1, unofficial].

**8. Image-Plane Displacement:**
The predicted offset $o_\ell$ is transformed to pixel coordinates:
$$ \text{offset}_\ell = \sigma(o_\ell) - 0.5 $$
This is bounded to half a canvas pixel on each axis [S1, unofficial].

**9. Depth Handling:**
Front layer uses the extended depth map $\tilde{Z}$ directly [S1, unofficial].
Back layer applies a depth offset to the same extended depth map $\tilde{Z}$ [S1, unofficial]. The back-layer depth branch is zero-initialized, so the initial increment above the pooled depth is $\ln 2 \approx 0.69$ m [S1, unofficial].

### Parameters
*   Padding size $P$: Not given in the sources [S1, unofficial].
*   Base opacity $\alpha_0 = 0.99$ [S1, unofficial].
*   Rotation residual scale $r = 0.1$ [S1, unofficial].
*   Identity quaternion $q_{id} = (0, 0, 0, 1)$ [S1, unofficial].
*   Scale bounds: $s_{\min} = 10^{-10}$ m, $s_{\max} = 3$ m [S1, unofficial].
*   Scale cap for front layer: $s_{cap} = 0.3$ within a dilated disparity-edge band (relative-gradient threshold 0.05, dilation 8 pixels) [S1, unofficial].
*   Scale cap for back layer: $s_{cap} = 0.5$ [S1, unofficial].
*   Soft masking coefficient $\beta = 0.3$ (for edge-mask variants, not default) [S1, unofficial].
*   SH DC constant $C_0 \approx 0.2821$ [S1, unofficial].
*   Higher-order SH scaling factor: $0.1 \cdot 0.25^j$ for degree $j$ [S1, unofficial].
*   Initialization: Only scale and SH output channels are zero-initialised; opacity, image-plane offset, and quaternion outputs start small but nonzero [S1, unofficial].

### Edge Cases and Pitfalls
*   **Depth Clipping:** Depth values outside $[0.1, 10]$ meters must be clipped before computing base scales to prevent extreme scale values [S1, unofficial].
*   **Scale Residual Clamping:** The upper bound $c$ for scale residuals depends on $s_{cap}$ [S1, unofficial]. The front-layer cap applies specifically within a dilated disparity-edge band (relative-gradient threshold 0.05, dilation 8 pixels) [S1, unofficial].
*   **Rotation Normalization:** The rotation residual is added to the identity quaternion and must be normalized to ensure a valid unit quaternion [S1, unofficial].
*   **Padding Artifacts:** Edge replication is used for padding [S1, unofficial].
*   **Back-Layer Depth:** The back-layer depth branch is zero-initialized, leading to an initial depth increment of $\ln 2 \approx 0.69$ m [S1, unofficial].
*   **SH Residual Scaling:** Higher-order SH residuals are scaled by $0.1 \cdot 0.25^j$ [S1, unofficial].
*   **Initialization:** Only scale and SH output channels are zero-initialised; opacity, image-plane offset, and quaternion outputs start small but nonzero [S1, unofficial].
*   **Opacity Masking:** The default model uses unmasked back-layer opacity [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def logit(x):
    x = np.clip(x, 1e-7, 1 - 1e-7)
    return np.log(x / (1 - x))

def rgb_to_sh_dc(rgb):
    C0 = 0.2821
    return (rgb - 0.5) / C0

def compose_gaussian_attributes(
    padded_rgb, 
    padded_depth, 
    padded_desc, 
    intrinsics, 
    padding_size, 
    layer_type, 
    network_outputs
):
    fx = intrinsics['fx']
    fy = intrinsics['fy']
    W = intrinsics['W']
    H = intrinsics['H']
    P = padding_size
    
    # Depth handling
    if layer_type == 'front':
        z = padded_depth
    else:
        # [G] Eq. 5 for back-layer depth offset is not provided in the sources.
        depth_offset = network_outputs.get('depth_offset', 0.0)
        z = padded_depth + depth_offset
        
    # Clip depth to [0.1, 10] meters
    z = np.clip(z, 0.1, 10.0)
    
    # Base scale: s0 = 0.5 * z / (fx * fy)
    s0 = 0.5 * z / (fx * fy)
    
    # Scale composition
    delta_s = network_outputs['delta_s']
    
    # Determine scale cap
    if layer_type == 'front':
        # s_cap = 0.3 within dilated disparity-edge band
        # [G] Disparity-edge band detection requires external mask computation.
        # Defaulting to band cap for implementation completeness.
        s_cap = 0.3 
    else:
        s_cap = 0.5
        
    # Clamp scale residual
    c = 4 + np.log(np.exp(s_cap) - 1)
    delta_s = np.minimum(delta_s, c)
    
    # Scale multiplier phi
    phi = 4.8 * sigmoid(1.5 * delta_s + np.log(0.2)) + 0.2
    
    # Final scale
    s_min = 1e-10
    s_max = 3.0
    s = np.clip(s0 * phi, s_min, s_max)
    
    # Rotation composition
    delta_q = network_outputs['delta_q']
    r = 0.1
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    q_raw = q_id + r * delta_q
    q_norm = np.linalg.norm(q_raw, axis=-1, keepdims=True)
    q = q_raw / (q_norm + 1e-8)
    
    # Opacity composition
    delta_alpha = network_outputs['delta_alpha']
    alpha_0 = 0.99
    logit_alpha_0 = logit(alpha_0)
    alpha = sigmoid(logit_alpha_0 + delta_alpha)
    
    # Color composition
    delta_c = network_outputs['delta_c']
    ref_rgb = padded_rgb
    c0 = rgb_to_sh_dc(ref_rgb) + delta_c
    
    # Image-plane displacement
    o = network_outputs['o']
    offset = sigmoid(o) - 0.5
    
    return {
        's': s,
        'q': q,
        'alpha': alpha,
        'c0': c0,
        'offset': offset
    }
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The method originates from the StereoGaussians paper, which introduces a feed-forward 3D Gaussian Splatting approach from stereo images [S1, unofficial]. It adapts the SHARP residual attribute composition scheme to handle stereo depth and canvas expansion [S1, unofficial]. The technique is designed to improve the quality of Gaussian splatting in stereo settings by addressing boundary issues and providing stable attribute initialization [S1, unofficial].

## Sources

[S1] StereoGaussians: Feed-Forward 3D Gaussian Splatting from Stereo Images, https://arxiv.org/abs/2609.38592, fetched 2026-10-29 (unofficial)

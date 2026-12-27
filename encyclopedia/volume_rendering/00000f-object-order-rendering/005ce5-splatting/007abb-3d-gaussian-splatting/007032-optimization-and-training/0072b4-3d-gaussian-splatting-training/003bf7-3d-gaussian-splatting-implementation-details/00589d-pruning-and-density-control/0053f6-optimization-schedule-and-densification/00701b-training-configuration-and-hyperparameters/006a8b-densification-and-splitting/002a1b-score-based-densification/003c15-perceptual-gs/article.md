# Perceptual-GS


## Overview
Perceptual-GS replaces the standard gradient-threshold densification heuristic with a scene-adaptive perceptual signal to improve detail in visually salient areas [S1, unofficial]. It computes a local perceptual error map using a lightweight vision-transformer head and densifies Gaussians only where the Structural Similarity Index Measure (SSIM) falls below a dynamic threshold [S1, unofficial].

## How it works
**Inputs and Outputs:**
Standard 3D Gaussian primitives (position, covariance, opacity, spherical harmonic coefficients), camera parameters, and reference images from the training set are used to produce an updated Gaussian set with densification applied in high-error regions [G].

**Data Structures:**
Gaussian primitives follow the standard 3DGS layout: position $\mathbf{p} \in \mathbb{R}^3$, scaling $\mathbf{s} \in \mathbb{R}^3$, rotation quaternion $\mathbf{q} \in \mathbb{R}^4$, opacity $\alpha \in \mathbb{R}$, and spherical harmonic coefficients $\mathbf{c} \in \mathbb{R}^{(k+1)^2 \times 3}$ [G]. A 2D perceptual error map of the same resolution as the rendered output stores the error value per pixel [S1, unofficial].

**Steps:**
1. Render the current Gaussian cloud to obtain a predicted image $\hat{I}$ [G].
2. Pass $\hat{I}$ and the reference image $I_{\text{ref}}$ through a lightweight vision-transformer head to compute a local perceptual error map $E_{\text{perceptual}}$ [S1, unofficial].
3. Calculate the SSIM between $\hat{I}$ and $I_{\text{ref}}$ to produce an SSIM map $M_{\text{SSIM}}$ [S1, unofficial].
4. Identify regions where $M_{\text{SSIM}}$ falls below a dynamic threshold $\tau_{\text{SSIM}}$ [S1, unofficial].
5. Densify Gaussians located in those regions [S1, unofficial].

**Formulas:**
$$ \text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)} $$
where $x$ and $y$ are local pixel populations, $\mu_x, \mu_y$ are local means, $\sigma_x^2, \sigma_y^2$ are local variances, $\sigma_{xy}$ is the covariance, and $C_1, C_2$ are stabilization constants [G]. The exact formula for $\tau_{\text{SSIM}}$ is not given in the sources [G].

**Parameters:**
The vision-transformer head architecture is lightweight but not specified [S1, unofficial]. The dynamic threshold $\tau_{\text{SSIM}}$ adapts to scene complexity or training stage, but its exact value or schedule is not given in the sources [G].

**Edge Cases and Pitfalls:**
Numerical stability in the vision transformer requires careful handling [G]. Regions outside the camera frustum or lacking reference data should be excluded from densification decisions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_to_screen(position, camera):
    """Perspective projection to pixel coordinates. Assumes camera-space input [G]."""
    x, y, z = position
    fx, fy = camera['fx'], camera['fy']
    cx, cy = camera['cx'], camera['cy']
    ndc_x = (fx * x / z) + cx
    ndc_y = (fy * y / z) + cy
    return ndc_x, ndc_y

def split_gaussian(gaussian):
    """Clone and perturb a Gaussian for densification [G]."""
    new1 = {**gaussian, 'scale': [s * 0.5 for s in gaussian['scale']]}
    new2 = {**gaussian, 'scale': [s * 0.5 for s in gaussian['scale']]}
    new1['position'] = [p + 0.01 for p in gaussian['position']]
    new2['position'] = [p - 0.01 for p in gaussian['position']]
    return [new1, new2]

def compute_ssim_map(img1, img2, window_size=11):
    """Compute SSIM map using pure Python."""
    h, w = len(img1), len(img1[0])
    ssim_map = [[0.0] * w for _ in range(h)]
    C1, C2 = 0.01**2, 0.03**2
    half = window_size // 2
    for y in range(half, h - half):
        for x in range(half, w - half):
            w1 = [row[x-half:x+half+1] for row in img1[y-half:y+half+1]]
            w2 = [row[x-half:x+half+1] for row in img2[y-half:y+half+1]]
            mu1 = sum(sum(row) for row in w1) / window_size**2
            mu2 = sum(sum(row) for row in w2) / window_size**2
            var1 = sum((v - mu1)**2 for row in w1 for v in row) / window_size**2
            var2 = sum((v - mu2)**2 for row in w2 for v in row) / window_size**2
            cov = sum((v1 - mu1)*(v2 - mu2) for r1, r2 in zip(w1, w2) for v1, v2 in zip(r1, r2)) / window_size**2
            num = (2*mu1*mu2 + C1) * (2*cov + C2)
            den = (mu1**2 + mu2**2 + C1) * (var1 + var2 + C2)
            ssim_map[y][x] = num / den
    return ssim_map

def perceptual_gs_densification(gaussians, camera, reference_image, rendered_image):
    """Performs densification based on perceptual error and SSIM."""
    # Step 1: Compute Perceptual Error Map
    perceptual_error_map = vision_transformer(rendered_image, reference_image)
    
    # Step 2: Compute SSIM Map
    ssim_map = compute_ssim_map(rendered_image, reference_image)
    
    # Step 3: Determine Dynamic Threshold
    # Dynamic threshold schedule not specified in sources [G]
    ssim_threshold = 0.85
    
    # Step 4: Identify Regions for Densification
    h, w = len(ssim_map), len(ssim_map[0])
    densify_mask = [[ssim_map[y][x] < ssim_threshold for x in range(w)] for y in range(h)]
    
    # Step 5: Apply Densification
    new_gaussians = []
    for gaussian in gaussians:
        px, py = project_to_screen(gaussian['position'], camera)
        # Check bounds and mask
        if 0 <= int(py) < h and 0 <= int(px) < w and densify_mask[int(py)][int(px)]:
            new_gaussians.extend(split_gaussian(gaussian))
        else:
            new_gaussians.append(gaussian)
    return new_gaussians
```

## Subtopics

### Color-cued GS
A variant that leverages the view-independent (0th) spherical harmonics coefficient gradient to better assess color cues for densification, while using the 2D position gradient more coarsely to refine areas where structure-from-motion struggles to capture fine structures [S2]. It sets itself apart by targeting color fidelity and SfM reconstruction weaknesses rather than perceptual error [S2]. Choose it when color accuracy and SfM quality are the primary bottlenecks [G].

### Curvature-Aware Densification
A densification module that increases point density in under-represented, low-curvature regions to mitigate artifacts like blurred rendering, leveraging the covariance matrix of local neighborhoods to estimate surface curvature [S3, unofficial]. It sets itself apart by targeting geometric flatness rather than perceptual or color error [S3, unofficial]. Choose it for outdoor scenes or unbounded environments where low-curvature regions are prone to under-representation [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Improves detail in visually salient areas; scene-adaptive [S1, unofficial].
*   **Limitations:** Requires a trained vision-transformer head; computationally more expensive than gradient-based methods [G].
*   **When to use:** Not given in the sources [G].
*   **When not to use:** Not given in the sources [G].

## Background
Perceptual-GS was introduced as an improvement over simple gradient threshold densification in 3D Gaussian Splatting [S1, unofficial]. It is discussed alongside methods like FreGS and Faster-GS in the context of regularization and artifact reduction [S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S3] EA-3DGS: Efficient and Adaptive 3D Gaussians with Highly Enhanced Quality for outdoor scenes, https://doi.org/10.48550/arXiv.2505.10787, fetched 2026-10-30 (unofficial)

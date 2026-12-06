# Scale-Adaptive Gaussian Splatting

Also called: SA-GS

## Overview
Scale-Adaptive Gaussian Splatting (SA-GS) is a training-free, test-time plugin for 3D Gaussian Splatting that improves anti-aliasing by applying 2D scale-adaptive filters to each Gaussian primitive [S2, unofficial]. It solves the problem of scale mismatch between training and testing frequencies, where Gaussians optimized for a specific resolution appear aliased or overly blurred when rendered at different camera distances or resolutions [S2, unofficial]. Unlike [MIP-Splatting](6063-mip-splatting.md), which modifies the training procedure and uses filters unaware of the testing frequency, SA-GS operates as a post-processing step that adapts the Gaussian scale to the specific testing frequency, ensuring consistent primitive distribution [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pretrained 3D Gaussian Splatting field (set of 3D Gaussians with position, covariance, opacity, color, and SH coefficients) and rendering parameters (camera extrinsics, intrinsics, and target resolution).
*   **Output:** Anti-aliased rendered image.

**Data Structures:**
The method operates on the standard 3D Gaussian representation. For each Gaussian $i$, the relevant attributes are:
*   $\mathbf{p}_i \in \mathbb{R}^3$: Center position.
*   $\mathbf{R}_i \in \mathbb{R}^{3 \times 3}$: Rotation matrix.
*   $\mathbf{s}_i \in \mathbb{R}^3$: Scaling vector.
*   $\alpha_i \in [0, 1]$: Opacity.
*   $\mathbf{c}_i$: Color/SH coefficients.

The core modification occurs in the projected 2D covariance matrix $\Sigma_{2D}$.

**Steps:**
1.  **Project Gaussians:** For each Gaussian, compute the 3D-to-2D projection Jacobian $J$ based on the camera pose and intrinsics. Compute the unregularized projected 2D covariance:
    $$ \Sigma_{2D} = J W J^T $$
    where $W = \mathbf{R} \text{diag}(\mathbf{s}^2) \mathbf{R}^T$ is the 3D covariance matrix [G].

2.  **Compute Testing Frequency:** Determine the testing frequency based on the rendering resolution and camera distance. Let $d$ be the distance from the camera center to the Gaussian center, and $f_x, f_y$ be the focal lengths in pixels. The pixel size in world units at distance $d$ is approximately:
    $$ \Delta x = \frac{d}{f_x}, \quad \Delta y = \frac{d}{f_y} $$
    The testing frequency is inversely related to these pixel sizes [S2, unofficial].

3.  **Apply Scale-Adaptive Filter:** Calculate the regularization term $\sigma^2_{test}$ based on the testing frequency. The sources indicate that the filter is "informed of testing frequency" to match the Gaussian scale [S2, unofficial]. The regularized covariance is:
    $$ \Sigma_{reg} = \Sigma_{2D} + \sigma^2_{test} I $$
    where $I$ is the $2 \times 2$ identity matrix [G]. The value of $\sigma^2_{test}$ is derived from the pixel size or testing frequency to ensure the Gaussian's effective support matches the sampling rate [G].

4.  **Adjust Opacity:** To preserve the integral (mass) of the Gaussian after blurring, scale the opacity $\alpha$ by the normalization factor $C$:
    $$ C = \frac{\sqrt{|\Sigma_{2D}|}}{\sqrt{|\Sigma_{reg}|}} $$
    $$ \alpha_{new} = \alpha_{old} \cdot C $$
    This ensures the total contribution remains constant despite the added variance [G].

5.  **Integrate within Pixel:** During rendering, integrate the projected 2D Gaussian within each pixel. This acts as a limiting case of super-sampling, handling sampling rates smaller than the scene frequency [S2, unofficial]. The pixel color $C_p$ is computed by summing the contributions of all overlapping Gaussians, where each Gaussian's contribution is integrated over the pixel area using the regularized covariance $\Sigma_{reg}$ and adjusted opacity $\alpha_{new}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def scale_adaptive_splatting(gaussians, camera, resolution):
    """
    Render a frame using SA-GS anti-aliasing.
    
    Args:
        gaussians: List of dicts with keys 'pos', 'rot', 'scale', 'opacity', 'sh'.
        camera: Dict with 'extrinsics', 'intrinsics' (focal_length_x, focal_length_y).
        resolution: Tuple (width, height).
        
    Returns:
        Rendered image array.
    """
    # 1. Project Gaussians and compute initial 2D covariance
    projected_gaussians = []
    for g in gaussians:
        # Compute 3D covariance W from rotation and scale
        R = rotation_matrix_from_quat(g['rot']) # Helper: standard quaternion to matrix
        S = np.diag(g['scale']**2)
        W = R @ S @ R.T
        
        # Compute projection Jacobian J
        # J depends on camera extrinsics/intrinsics and Gaussian position
        J = compute_projection_jacobian(g['pos'], camera)
        
        # Compute 2D covariance Sigma_2D
        Sigma_2D = J @ W @ J.T
        
        # Compute distance to camera for frequency estimation
        cam_center = camera['extrinsics'][:3, 3]
        dist = np.linalg.norm(g['pos'] - cam_center)
        
        # 2. Compute testing frequency based on resolution and distance
        # Pixel size in world units at distance dist
        fx = camera['intrinsics']['focal_length_x']
        fy = camera['intrinsics']['focal_length_y']
        # Approximate pixel size
        dx = dist / fx
        dy = dist / fy
        
        # 3. Apply scale-adaptive filter
        # Sigma_test is derived from pixel size. 
        # Source [S2, unofficial] implies matching Gaussian scale to testing frequency.
        # A common implementation for such filters adds variance proportional to pixel size squared.
        # We assume sigma_test^2 is a scalar variance added to both axes.
        # Note: Exact formula for sigma_test is not explicitly given in sources, 
        # but it is "informed of testing frequency" [S2, unofficial].
        # We use a placeholder for the specific frequency-dependent variance calculation [G].
        sigma_test_sq = compute_frequency_variance(dx, dy) 
        
        Sigma_reg = Sigma_2D + sigma_test_sq * np.eye(2)
        
        # 4. Adjust opacity
        det_Sigma_2D = np.linalg.det(Sigma_2D)
        det_Sigma_reg = np.linalg.det(Sigma_reg)
        
        # Guard against singular matrices
        if det_Sigma_2D < 1e-8 or det_Sigma_reg < 1e-8:
            C = 1.0
        else:
            C = np.sqrt(det_Sigma_2D) / np.sqrt(det_Sigma_reg)
            
        alpha_new = g['opacity'] * C
        
        projected_gaussians.append({
            'Sigma_reg': Sigma_reg,
            'alpha': alpha_new,
            'color': g['color'],
            'pos_2d': project_point(g['pos'], camera)
        })
        
    # 5. Integrate within pixel (Rasterization)
    image = np.zeros((resolution[1], resolution[0], 3))
    
    # Sort by depth for correct blending
    projected_gaussians.sort(key=lambda x: x['pos_2d'][2])
    
    for pg in projected_gaussians:
        # Rasterize the 2D Gaussian with Sigma_reg and alpha_new
        # This involves integrating the Gaussian PDF over each pixel
        # This is the "limiting case of super-sampling" [S2, unofficial]
        rasterize_gaussian(pg, image)
        
    return image

def compute_frequency_variance(dx, dy):
    """
    Computes the variance term sigma_test^2 based on pixel size.
    This function encapsulates the specific frequency-matching logic.
    Source [S2, unofficial] states the filter is "informed of testing frequency".
    A standard approach for such regularization is to set variance proportional 
    to the pixel area or squared pixel size to satisfy Nyquist.
    [G] Placeholder for the exact formula from the source implementation.
    """
    # Typical implementation for anti-aliasing filters:
    # sigma^2 = (pixel_size)^2 / 12 (uniform distribution variance) 
    # or similar. However, SA-GS specifically adapts to frequency.
    # We return a placeholder value representing the frequency-dependent variance.
    return (dx**2 + dy**2) / 4.0 # Example heuristic, not from source [G]

def rotation_matrix_from_quat(q):
    # Standard quaternion to rotation matrix conversion
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])

def compute_projection_jacobian(pos, camera):
    # Compute Jacobian of the projection function
    # This is a standard step in 3DGS
    # Returns 2x3 matrix
    pass

def project_point(pos, camera):
    # Project 3D point to 2D screen coordinates and depth
    pass

def rasterize_gaussian(pg, image):
    # Integrate the 2D Gaussian over the image pixels
    # Uses Sigma_reg and alpha_new
    pass
```

**Edge Cases and Pitfalls:**
*   **Scale Inconsistency:** Super-sampling and integration are only effective when the scale-adaptive filtering is activated. Without it, scale inconsistency leads to jaggedness at low sampling rates [S2, unofficial].
*   **Singular Matrices:** If the projected covariance is singular or near-singular, the determinant calculation for opacity scaling may fail. A guard should be added [G].
*   **Unbounded Scenes:** The method is tested on both bounded and unbounded scenes, but extreme distances may require careful handling of the frequency estimation [S2, unofficial].

## Subtopics

### [Alias-free 4D Gaussian Splatting](9872-alias-free-4d-gaussian-splatting.md)
Eliminates high-frequency artifacts in dynamic scenes by adapting the dilation scale using the ratio of Gaussian scales before and after temporal changes, unlike SA-GS's static test-time filter. Choose for 4DGS.

### [Adaptive-Scale Color Offset](13019-adaptive-scale-color-offset.md)
A training-stage module that corrects scale-dependent color mismatch by modifying only the SH DC coefficient. Choose for training-time color correction.

### [2D-GES Anti-Aliasing via Object Space Filtering](23122-2d-ges-anti-aliasing-via-object-space-filtering.md)
A training-free, test-time technique for 2D Gaussian Splatting that back-projects the EWA filter into object space. Choose for 2D-GES.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The method adds a constant overhead per Gaussian for computing the frequency-dependent variance and adjusting opacity. The rasterization step remains similar to standard Gaussian Splatting, but with the regularized covariance. No additional training time is required as it is a test-time plugin [S2, unofficial].
*   **Memory:** No additional memory is required for the Gaussian attributes themselves, as the filtering is applied dynamically during rendering. The pretrained field is unchanged [S2, unofficial].

**Measured Performance:**
*   SA-GS performs comparably with or better than MIP-Splatting across various settings and both bounded and unbounded scenes [S2, unofficial].
*   It significantly improves anti-aliasing performance over vanilla Gaussian Splatting, especially at low sampling rates [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Training-free, easy to integrate as a plugin, adapts to testing frequency, effective for both bounded and unbounded scenes [S2, unofficial].
*   **Limitations:** Requires careful implementation of the frequency-dependent variance term. Super-sampling benefits are contingent on the scale-adaptive filter being active [S2, unofficial].

**When to Use:**
*   Use SA-GS when you have a pretrained 3D Gaussian Splatting model and want to improve anti-aliasing at test time without retraining. It is particularly useful when rendering at multiple resolutions or camera distances [S2, unofficial].

## Background
SA-GS was introduced in the paper "SA-GS: Scale-Adaptive Gaussian Splatting for Training-Free Anti-Aliasing" [S2, unofficial]. It addresses the limitations of MIP-Splatting, which requires modifying the training procedure and uses filters unaware of the testing frequency [S2, unofficial]. SA-GS provides a more flexible and effective solution by applying 2D scale-adaptive filters at test time [S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] SA-GS: Scale-Adaptive Gaussian Splatting for Training-Free Anti-Aliasing, https://core.ac.uk/download/620273869.pdf, fetched 2026-10-28 (unofficial)

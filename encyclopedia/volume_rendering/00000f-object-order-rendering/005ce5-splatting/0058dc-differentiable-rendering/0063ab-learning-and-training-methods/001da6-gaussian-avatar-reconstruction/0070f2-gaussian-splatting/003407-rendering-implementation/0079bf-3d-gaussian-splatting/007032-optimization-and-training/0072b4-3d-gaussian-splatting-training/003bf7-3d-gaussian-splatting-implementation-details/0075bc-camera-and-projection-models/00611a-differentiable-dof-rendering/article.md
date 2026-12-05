# Differentiable DOF Rendering

Also called: Differentiable Depth of Field Rendering

## Overview
Differentiable DOF Rendering generates blurred images by convolving projected 2D Gaussians with depth-dependent blur kernels derived from a finite-aperture camera model, enabling the differentiable optimization of camera parameters and scene geometry [S1]. It differs from standard Gaussian Splatting [3D Gaussian Splatting](3D-Gaussian-Splatting.md) by explicitly modeling defocus blur via the Circle of Confusion (CoC), allowing the system to learn camera intrinsics (aperture, focal distance) alongside scene structure [S1].

## How it works
**Inputs:**
*   Set of 3D Gaussians $\mathcal{S}$ with means $\boldsymbol{\mu}$, covariances $\boldsymbol{\Sigma}$, colors, and opacities [S1].
*   Camera parameters: focal length $F$, aperture $A$, and focal distance $f$ [S1].
*   Image resolution $Q$ (pixel dimensions) [S1].

**Outputs:**
*   Rendered color image $\tilde{\mathbf{I}}$ [S1].
*   Rendered depth map $\tilde{\mathbf{D}}$ [S1].
*   Rendered CoC map $\tilde{\mathbf{M}}^{(coc)}$ [S1].

**Data Structures:**
*   **2D Gaussian $G_k'$**: Result of projecting 3D Gaussian $k$ to screen space. Defined by mean $\boldsymbol{\mu}_p$, covariance $\boldsymbol{\Sigma}'$, color $\mathbf{c}_k$, and opacity $\alpha_k$ [S1].
*   **Blur Kernel $G_k^{(coc)}$**: An isotropic 2D Gaussian kernel centered at $\boldsymbol{\mu}_p$ with covariance $\Sigma_k^{(coc)} = a \mathbf{I}$ [S1].
*   **Convolved Gaussian $G_k''$**: The result of $G_k' * G_k^{(coc)}$ [S1].

**Steps:**

1.  **Projection:** Transform each 3D Gaussian $G_k$ to 2D screen space to obtain $G_k'$ using the view transformation and projection Jacobian as defined in [Camera and Projection Models](23322-camera-and-projection-models.md) [S1].
2.  **CoC Radius Calculation:** For each projected 2D Gaussian $G_k'$, calculate the Circle of Confusion radius $R_k^{(coc)}$ based on its center depth $z_k$ (the $z$-coordinate of the transformed mean in camera space) [S1]:
    $$ R_k^{(coc)} = \frac{1}{2} Q \left| \frac{1}{z_k} - \frac{1}{f} \right| $$
    where $Q = \frac{F}{A}$ is the simplified aperture parameter, $F$ is the lens focal length, $A$ is the aperture, and $f$ is the focal distance [S1].
3.  **Blur Kernel Construction:** Construct the isotropic blur kernel $G_k^{(coc)}$ with covariance $\Sigma_k^{(coc)} = a \mathbf{I}$ [S1]:
    $$ G_k^{(coc)}(\mathbf{x}) = \exp \left( -\frac{1}{2} \mathbf{x}^T \Sigma_k^{(coc)} \mathbf{x} \right) $$
    The scalar $a$ is determined by minimizing the $L_2$ distance between the Gaussian kernel and a uniform intensity distribution within the CoC radius $R_k^{(coc)}$ [S1]:
    $$ a = \frac{(R_k^{(coc)})^2}{2 \ln 4} $$
4.  **Convolution:** Convolve the projected 2D Gaussian $G_k'$ with the blur kernel $G_k^{(coc)}$ to obtain the convolved Gaussian $G_k''$ [S1]:
    $$ G_k'' = G_k' * G_k^{(coc)} $$
    Since the convolution of two Gaussians is a Gaussian, $G_k''$ remains a valid 2D Gaussian primitive, preserving the rasterization consistency [S1].
5.  **Re-evaluation of Pixel Associations:** Because convolution changes the spatial support of the Gaussians, re-evaluate the set of Gaussians linked to each pixel, denoted as $N_{x'}$ [S1].
6.  **Compositing:** Accumulate contributions from the convolved Gaussians to compute the final color $\tilde{\mathbf{I}}$, depth $\tilde{\mathbf{D}}$, and CoC map $\tilde{\mathbf{M}}^{(coc)}$ for each pixel $\mathbf{x}$ [S1]:
    $$ \tilde{\mathbf{I}}(\mathbf{x}) = \sum_{i=1}^{N_{x'}} \mathbf{c}_i \alpha_i' T_i' $$
    $$ \tilde{\mathbf{D}}(\mathbf{x}) = \frac{\sum_{i=1}^{N_{x'}} \alpha_i' T_i' z_i}{\sum_{i=1}^{N_{x'}} \alpha_i' T_i'} $$
    $$ \tilde{\mathbf{M}}^{(coc)}(\mathbf{x}) = \sum_{i=1}^{N_{x'}} \alpha_i' T_i' R_i^{(coc)} $$
    where $\alpha_i' = G_i''(\mathbf{x})$ is the opacity of the convolved Gaussian at pixel $\mathbf{x}$, $T_i' = \prod_{j=1}^{i-1} (1 - \alpha_j')$ is the transmittance, and $z_i$ is the depth of the $i$-th Gaussian [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def differentiable_dof_render(gaussians_3d, camera_params, image_shape):
    # gaussians_3d: list of dicts with 'mu' (3,), 'Sigma' (3,3), 'color' (3,), 'opacity' (scalar)
    # camera_params: dict with 'F', 'A', 'f', 'W', 'b', 'J' (Jacobian of projection from parent)
    # image_shape: (H, W)
    
    Q = camera_params['F'] / camera_params['A']
    H, W = image_shape
    
    # Step 1: Project 3D Gaussians to 2D (per parent principles)
    gaussians_2d = []
    for g in gaussians_3d:
        mu_c = camera_params['W'] @ g['mu'] + camera_params['b']
        Sigma_c = camera_params['W'] @ g['Sigma'] @ camera_params['W'].T
        mu_p = camera_params['J'] @ mu_c[:2]
        Sigma_p = camera_params['J'] @ camera_params['W'] @ g['Sigma'] @ camera_params['W'].T @ camera_params['J'].T
        z_k = mu_c[2]
        gaussians_2d.append({'mu': mu_p, 'Sigma': Sigma_p, 'color': g['color'], 'opacity': g['opacity'], 'z': z_k})
        
    # Step 2 & 3: Compute CoC radius and blur kernel covariance
    convolved_gaussians = []
    for g2d in gaussians_2d:
        z_k = g2d['z']
        f = camera_params['f']
        R_coc = 0.0 if z_k == 0 else 0.5 * Q * abs(1.0/z_k - 1.0/f)
        a = (R_coc ** 2) / (2.0 * math.log(4))
        # Convolution of Gaussians adds covariances: Sigma'' = Sigma' + a*I
        Sigma_conv = [[g2d['Sigma'][0][0] + a, g2d['Sigma'][0][1]],
                      [g2d['Sigma'][1][0], g2d['Sigma'][1][1] + a]]
        convolved_gaussians.append({'mu': g2d['mu'], 'Sigma': Sigma_conv, 'color': g2d['color'],
                                    'opacity': g2d['opacity'], 'z': g2d['z'], 'R_coc': R_coc})
        
    # Step 4, 5, 6: Rasterize convolved Gaussians
    convolved_gaussians.sort(key=lambda x: x['z']) # Sort by depth for alpha blending [G]
    
    # Initialize output buffers and transmittance
    color_img = [[(0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
    depth_img = [[0.0 for _ in range(W)] for _ in range(H)]
    coc_img = [[0.0 for _ in range(W)] for _ in range(H)]
    T = [[1.0 for _ in range(W)] for _ in range(H)]
    
    for g in convolved_gaussians:
        mu = g['mu']
        Sigma = g['Sigma']
        # Compute bounding box from covariance [G]
        std_x = math.sqrt(Sigma[0][0])
        std_y = math.sqrt(Sigma[1][1])
        x_min, x_max = max(0, int(mu[0] - 3*std_x)), min(W, int(mu[0] + 3*std_x))
        y_min, y_max = max(0, int(mu[1] - 3*std_y)), min(H, int(mu[1] + 3*std_y))
        
        # Inverse covariance for Gaussian evaluation
        det = Sigma[0][0]*Sigma[1][1] - Sigma[0][1]*Sigma[1][0]
        inv_S = [[Sigma[1][1]/det, -Sigma[0][1]/det], [-Sigma[1][0]/det, Sigma[0][0]/det]]
        
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                dx, dy = x - mu[0], y - mu[1]
                exponent = -0.5 * (dx*(inv_S[0][0]*dx + inv_S[0][1]*dy) + dy*(inv_S[1][0]*dx + inv_S[1][1]*dy))
                alpha_prime = math.exp(exponent)
                if alpha_prime < 1e-4: continue
                
                T_cur = T[y][x]
                weight = alpha_prime * T_cur
                color_img[y][x] = tuple(color_img[y][x][k] + g['color'][k] * weight for k in range(3))
                depth_img[y][x] += weight * g['z']
                coc_img[y][x] += weight * g['R_coc']
                T[y][x] *= (1.0 - alpha_prime)
                
    # Normalize depth and CoC maps by accumulated opacity
    for y in range(H):
        for x in range(W):
            denom = 1.0 - T[y][x]
            if denom > 1e-6:
                depth_img[y][x] /= denom
                coc_img[y][x] /= denom
            else:
                depth_img[y][x] = 0.0
                coc_img[y][x] = 0.0
                
    return color_img, depth_img, coc_img
```

**Parameters:**
*   $F$ (Focal Length): Input camera parameter [S1].
*   $A$ (Aperture): Input camera parameter [S1].
*   $f$ (Focal Distance): Input camera parameter [S1].
*   $Q$ (Simplified Aperture Parameter): Derived from $F/A$ [S1].

**Edge Cases and Pitfalls:**
*   **Depth Zero:** Division by $z_k$ in the CoC radius formula requires handling $z_k=0$ [G].
*   **Precision:** CUDA-customized rasterization is used to incorporate Gaussian convolution and derivative calculations for efficiency and differentiability [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Enables differentiable optimization of camera parameters ($f, Q$) and scene geometry [S1]. Mitigates reconstruction artifacts caused by defocus blur [S1].
*   **Limitations:** Requires re-evaluation of pixel-Gaussian associations after convolution, increasing computational overhead compared to standard splatting [S1].
*   **When to use:** When training data contains natural defocus blur and the goal is to reconstruct a scene with accurate camera intrinsics or to perform post-capture refocusing [S1].

## Background
Originated in "DOF-GS: Adjustable Depth-of-Field 3D Gaussian Splatting for Post-Capture Refocusing, Defocus Rendering and Blur Removal" [S1]. The method extends 3D Gaussian Splatting by integrating a finite-aperture camera model to simulate depth-of-field effects, allowing the system to learn from blurred images [S1].

## Sources
[S1] DOF-GS: Adjustable Depth-of-Field 3D Gaussian Splatting for Post-Capture Refocusing, Defocus Rendering and Blur Removal, https://doi.org/10.1109/cvpr52734.2025.01984, fetched 2026-10-29

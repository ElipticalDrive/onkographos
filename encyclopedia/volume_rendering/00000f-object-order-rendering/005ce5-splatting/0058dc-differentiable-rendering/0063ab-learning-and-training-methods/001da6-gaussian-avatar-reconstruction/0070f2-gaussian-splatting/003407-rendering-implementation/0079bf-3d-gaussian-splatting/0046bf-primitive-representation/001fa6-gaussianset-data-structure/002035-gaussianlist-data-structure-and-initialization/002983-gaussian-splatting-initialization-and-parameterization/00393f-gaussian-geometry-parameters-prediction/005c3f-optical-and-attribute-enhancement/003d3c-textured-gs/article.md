# Textured-GS

Also called: Gaussian Splatting with Spatially Defined Color and Opacity

## Overview
Textured-GS is a rendering method that enhances the textural representation of individual 3D Gaussians by modeling spatially defined color and opacity variations across the Gaussian ellipsoidal surface using Spherical Harmonics (SH) [S1]. Unlike standard 3D Gaussian Splatting (3DGS), where each Gaussian exhibits a single color from a specific viewing direction and fixed opacity, Textured-GS allows a single Gaussian to display different colors and opacities at various points on its surface [S1]. This is achieved by evaluating SH basis functions against the normalized surface intersection vector rather than the global viewing vector, enabling complex features like "unidirectional Gaussians" (opaque on one side, transparent on the other) without increasing the number of Gaussians or adding extra parameters beyond the existing SH framework [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians initialized from Mini-Splatting output [S1]. The input does not include pre-loaded view-dependent color data [S1].
*   **Output:** Rendered images with spatially varying color and opacity per Gaussian, and optimized SH coefficients for color and opacity [S1].

**Data Structures:**
Each Gaussian $i$ retains the standard 3DGS parameters but expands the SH channel allocation:
*   $\mathbf{x}_i \in \mathbb{R}^3$: Center position.
*   $\mathbf{q}_i \in \mathbb{R}^4$: Rotation quaternion.
*   $\mathbf{s}_i \in \mathbb{R}^3$: Scale parameters $(s_x, s_y, s_z)$.
*   $\alpha_i \in [0, 1]$: Base opacity (Note: Textured-GS replaces the scalar opacity with a spatially varying opacity field, but retains a base parameter or uses the SH opacity channel directly. The source implies the opacity is fully defined by the SH channel [S1]).
*   $\boldsymbol{\gamma}_{lm, i} \in \mathbb{R}^3$: SH coefficients for color (RGB).
*   $\boldsymbol{\alpha}_{lm, i} \in \mathbb{R}$: SH coefficients for opacity (1 channel).
*   **Total SH Channels:** 4 channels per Gaussian (3 for color, 1 for opacity) [S1]. Standard 3DGS uses 3 channels for color only [S1].

**Mathematical Formulation:**
The Gaussian is modeled as an ellipsoid in its local coordinate system:
$$ \frac{x^2}{s_x^2} + \frac{y^2}{s_y^2} + \frac{z^2}{s_z^2} = 1 \quad (1) $$

For a viewing ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ and $\mathbf{d}$ are the ray origin and direction transformed into the Gaussian's local coordinate system, the intersection points are found by substituting the ray equation into the ellipsoid equation:
$$ \frac{(o_x + t d_x)^2}{s_x^2} + \frac{(o_y + t d_y)^2}{s_y^2} + \frac{(o_z + t d_z)^2}{s_z^2} = 1 \quad (2) $$

Expanding this yields a quadratic equation $At^2 + Bt + C = 0$, where:
$$ A = \frac{d_x^2}{s_x^2} + \frac{d_y^2}{s_y^2} + \frac{d_z^2}{s_z^2} $$
$$ B = 2 \left( \frac{o_x d_x}{s_x^2} + \frac{o_y d_y}{s_y^2} + \frac{o_z d_z}{s_z^2} \right) $$
$$ C = \frac{o_x^2}{s_x^2} + \frac{o_y^2}{s_y^2} + \frac{o_z^2}{s_z^2} - 1 \quad (3) $$

The intersection parameter $t$ is solved using the quadratic formula:
$$ t = \frac{-B \pm \sqrt{B^2 - 4AC}}{2A} \quad (4) $$
The intersection point with the lower $t$ value (closer to the ray origin) is selected [S1].

Let $\mathbf{p}$ be the selected intersection point. This point is transformed into the Gaussian's local coordinate system and normalized by the scale parameters to obtain the normalized vector $\mathbf{n}$:
$$ \mathbf{n} = \left( \frac{p_x}{s_x}, \frac{p_y}{s_y}, \frac{p_z}{s_z} \right) \quad (5) $$
Note: The source specifies using the square root of the scale parameters $\sqrt{s}$ for the ellipsoid in Equation 8 during optimization, but the normalization in the intersection calculation uses $s$ directly as per the ellipsoid definition [S1]. The vector $\mathbf{n}$ lies on the unit sphere surface relative to the scaled coordinates.

**Rendering:**
The color $\mathbf{c}_i$ and opacity $\alpha_i$ at the intersection point are computed by evaluating the SH basis functions $Y_{lm}$ using the normalized vector $\mathbf{n}$ instead of the viewing vector $\mathbf{v}$:
$$ \mathbf{c}_i = \sum_{l=0}^{L} \sum_{m=-l}^{l} \boldsymbol{\gamma}_{lm, i} Y_{lm}(\mathbf{n}) \quad (6) $$
$$ \alpha_i = \sum_{l=0}^{L} \sum_{m=-l}^{l} \boldsymbol{\alpha}_{lm, i} Y_{lm}(\mathbf{n}) \quad (7) $$
The degree level $L$ is set to 3, using the same number of parameters as standard 3DGS [S1]. Sigmoid activation functions are applied to the resulting color and opacity coefficients to ensure smooth gradients [S1].

**Optimization Steps:**
1.  **Initialization:** Start with Gaussians from Mini-Splatting output. Do not load view-dependent color as input [S1].
2.  **Scale Parameterization:** Use the square root of the scale parameters ($\sqrt{s}$) for the ellipsoid equation during optimization to facilitate better performance for larger ellipsoids, though this does not alter the actual Gaussian size in splatting [S1].
3.  **Gradient Update:** Unlike standard 3DGS, which aggregates loss from all pixels and updates SH coefficients once per iteration, Textured-GS updates SH coefficients incrementally after each pixel is processed [S1]. This is necessary because the parameterization vector $\mathbf{n}$ varies with each pixel, unlike the constant viewing vector in standard 3DGS [S1].
4.  **Loss Function:** The loss function is identical to the original 3DGS framework:
    $$ \mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{D-SSIM} \quad (8) $$
    where $\lambda = 0.2$ [S1].
5.  **Adaptive Control:** Remove adaptive control modules (splitting/cloning) from the 3DGS framework to streamline optimization and prevent conflicts with the new parameterization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_textured_gaussian(gaussian, ray_origin, ray_direction, camera_to_world_transform):
    """
    Renders a single textured Gaussian for a given ray.
    Args:
        gaussian: Object with attributes .mu (center), .q (rotation), .s (scale), .gamma (color SH coeffs), .alpha_sh (opacity SH coeffs).
        ray_origin: 3D vector, camera origin in world space.
        ray_direction: 3D vector, ray direction in world space.
        camera_to_world_transform: 4x4 matrix.
    Returns:
        color: 3D vector (RGB).
        opacity: float.
        depth: float (distance to intersection).
    """
    # 1. Transform ray to Gaussian local coordinate system
    # Inverse rotation and translation of the Gaussian
    rot_inv = quaternion_to_rotation_matrix(gaussian.q).T
    center = gaussian.mu
    local_ray_origin = rot_inv @ (ray_origin - center)
    local_ray_direction = rot_inv @ ray_direction
    
    sx, sy, sz = gaussian.s
    
    # 2. Calculate intersection with ellipsoid
    # Equation: (ox + t*dx)^2/sx^2 + ... = 1
    # Ax^2 + Bx + C = 0
    dx, dy, dz = local_ray_direction
    ox, oy, oz = local_ray_origin
    
    A = (dx**2 / sx**2) + (dy**2 / sy**2) + (dz**2 / sz**2)
    B = 2 * ((ox * dx / sx**2) + (oy * dy / sy**2) + (oz * dz / sz**2))
    C = (ox**2 / sx**2) + (oy**2 / sy**2) + (oz**2 / sz**2) - 1
    
    discriminant = B**2 - 4 * A * C
    if discriminant < 0:
        return None, None, None # No intersection
    
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-B - sqrt_disc) / (2 * A)
    t2 = (-B + sqrt_disc) / (2 * A)
    
    # Select closest intersection
    t = t1 if t1 > 0 else t2
    if t <= 0:
        return None, None, None # Intersection behind ray origin
    
    # 3. Calculate normalized vector n
    # Intersection point in local coords
    px = ox + t * dx
    py = oy + t * dy
    pz = oz + t * dz
    
    # Normalize by scale
    nx = px / sx
    ny = py / sy
    nz = pz / sz
    
    # 4. Evaluate SH for Color and Opacity using n
    # SH Degree L=3
    color = evaluate_sh(gaussian.gamma, nx, ny, nz) # Returns 3D vector
    opacity = evaluate_sh(gaussian.alpha_sh, nx, ny, nz) # Returns scalar
    
    # Apply sigmoid to ensure valid ranges
    color = sigmoid(color)
    opacity = sigmoid(opacity)
    
    # Clamp opacity to [0, 1]
    opacity = max(0.0, min(1.0, opacity))
    
    return color, opacity, t

def evaluate_sh(coeffs, nx, ny, nz):
    """
    Evaluates SH basis functions up to degree 3.
    Args:
        coeffs: Array of SH coefficients.
        nx, ny, nz: Components of the normalized vector n.
    Returns:
        Result of SH evaluation.
    """
    # Standard SH basis functions for degree 3
    # Y0_0 = 1/(2*sqrt(pi))
    # Y1_-1 = sqrt(3/(4*pi)) * y
    # Y1_0 = sqrt(3/(4*pi)) * z
    # Y1_1 = sqrt(3/(4*pi)) * x
    # ... and so on for higher degrees
    # Implementation details omitted for brevity, assuming standard SH eval function
    return sh_basis_eval(coeffs, nx, ny, nz)
```

## Subtopics

### Recolorable Textures with Palette Color
Extends Textured-GS with a learnable palette color $c_{pal}$ to enable real-time color editing by shifting the view-independent color [S2]. The view-independent color $c_{ind}$ of the $i$-th Gaussian at intersection point $p_i$ is defined as $c_{ind} = c_{pal} + (c_{tex})_i(p_i)$, where $c_{pal}$ is shared across all Gaussians in a basic scene and $(c_{tex})_i(p_i)$ is the sampled texture color [S2]. $c_{pal}$ is initialized as the mean color of input multi-view images and optimized using an RGB reconstruction loss combined with L1 sparsity regularization on the texture [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Requires 4 channels of SH coefficients (3 for color, 1 for opacity) instead of 3, increasing storage size slightly compared to baseline with the same Gaussian count [S1].
*   **Training Time:** On the Bicycle Scene (Mip-NeRF 360), training time is 10m52s [S1].
*   **Rendering Speed:** 161 FPS on the Bicycle Scene (Mip-NeRF 360) [S1].

**Measured Performance:**
*   **Mip-NeRF 360:** SSIM 0.828, PSNR 28.54, LPIPS 0.189 with 0.49M Gaussians [S1].
*   **Tanks&Temples:** SSIM 0.841, PSNR 23.14, LPIPS 0.183 with 0.20M Gaussians [S1].
*   **Deep Blending:** SSIM 0.903, PSNR 29.41, LPIPS 0.243 with 0.35M Gaussians [S1].
*   **Resource Usage (Bicycle Scene):** 4.53GB memory, 164MB file size [S1].

**Strengths and Limitations:**
*   **Strengths:** Achieves comparable or superior rendering quality to standard 3DGS and Mini-Splatting while requiring significantly fewer Gaussians [S1]. Effectively addresses sharp feature representation and serrated edges seen in low-count Gaussian methods [S1].
*   **Limitations:** Slightly higher storage size due to the extra opacity SH channel [S1]. Rendering speed and training time still have room for optimization [S1].

**When to Use:**
Use Textured-GS when high-fidelity textural details are required with a limited number of Gaussians, or when modeling complex opacity variations (e.g., unidirectional transparency) is necessary [S1].

## Background
Textured-GS was introduced to address the bottleneck of Gaussian representation in rendering performance, specifically the limitation that a Gaussian represented with SH coefficients exhibits only a single color from a specific viewing angle [S1]. The method adapts the Mini-Splatting architecture to integrate textured Gaussians, validating the approach on pre-optimized 3D Gaussian scenes [S1]. It builds on the principles of Elliptical Weighted Average (EWA) volume splatting and differentiable Gaussian splatting [S1].

## Sources
[S1] Textured-GS: Gaussian Splatting with Spatially Defined Color and Opacity, https://core.ac.uk/works/391755422, fetched 2026-10-30
[S2] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30

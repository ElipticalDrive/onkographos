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
*   $\boldsymbol{\gamma}_i \in \mathbb{R}^{3 \times 16}$: SH coefficients for color (RGB), stored as a list of 3 lists of 16 floats.
*   $\boldsymbol{\alpha}_i \in \mathbb{R}^{16}$: SH coefficients for opacity (1 channel), stored as a list of 16 floats.
*   **Total SH Channels:** 4 channels per Gaussian (3 for color, 1 for opacity) [S1]. Standard 3DGS uses 3 channels for color only [S1]. The scalar opacity $\alpha_i$ is replaced by a spatially varying opacity field modeled via the SH opacity channel [S1].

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

The intersection point is computed as $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S1]. This point is transformed into the Gaussian's local coordinate system and normalized by the scale parameters to obtain the normalized vector $\mathbf{n}$:
$$ \mathbf{n} = \left( \frac{p_x}{s_x}, \frac{p_y}{s_y}, \frac{p_z}{s_z} \right) \quad (5) $$
The vector $\mathbf{n}$ lies on the unit sphere surface relative to the scaled coordinates [S1].

**Rendering:**
The color $\mathbf{c}_i$ and opacity $\alpha_i$ at the intersection point are computed by evaluating the SH basis functions $Y_{lm}$ using the normalized vector $\mathbf{n}$ instead of the viewing vector $\mathbf{v}$:
$$ \mathbf{c}_i = \sum_{l=0}^{L} \sum_{m=-l}^{l} \boldsymbol{\gamma}_{lm, i} Y_{lm}(\mathbf{n}) \quad (6) $$
$$ \alpha_i = \sum_{l=0}^{L} \sum_{m=-l}^{l} \boldsymbol{\alpha}_{lm, i} Y_{lm}(\mathbf{n}) \quad (7) $$
The degree level $L$ is set to 3, using the same number of parameters as standard 3DGS [S1]. Sigmoid activation functions are applied to the resulting color and opacity coefficients to ensure smooth gradients [S1].

**Optimization Steps:**
1.  **Initialization:** Start with Gaussians from Mini-Splatting output [S1].
2.  **Scale Parameterization:** Use the square root of the scale parameters ($\sqrt{s}$) for the ellipsoid equation during optimization to facilitate better performance for larger ellipsoids, though this does not alter the actual Gaussian size in splatting [S1].
3.  **Gradient Update:** Unlike standard 3DGS, which aggregates loss from all pixels and updates SH coefficients once per iteration, Textured-GS updates SH coefficients incrementally after each pixel is processed [S1]. This is necessary because the parameterization vector $\mathbf{n}$ varies with each pixel, unlike the constant viewing vector in standard 3DGS [S1].
4.  **Loss Function:** The loss function is identical to the original 3DGS framework:
    $$ \mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{D-SSIM} \quad (8) $$
    where $\lambda = 0.2$ [S1].
5.  **Adaptive Control:** Remove adaptive control modules (splitting/cloning) from the 3DGS framework to streamline optimization and prevent conflicts with the new parameterization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def quat_to_rot(q):
    w, x, y, z = q
    return [
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
    ]

def sh_eval_degree3(coeffs, nx, ny, nz):
    # Standard SH basis evaluation for degree 3 [G]
    x, y, z = nx, ny, nz
    x2, y2, z2 = x*x, y*y, z*z
    val = 0.0
    val += coeffs[0] * 0.282095
    val += coeffs[1] * (-0.488603 * y)
    val += coeffs[2] * 0.488603 * z
    val += coeffs[3] * (-0.488603 * x)
    val += coeffs[4] * 1.092548 * x * y
    val += coeffs[5] * (-1.092548 * y * z)
    val += coeffs[6] * 0.946174 * (3*z2 - 1) * 0.5
    val += coeffs[7] * (-1.092548 * x * z)
    val += coeffs[8] * 0.546274 * (x2 - y2)
    val += coeffs[9] * (-0.5900435 * y * (3*x2 - y2))
    val += coeffs[10] * 2.890611 * z * (x2 - y2)
    val += coeffs[11] * 0.457046 * y * (5*z2 - 1)
    val += coeffs[12] * 0.373176 * z * (5*z2 - 3)
    val += coeffs[13] * 0.457046 * x * (5*z2 - 1)
    val += coeffs[14] * (-1.445306 * z * (x2 - y2))
    val += coeffs[15] * 0.5900435 * x * (x2 - 3*y2)
    return val

def render_textured_gaussian(gaussian, ray_origin, ray_direction):
    """
    Renders a single textured Gaussian for a given ray.
    Args:
        gaussian: Object with attributes .mu (center), .q (rotation), .s (scale), 
                  .gamma (color SH coeffs, shape [3, 16]), .alpha_sh (opacity SH coeffs, shape [16]).
        ray_origin: 3D vector, camera origin in world space.
        ray_direction: 3D vector, ray direction in world space.
    Returns:
        color: 3D vector (RGB).
        opacity: float.
        depth: float (distance to intersection).
    """
    # 1. Transform ray to Gaussian local coordinate system
    rot_inv = quat_to_rot(gaussian.q)
    center = gaussian.mu
    local_ray_origin = [
        rot_inv[0][0]*(ray_origin[0]-center[0]) + rot_inv[0][1]*(ray_origin[1]-center[1]) + rot_inv[0][2]*(ray_origin[2]-center[2]),
        rot_inv[1][0]*(ray_origin[0]-center[0]) + rot_inv[1][1]*(ray_origin[1]-center[1]) + rot_inv[1][2]*(ray_origin[2]-center[2]),
        rot_inv[2][0]*(ray_origin[0]-center[0]) + rot_inv[2][1]*(ray_origin[1]-center[1]) + rot_inv[2][2]*(ray_origin[2]-center[2])
    ]
    local_ray_direction = [
        rot_inv[0][0]*ray_direction[0] + rot_inv[0][1]*ray_direction[1] + rot_inv[0][2]*ray_direction[2],
        rot_inv[1][0]*ray_direction[0] + rot_inv[1][1]*ray_direction[1] + rot_inv[1][2]*ray_direction[2],
        rot_inv[2][0]*ray_direction[0] + rot_inv[2][1]*ray_direction[1] + rot_inv[2][2]*ray_direction[2]
    ]
    
    sx, sy, sz = gaussian.s
    dx, dy, dz = local_ray_direction
    ox, oy, oz = local_ray_origin
    
    # 2. Calculate intersection with ellipsoid
    A = (dx**2 / sx**2) + (dy**2 / sy**2) + (dz**2 / sz**2)
    B = 2 * ((ox * dx / sx**2) + (oy * dy / sy**2) + (oz * dz / sz**2))
    C = (ox**2 / sx**2) + (oy**2 / sy**2) + (oz**2 / sz**2) - 1
    
    discriminant = B**2 - 4 * A * C
    if discriminant < 0 or A < 1e-9:
        return None, None, None
    
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-B - sqrt_disc) / (2 * A)
    t2 = (-B + sqrt_disc) / (2 * A)
    
    # Select closest positive intersection
    t = t1 if t1 < t2 else t2
    if t <= 0:
        return None, None, None
    
    # 3. Calculate normalized vector n
    px = ox + t * dx
    py = oy + t * dy
    pz = oz + t * dz
    
    nx = px / sx
    ny = py / sy
    nz = pz / sz
    
    # 4. Evaluate SH for Color and Opacity using n
    color = [0.0, 0.0, 0.0]
    for ch in range(3):
        color[ch] = sigmoid(sh_eval_degree3(gaussian.gamma[ch], nx, ny, nz))
    opacity = sigmoid(sh_eval_degree3(gaussian.alpha_sh, nx, ny, nz))
    
    # Clamp opacity to [0, 1]
    opacity = max(0.0, min(1.0, opacity))
    
    return color, opacity, t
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
*   **Limitations:** Slightly higher storage size due to the extra opacity SH channel [S1].

**When to Use:**
Use Textured-GS when high-fidelity textural details are required with a limited number of Gaussians, or when modeling complex opacity variations (e.g., unidirectional transparency) is necessary [S1].

## Background
Textured-GS was introduced to address the bottleneck of Gaussian representation in rendering performance, specifically the limitation that a Gaussian represented with SH coefficients exhibits only a single color from a specific viewing angle [S1]. The method adapts the Mini-Splatting architecture to integrate textured Gaussians, validating the approach on pre-optimized 3D Gaussian scenes [S1]. It builds on the principles of Elliptical Weighted Average (EWA) volume splatting and differentiable Gaussian splatting [S1].

## Sources
[S1] Textured-GS: Gaussian Splatting with Spatially Defined Color and Opacity, https://core.ac.uk/works/391755422, fetched 2026-10-30
[S2] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30

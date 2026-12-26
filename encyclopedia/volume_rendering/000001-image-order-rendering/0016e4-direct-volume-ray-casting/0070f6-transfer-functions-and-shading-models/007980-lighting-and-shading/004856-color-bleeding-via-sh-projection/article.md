# Color Bleeding via SH Projection

Also called: Chromaticity Effects, Diffuse Shadowed Radiance Transfer

## Overview
This method computes indirect illumination (color bleeding) in direct volume rendering by projecting the accumulated radiance from random rays onto Spherical Harmonics (SH) basis functions. It differs from prior approaches like Ritschel [Rit07] by evaluating the full front-to-back volume rendering integral to capture chromaticity effects, rather than considering only absorption.

## How it works
**Inputs:** Scalar field $V(\mathbf{x})$, transfer function $T$, material function $M$ (optional), SH degree $L$.
**Outputs:** Shaded volume rendering image.

**Data Structures:**
*   **SH Coefficients:** A vector of coefficients $c_{lm}$ for each color channel ($r, g, b$) and each SH basis function index $k$ (where $k$ maps to $(l,m)$). Size: $(2L+1)^2 \times 3$.
*   **Ray Sample:** Accumulated color $\mathbf{C}_{acc} \in [0,1]^3$ and direction $\omega_i$.

**Steps:**
1.  **Ray Casting:** For each voxel (or sample point) $\mathbf{x}$, cast $N$ rays in random directions $\omega_i$ using a modified adaptive sampling scheme [S1].
2.  **Radiance Accumulation:** Evaluate the front-to-back compositing volume rendering integral along each ray $\omega_i$ to obtain the accumulated radiance $L_{mi}(\mathbf{x}, \omega_i)$ [S1]. This integral models color and intensity changes (chromaticity) as the ray travels through the medium.
    *   *Note:* The material function $M$ can be evaluated during ray marching. If so, it influences the bleeding color but requires re-projection if changed. Alternatively, neglect $M$ during marching and use transfer function color to allow interactive exchange if hues are similar [S1].
3.  **SH Projection:** For each ray $i$, compute the SH basis function values $Y_{lm}(\vartheta_i, \phi_i)$ for the ray direction $\omega_i$ (defined by spherical angles $\vartheta_i, \phi_i$) [S1].
4.  **Weighting and Accumulation:** Update the total SH coefficients by adding the accumulated color weighted by the basis functions:
    $$ c_{lm}^{new} = c_{lm}^{old} + \mathbf{C}_{acc} \cdot Y_{lm}(\vartheta_i, \phi_i) $$
    *   *Pitfall:* Omit the weighting with the clamped cosine term (dependent on the angle between $\nabla \tau$ and the light vector) because the modified sampling approach already incorporates similar behavior [S1].
5.  **Rendering:** Substitute the computed SH coefficients $L_{mi}$ into the rendering equation (Equation 1 in [S1]) to generate the final image.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialize SH coefficients for all color channels
# SH_SIZE = (2*L + 1)**2
sh_coeffs = zeros(SH_SIZE, 3) 

for each voxel x in volume:
    for i in range(num_rays):
        # 1. Cast ray in random direction omega_i
        omega_i = sample_direction(x)
        
        # 2. Evaluate front-to-back integral to get accumulated color
        # This models chromaticity effects
        C_acc = front_to_back_rendering(x, omega_i)
        
        # 3. Get SH basis values for the ray direction
        # theta, phi are spherical coordinates of omega_i
        theta, phi = spherical_coordinates(omega_i)
        Y_lm = spherical_harmonics_basis(theta, phi, L)
        
        # 4. Update SH projection
        # Weight accumulated color by basis function
        # Note: No clamped cosine weighting is applied [S1]
        sh_coeffs += C_acc * Y_lm.reshape(-1, 1)

# 5. Render using the accumulated SH coefficients
# Substitute L_mi into the final rendering equation
image = render_with_sh(sh_coeffs)
```

## Operating characteristics
*   **Complexity:** The method requires casting multiple rays per voxel for Monte-Carlo integration, followed by an SH projection. The complexity is $O(V \cdot N \cdot L^2)$ where $V$ is the number of voxels, $N$ is the number of rays, and $L$ is the SH degree.
*   **Performance:** The approach allows for the computation of color bleeding effects via a straightforward extension to diffuse shadowed radiance transfer [S1].
*   **Strengths:** Achieves better depth separation compared to conventional gradient-based shading [S1]. Captures chromaticity effects which absorption-only models miss [S1].
*   **Limitations:** If the material function $M$ is included in the ray marching, it cannot be exchanged interactively without re-performing the SH projection [S1].

## Background
This method was presented by Lindemann and Ropinski in 2010 [S1]. It extends the concept of diffuse shadowed radiance transfer by incorporating chromaticity effects through the full volume rendering integral, contrasting with Ritschel's earlier work which considered only absorption [Rit07].

## Sources
[S1] Advanced Light Material Interaction for Direct Volume Rendering, https://doi.org/10.2312/vg/vg10/101-108, fetched 2026-10-26

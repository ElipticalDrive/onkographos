# Gradient-Magnitude Opacity Modulation

Also called: Gradient-Magnitude Opacity Modulation for Encrypted Volume Rendering, Gradient-based Opacity Modulation

## Overview
Gradient-Magnitude Opacity Modulation is a technique used in encrypted volume rendering to improve visual quality by incorporating surface boundary information into the opacity calculation [S1]. It addresses the limitation of standard encrypted volume rendering, where the inability to perform complex compositing operations (like the Porter/Duff 'over' operator) results in degraded image fidelity [S1]. By pre-calculating and encrypting gradient magnitudes, the method modulates opacity based on local data variation, leading to substantial visual quality improvement over unmodulated encrypted rendering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Encrypted volume data values and pre-calculated, encrypted gradient magnitudes for each voxel [S1].
*   **Output:** A rendered image with improved visual quality compared to unmodulated encrypted rendering, though inferior to standard Porter/Duff compositing [S1].

**Data Structures:**
*   **Encrypted Data Values:** Ciphertexts corresponding to voxel intensities [G].
*   **Encrypted Gradient Magnitudes:** Ciphertexts corresponding to the magnitude of the gradient vector at each voxel [G]. The gradient magnitude is computed from the underlying plaintext data before encryption [S1].

**Steps:**
1.  **Pre-calculation (Plaintext Domain):** Compute the gradient magnitude for each voxel in the volume data [S1].
2.  **Encryption:** Encrypt both the original voxel data values and the pre-calculated gradient magnitudes using a homomorphic encryption scheme (specifically Paillier) [S1].
3.  **Rendering (Encrypted Domain):** During ray casting, sample the encrypted voxel values and encrypted gradient magnitudes. Modulate the opacity contribution of each sample using the encrypted gradient magnitude [S1].
4.  **Compositing Limitation:** The method acknowledges that it cannot implement the standard Porter/Duff 'over' operator compositing because the Paillier scheme does not support multiplication of encrypted numbers [S1].

**Formulas:**
*   Gradient Magnitude: $|\nabla f| = \sqrt{(\frac{\partial f}{\partial x})^2 + (\frac{\partial f}{\partial y})^2 + (\frac{\partial f}{\partial z})^2}$ [G] (Standard definition implied by "gradient magnitude").
*   Opacity Modulation: $ \alpha_{modulated} = f(\alpha_{base}, |\nabla f|_{encrypted}) $ [G] (Specific function not given in sources [S1]).

**Parameters:**
*   **Encryption Scheme:** Paillier Homomorphic Encryption [S1].
*   **Gradient Calculation:** Pre-calculated in plaintext before encryption [S1].

**Edge Cases and Pitfalls:**
*   **Visual Quality Limit:** The method does not reach the visual quality outcome of compositing using the Porter/Duff 'over' operator [S1].
*   **Multiplication Limitation:** The Paillier scheme cannot support alpha blending directly because it requires multiplication of encrypted numbers, which is not supported [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gradient_magnitude_opacity_modulation(volume_data, gradient_magnitudes, ray_origin, ray_direction, step_size, volume_bounds):
    """
    Renders volume using gradient-magnitude opacity modulation.
    Args:
        volume_data: 3D array of encrypted voxel intensities.
        gradient_magnitudes: 3D array of pre-computed encrypted gradient magnitudes.
        ray_origin: (x, y, z) starting point.
        ray_direction: (dx, dy, dz) normalized direction vector.
        step_size: float, distance between samples.
        volume_bounds: ((min_x, max_x), (min_y, max_y), (min_z, max_z))
    Returns:
        (r, g, b, a) final pixel color and opacity.
    """
    # All arithmetic on volume_data and gradient_magnitudes is performed
    # using homomorphic encryption operations [S1].
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0

    # Initialize ray position
    x, y, z = ray_origin
    dx, dy, dz = ray_direction

    # Calculate entry and exit t values for each slab to handle boundaries and signs correctly
    inv_dx, inv_dy, inv_dz = 1.0 / dx, 1.0 / dy, 1.0 / dz
    t_min = max((volume_bounds[0][0] - x) * inv_dx, (volume_bounds[0][1] - x) * inv_dx)
    t_min = max(t_min, (volume_bounds[1][0] - y) * inv_dy, (volume_bounds[1][1] - y) * inv_dy)
    t_min = max(t_min, (volume_bounds[2][0] - z) * inv_dz, (volume_bounds[2][1] - z) * inv_dz)

    t_max = min((volume_bounds[0][0] - x) * inv_dx, (volume_bounds[0][1] - x) * inv_dx)
    t_max = min(t_max, (volume_bounds[1][0] - y) * inv_dy, (volume_bounds[1][1] - y) * inv_dy)
    t_max = min(t_max, (volume_bounds[2][0] - z) * inv_dz, (volume_bounds[2][1] - z) * inv_dz)

    if t_min > t_max or t_max < 0:
        return [0.0, 0.0, 0.0], 0.0

    # March along the ray within bounds
    t = t_min
    while t <= t_max:
        # Use floor for correct indexing with negative coordinates, then clamp
        ix = max(0, min(int(math.floor(x)), volume_data.shape[0] - 1))
        iy = max(0, min(int(math.floor(y)), volume_data.shape[1] - 1))
        iz = max(0, min(int(math.floor(z)), volume_data.shape[2] - 1))

        val = volume_data[ix, iy, iz]
        grad_mag = gradient_magnitudes[ix, iy, iz]

        # Apply transfer function to get base color and alpha
        # [G] Standard transfer function lookup
        color = [val / 255.0, val / 255.0, val / 255.0]
        alpha = val / 255.0

        # Modulate opacity using gradient magnitude
        # [G] Specific modulation formula not given in sources.
        alpha_mod = alpha * (1.0 + grad_mag)
        alpha_mod = min(1.0, max(0.0, alpha_mod))

        # Front-to-back compositing
        weight = (1.0 - accumulated_opacity) * alpha_mod
        accumulated_color[0] += weight * color[0]
        accumulated_color[1] += weight * color[1]
        accumulated_color[2] += weight * color[2]
        accumulated_opacity += weight

        if accumulated_opacity >= 0.99:
            break

        t += step_size
        x = ray_origin[0] + t * dx
        y = ray_origin[1] + t * dy
        z = ray_origin[2] + t * dz

    return accumulated_color, accumulated_opacity
```

## Subtopics

### [Homomorphic-Encrypted Volume Rendering](15987-homomorphic-encrypted-volume-rendering.md)
Direct volume rendering performed entirely on encrypted volume data using homomorphic encryption, ensuring data and rendered image are uninterpretable to the rendering server. Gradient-Magnitude Opacity Modulation is a technique proposed within this context to improve visual quality.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method provides a "substantial visual quality improvement" over unmodulated encrypted rendering [S1]. However, it is limited by the computational constraints of homomorphic encryption, particularly the lack of multiplication support in the Paillier scheme [S1].
*   **Strengths:** Improves visual quality by preserving edge information via gradient magnitude modulation [S1].
*   **Limitations:** Cannot achieve the visual quality of standard Porter/Duff 'over' operator compositing due to the inability to multiply encrypted numbers in the Paillier scheme [S1]. Requires pre-calculation and encryption of gradient magnitudes, increasing preprocessing overhead [S1].
*   **When to use:** When visual quality is critical in encrypted volume rendering and the rendering infrastructure supports the necessary homomorphic operations for gradient-based modulation, but full alpha blending is not feasible [S1].
*   **When not to use:** When the highest possible visual quality (equivalent to standard compositing) is required, or when the encryption scheme does not support the necessary operations for gradient modulation [S1].

## Background
Gradient-Magnitude Opacity Modulation was proposed in the context of homomorphic-encrypted volume rendering to address the visual quality degradation caused by the limitations of homomorphic encryption schemes like Paillier [S1]. The Paillier scheme, while supporting addition and scalar multiplication, does not support the multiplication of encrypted numbers, which is necessary for standard alpha blending (Porter/Duff 'over' operator) [S1]. The technique was introduced as a way to leverage gradient information, which can be pre-calculated and encrypted, to modulate opacity and improve the perceived quality of the rendered volume [S1].

## Sources
[S1] Homomorphic-Encrypted Volume Rendering, https://arxiv.org/abs/2009.02122v2, fetched 2026-10-26

# Emission-Absorption Mapping

Also called: Color and opacity maps, Isosurface extraction via opacity map

## Overview
Emission-Absorption Mapping is a strategy for mapping scalar data field values $f(\mathbf{x})$ to model parameters (emission $q$ and absorption $\kappa$) in emission-absorption models, where no scattering is taken into account [S1, unofficial]. It addresses the problem of translating raw volumetric data into visual properties suitable for rendering by explicitly defining functions that determine how data intensity maps to light emission and absorption [S1, unofficial].

## How it works
**Inputs:** Scalar data field $f(\mathbf{x})$ defined on a grid; target isovalue $f_0$ (for isosurface extraction); thickness parameter $r$; light source positions and intensities [S1, unofficial].
**Outputs:** Opacity $\alpha(\mathbf{x})$ and Color $C(\mathbf{x})$ (RGB) for each sample point [S1, unofficial].

**Data Structures:**
*   **Scalar Field:** $f(\mathbf{x})$, representing the volumetric data values [S1, unofficial].
*   **Gradient Field:** $\nabla f(\mathbf{x})$, computed via finite differences [G].
*   **Color Map:** A function or lookup table mapping data values to RGB vectors [S1, unofficial].
*   **Opacity Map:** A function or lookup table mapping data values to scalar opacity $\alpha$ [S1, unofficial].

**Numbered Steps:**

1.  **Compute Local Gradient:** Calculate $\nabla f(\mathbf{x})$ at each sample point and normalize to obtain $\mathbf{N} = \frac{\nabla f(\mathbf{x})}{|\nabla f(\mathbf{x})|}$ [G]. The gradient estimates distance to isosurfaces and provides local surface normals for shading [S1, unofficial].
2.  **Determine Opacity:** Calculate $\alpha$ using standard mapping, isosurface extraction, or boundary emphasis [S1, unofficial].
3.  **Determine Color:** Calculate $C$ using standard RGB mapping, Upson-Keeler diffuse reflection, or Sabella's HSV mapping [S1, unofficial].
4.  **Render:** Pass $\alpha$ and $C$ to the volume rendering integrator [G].

**Formulas:**

*   **Standard Mapping:**
    The user defines two maps:
    $$ \text{OpacityMap: } f(\mathbf{x}) \mapsto \alpha $$
    $$ \text{ColorMap: } f(\mathbf{x}) \mapsto C_i, \quad i = \text{r}, \text{g}, \text{b} $$
    Usually, the same opacity $\alpha$ is used for all RGB frequencies [S1, unofficial]. High color value corresponds to a high emission coefficient $q$; high opacity corresponds to a high absorption coefficient $\kappa$ [S1, unofficial].

*   **Levoy's Isosurface Extraction (Thickness $r$ around $f_0$):**
    $$ \alpha = \alpha_0 \begin{cases} 1 & \text{if } |\nabla f(\mathbf{x})| = 0 \text{ and } f(\mathbf{x}) = f_0 \\ 1 - \frac{1}{r} \frac{|f_0 - f(\mathbf{x})|}{|\nabla f(\mathbf{x})|} & \text{if } |\nabla f(\mathbf{x})| > 0 \text{ and } \frac{|f_0 - f(\mathbf{x})|}{|\nabla f(\mathbf{x})|} < r \\ 0 & \text{otherwise} \end{cases} $$
    The term $\frac{|f_0 - f(\mathbf{x})|}{|\nabla f(\mathbf{x})|}$ is a first-order Taylor expansion estimate for the distance $|\mathbf{x}_0 - \mathbf{x}|$ to a point $\mathbf{x}_0$ where $f(\mathbf{x}_0) = f_0$ [S1, unofficial].

*   **Boundary Emphasis:**
    For datasets with regions of constant data value and discontinuous boundaries, scale the original opacities by a discrete approximation of the local gradient vector $|\nabla f(\mathbf{x})|$ to emphasize boundaries [S1, unofficial].

*   **Upson-Keeler Diffuse Reflection (Color):**
    $$ C = k_a I_a + k_d \sum_{\text{lights}} \mathbf{N} \cdot \mathbf{L}_j I_j $$
    Where:
    *   $\mathbf{N}$ is the normalized local gradient vector (local surface normal) [S1, unofficial].
    *   $\mathbf{L}_j$ is the direction from the current position to the $j$-th light source [S1, unofficial].
    *   $k_a, k_d$ are ambient and diffuse coefficients derived from the data value via a colormap [S1, unofficial].
    *   $I_a$ is global ambient intensity [S1, unofficial].
    *   $I_j$ is the intensity of the $j$-th light source [S1, unofficial].

*   **Sabella's HSV Mapping:**
    *   **V (Value/Brightness):** Obtained from ray-integration (standard volume rendering output) [S1, unofficial].
    *   **H (Hue):** Determined from the peak data value encountered along the ray [S1, unofficial].
    *   **S (Saturation):** Used for depth cueing, derived from the distance to the peak value or the center of gravity along the ray [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_opacity_levoy(f_val, grad_norm, f0, r, alpha0):
    """Computes opacity using Levoy's isosurface extraction formula."""
    if grad_norm == 0:
        if abs(f_val - f0) < 1e-9:
            return alpha0
        return 0.0
    dist_estimate = abs(f0 - f_val) / grad_norm
    if dist_estimate < r:
        return alpha0 * (1.0 - dist_estimate / r)
    return 0.0

def compute_color_upson_keeler(f_val, grad_vec, lights, ambient_intensity, colormap_lookup):
    """Computes color using Upson-Keeler diffuse reflection model."""
    norm = math.sqrt(grad_vec[0]**2 + grad_vec[1]**2 + grad_vec[2]**2)
    if norm == 0:
        N = (0.0, 0.0, 0.0)
    else:
        N = (grad_vec[0]/norm, grad_vec[1]/norm, grad_vec[2]/norm)
    k_a, k_d = colormap_lookup(f_val)
    color = (k_a * ambient_intensity, k_a * ambient_intensity, k_a * ambient_intensity)
    diffuse_sum = (0.0, 0.0, 0.0)
    for light in lights:
        L = light['direction']
        I_j = light['intensity']
        dot = N[0]*L[0] + N[1]*L[1] + N[2]*L[2]
        if dot > 0:
            diffuse_sum = (
                diffuse_sum[0] + dot * I_j,
                diffuse_sum[1] + dot * I_j,
                diffuse_sum[2] + dot * I_j
            )
    color = (
        color[0] + k_d * diffuse_sum[0],
        color[1] + k_d * diffuse_sum[1],
        color[2] + k_d * diffuse_sum[2]
    )
    return color
```

**Parameters:**
*   **Frequencies:** The visible spectrum is approximated by finitely many frequencies. Meyer suggests four frequencies for a balance of cost and accuracy, but the RGB model uses three frequencies ($\nu_i$ with $i = \text{red}, \text{green}, \text{blue}$) [S1, unofficial].
*   **Thickness $r$:** Controls the smoothness of the isosurface extraction transition region [S1, unofficial].
*   **$\alpha_0$:** Scaling factor for opacity in Levoy's formula [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Gradient Estimate:** The term $\frac{|f_0 - f(\mathbf{x})|}{|\nabla f(\mathbf{x})|}$ is an estimate for the distance to the isosurface [S1, unofficial].
*   **Self-Shadowing:** In the Upson-Keeler model, light source intensity $I_j$ is not attenuated by material between the light and the current location, disregarding self-shadowing effects [S1, unofficial].
*   **Flat Appearance:** Simple color maps tend to look quite flat and diffuse; gradient-based shading mitigates this [S1, unofficial].

## Subtopics

### Isosurface Extraction via Opacity Map
A specific application of emission-absorption mapping where opacity is concentrated around a specific data value $f_0$ to visualize a surface [S1, unofficial]. It differs from standard thresholding by using the local gradient vector to estimate distance to the isosurface, creating a transition region of constant thickness $r$ rather than a hard cutoff [S1, unofficial]. Choose when visualizing distinct structures in noisy or inhomogeneous data [S1, unofficial]. [Link](927-emission-absorption-model.md)

### Shading-Based Color Mapping
Uses gradient vectors to simulate lighting on volumetric data [S1, unofficial]. It differs from symbolic color mapping by providing geometric cues through diffuse reflection (Upson-Keeler) and can be generalized to specular reflection or depth cueing (e.g., Phong model) [S1, unofficial]. Choose when geometric cues and depth perception are desired [S1, unofficial]. [Link](927-emission-absorption-model.md)

### HSV Symbolic Mapping
Maps data properties to Hue, Saturation, and Value components rather than direct physical emission/absorption [S1, unofficial]. It differs from RGB mapping by allowing independent control of brightness (from ray integration) and color (from data properties) [S1, unofficial]. Choose for symbolic visualization or depth cueing [S1, unofficial]. [Link](927-emission-absorption-model.md)

## Operating characteristics
*   **Time Complexity:** The mapping step is $O(N)$ where $N$ is the number of voxels or samples [G].
*   **Memory Complexity:** $O(N)$ to store the scalar field and gradients [G].
*   **Strengths:** Flexible; allows user interaction via color/opacity maps; gradient-based shading improves depth perception; isosurface extraction handles noisy data better than hard thresholds [S1, unofficial].
*   **Limitations:** No physical scattering; self-shadowing is ignored in basic shading models; mapping is highly non-trivial and often requires manual tuning [S1, unofficial].
*   **When to use:** When visualizing scalar fields where emission and absorption are dominant, and geometric structure needs emphasis [S1, unofficial].
*   **When not to use:** When accurate light transport with scattering is required [G].

## Background
The method originates from early volume rendering research, notably by Levoy [25] and Upson and Keeler [41], as cited in [S1, unofficial]. It addresses the challenge of making scalar data visually interpretable by linking data values to optical properties [S1, unofficial].

## Sources
[S1] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)

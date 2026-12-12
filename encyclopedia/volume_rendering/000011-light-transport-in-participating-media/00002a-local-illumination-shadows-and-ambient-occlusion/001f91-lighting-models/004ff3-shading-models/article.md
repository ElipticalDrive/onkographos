# Shading models

Also called: Diffuse and Specular Shading for Volume Rendering

## Overview
Shading models for volume rendering enhance the perception of three-dimensional shape and surface orientation by calculating diffuse and specular illumination contributions based on scalar field values and their gradients [S1, unofficial]. This approach applies local lighting models to volume data, significantly improving feature visibility and depth cues compared to unshaded rendering [S1, unofficial].

## How it works
**Inputs:**
*   Scalar field volume data $V$.
*   Transfer function $TF(v)$ mapping data values to color [S1, unofficial].
*   Shading parameters: diffuse amount ($k_d$), specular amount ($k_s$), specular shininess ($\alpha$), shading opacity ($\alpha_{shade}$), shading range $[v_{min}, v_{max}]$, and minimum gradient magnitude threshold $g_{min}$ [S1, unofficial].
*   Light source direction $\mathbf{l}$ [G].

**Outputs:**
*   Shaded color contribution $C_{shade}$ for a ray segment or sample point [S1, unofficial].

**Data Structures:**
*   **Gradient Calculation:** The gradient $\mathbf{g}$ is computed using the derivative of the trilinear interpolation function used for data sampling [S1, unofficial].
    *   *Note:* The trilinear derivative is continuous within a cell but may be discontinuous across shared cell faces, potentially introducing gradient artifacts [S1, unofficial].

**Steps:**
1.  **Ray Intersection:** Determine the entry point $\mathbf{p}_{in}$ and exit point $\mathbf{p}_{out}$ of the ray through the current data region or voxel cell [S1, unofficial].
2.  **Sample Values:** Evaluate the scalar field values $v_{in} = V(\mathbf{p}_{in})$ and $v_{out} = V(\mathbf{p}_{out})$ [S1, unofficial].
3.  **Sample Gradients:** Compute the gradients $\mathbf{g}_{in}$ and $\mathbf{g}_{out}$ using the derivative of the trilinear interpolation function [S1, unofficial].
4.  **Range and Threshold Check:** Shading is applied if either the entry data value or exit data value are within the shading range $[v_{min}, v_{max}]$, AND if the entry gradient or exit gradient magnitudes are above the threshold $g_{min}$ [S1, unofficial]. If Condition A (range check) is false OR Condition B (gradient check) is false, no shading is applied for this segment [S1, unofficial].
5.  **Average Data Value:** Calculate the diffuse reflectivity base value $v_{shade}$ as the average of the entry and exit values:
    $$ v_{shade} = \frac{v_{in} + v_{out}}{2} $$
    [S1, unofficial]
6.  **Average Gradient:** Calculate the shading normal $\mathbf{n}$:
    *   If both $|\mathbf{g}_{in}| > g_{min}$ and $|\mathbf{g}_{out}| > g_{min}$:
        $$ \mathbf{g}_{avg} = \frac{\mathbf{g}_{in} + \mathbf{g}_{out}}{2} $$
    *   If only one gradient magnitude is within the threshold (e.g., $|\mathbf{g}_{in}| > g_{min}$ and $|\mathbf{g}_{out}| \le g_{min}$):
        $$ \mathbf{g}_{avg} = \mathbf{g}_{in} $$
    *   Normalize the resulting gradient to obtain the surface normal:
        $$ \mathbf{n} = \frac{\mathbf{g}_{avg}}{|\mathbf{g}_{avg}|} $$
    [S1, unofficial]
7.  **Diffuse Calculation:**
    *   Determine the diffuse color $C_{diff}$ from the transfer function evaluated at the average data value:
        $$ C_{diff} = TF(v_{shade}) $$
    [S1, unofficial]
    *   Compute the diffuse lighting factor $L_{diff}$:
        $$ L_{diff} = k_d \cdot \max(0, \mathbf{n} \cdot \mathbf{l}) $$
    [G]
8.  **Specular Calculation:**
    *   Specular reflection is assumed to be white ($C_{spec} = [1, 1, 1]$) [S1, unofficial].
    *   Compute the view direction $\mathbf{v}$ from the shading point to the camera [G].
    *   Compute the reflection vector $\mathbf{r}$:
        $$ \mathbf{r} = 2(\mathbf{n} \cdot \mathbf{l})\mathbf{n} - \mathbf{l} $$
    [G]
    *   Compute the specular intensity $I_{spec}$:
        $$ I_{spec} = k_s \cdot \max(0, \mathbf{r} \cdot \mathbf{v})^\alpha $$
    [G]
9.  **Combine Shading:**
    *   Calculate the total shaded color contribution $C_{shade}$:
        $$ C_{shade} = \alpha_{shade} \cdot (C_{diff} \cdot L_{diff} + C_{spec} \cdot I_{spec}) $$
    [S1, unofficial]
    *   This contribution is blended with the unshaded volume color during the ray casting accumulation step [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    l = length(v)
    if l == 0:
        return [0.0, 0.0, 0.0]
    return [v[0]/l, v[1]/l, v[2]/l]

def compute_shading(p_in, p_out, v_in, v_out, g_in, g_out, params, tf, light_dir, cam_pos):
    """
    Computes shading contribution for a ray segment.
    
    Args:
        p_in, p_out: Entry and exit points of the ray segment.
        v_in, v_out: Scalar field values at entry and exit.
        g_in, g_out: Gradient vectors at entry and exit.
        params: Dictionary containing k_d, k_s, alpha, alpha_shade, v_min, v_max, g_min.
        tf: Transfer function callable returning an RGB list.
        light_dir: Normalized light direction vector.
        cam_pos: Camera position vector.
        
    Returns:
        C_shade: RGB color contribution from shading.
    """
    # 1. Check shading range and gradient threshold
    in_range = params['v_min'] <= v_in <= params['v_max'] or params['v_min'] <= v_out <= params['v_max']
    grad_above = length(g_in) > params['g_min'] or length(g_out) > params['g_min']
    
    if not (in_range and grad_above):
        return [0.0, 0.0, 0.0]
    
    # 2. Average data value for diffuse reflectivity
    v_shade = (v_in + v_out) / 2.0
    
    # 3. Average gradient for normal
    if length(g_in) > params['g_min'] and length(g_out) > params['g_min']:
        g_avg = [(g_in[i] + g_out[i]) / 2.0 for i in range(3)]
    elif length(g_in) > params['g_min']:
        g_avg = g_in
    else:
        g_avg = g_out
        
    n = normalize(g_avg)
    
    # 4. Diffuse color from transfer function
    C_diff = tf(v_shade)
    
    # 5. Diffuse lighting
    L_diff = params['k_d'] * max(0.0, dot(n, light_dir))
    
    # 6. Specular lighting
    # Specular color is white
    C_spec = [1.0, 1.0, 1.0]
    
    # View direction (approximated using midpoint)
    p_shade = [(p_in[i] + p_out[i]) / 2.0 for i in range(3)]
    v_dir = normalize([cam_pos[i] - p_shade[i] for i in range(3)])
    
    # Reflection vector
    r = [2.0 * dot(n, light_dir) * n[i] - light_dir[i] for i in range(3)]
    
    # Specular intensity
    I_spec = params['k_s'] * max(0.0, dot(r, v_dir)) ** params['alpha']
    
    # 7. Combine
    C_shade = [params['alpha_shade'] * (C_diff[i] * L_diff + C_spec[i] * I_spec) for i in range(3)]
    
    return C_shade
```

## Subtopics

### [Frequency Domain Directional Shading](852-frequency-domain-directional-shading.md)
Frequency Domain Directional Shading implements directional diffuse reflection entirely in the frequency domain, avoiding spatial differentiation overhead. It leverages the property that spatial differentiation is equivalent to frequency multiplication, computing shading as a moment of the spectrum. Choose this method when computational efficiency in the frequency domain is prioritized over spatial gradient accuracy, or when dealing with data where spatial derivatives are noisy. See [Frequency Domain Directional Shading](852-frequency-domain-directional-shading.md).

### [Simplified Phong Lighting Model](885-simplified-phong-lighting-model.md)
The Simplified Phong Lighting Model calculates diffuse and specular contributions based on data values and gradients, modulating scalar field color with lighting intensity to provide 3D shape cues. It explicitly computes reflection vectors based on the data gradient, distinguishing it from methods using half-vectors like Blinn-Phong. Choose this method for standard surface-like appearance with explicit Phong specular highlights. See [Simplified Phong Lighting Model](885-simplified-phong-lighting-model.md).

### [Gradient-based Shading with Phase Functions](1020-gradient-based-shading-with-phase-functions.md)
This method adds an illumination term to the emissive term of the volume rendering integral to simulate single-scattering effects, deriving normals from the scalar field gradient and applying phase functions (e.g., Lambert, Henyey-Greenstein). It differs from simplified Phong models by modeling light scattering physics rather than just surface reflection. Choose this method when simulating volumetric scattering effects is required. See [Gradient-based Shading with Phase Functions](1020-gradient-based-shading-with-phase-functions.md).

### [Lambert Shading with Shadow Rays](1133-lambert-shading-with-shadow-rays.md)
Lambert Shading with Shadow Rays combines Lambertian diffuse reflectance with binary shadow occlusion to enhance surface shape and depth perception. It improves upon unshadowed rendering by detecting occlusion from light sources via shadow rays. Choose this method when shadowing is critical for depth perception but complex specular highlights are not needed. See [Lambert Shading with Shadow Rays](1133-lambert-shading-with-shadow-rays.md).

### [Volume Shading Model](2991-volume-shading-model.md)
A complex lighting model used in Cinematic Rendering (CR) that combines indirect diffuse, indirect specular, emissivity, transparency/refraction, and direct light contributions, including shadow blending and gamma correction. It accounts for lighting effects on other voxels and subsequent reflections, providing photo-realistic anatomy depiction. Choose this method for high-fidelity medical visualization where global lighting effects are necessary. See [Volume Shading Model](2991-volume-shading-model.md).

### [Colored Stochastic Shadow Mapping for Volume Rendering](9816-colored-stochastic-shadow-mapping-for-volume-rendering.md)
CSSM is a two-step technique for Direct Volume Rendering (DVR) that generates colored, translucent shadows using stochastic sampling. It adapts probabilistic photon traversal events to volumetric data, producing softer, colored shadows with less memory than Deep Shadow Maps. Choose this method when translucent shadows with color bleeding are required. See [Colored Stochastic Shadow Mapping for Volume Rendering](9816-colored-stochastic-shadow-mapping-for-volume-rendering.md).

### [Gradient-based shading](13956-gradient-based-shading.md)
Gradient-based shading is a local illumination technique for DVR that approximates surface lighting by estimating normals from the scalar field gradient and applying a Phong-like reflection model. It solves the "cloud-like" appearance of standard volume rendering by providing crisp depth cues. It is computationally efficient but limited to local surface properties, making it unsuitable for translucent media with significant subsurface scattering. Choose this method for efficient local shading of opaque or semi-opaque volumes. See [Gradient-based shading](13956-gradient-based-shading.md).

### [Volumetric Shading](14079-volumetric-shading.md)
Volumetric shading captures shadow information and global occlusion effects in translucent participating media by branching secondary rays towards the light source at each primary ray sample. It computes transmittance at runtime, reducing memory occupancy compared to pre-computed shadow maps while providing global ambient occlusion. Choose this method when global occlusion and shadows are needed for translucent media without the memory cost of shadow maps. See [Volumetric Shading](14079-volumetric-shading.md).

### [Shading Models (Albedo, Diffuse, Textureless)](19223-shading-models-albedo-diffuse-textureless.md)
This method defines three distinct shading primitives for volume rendering: albedo (direct color), diffuse (lighting with normals), and textureless (white diffuse). It is primarily used in optimization-based 3D reconstruction pipelines to provide varied visual feedback during training. Choose this method for training visualization in reconstruction pipelines. See [Shading Models (Albedo, Diffuse, Textureless)](19223-shading-models-albedo-diffuse-textureless.md).

### Fire Shading Model
The Fire Shading Model combines Lambertian diffuse lighting, ambient light, and rim lighting, modulated by a fire-colored palette driven by animated fBM noise [S2, unofficial]. It computes surface normals from distance fields, applies Lambertian diffuse and rim factors, and maps noise values to a fire palette for final color [S2, unofficial]. Choose this method for artistic rendering of fire or dynamic, noisy volumetric effects [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples along the ray, plus the cost of gradient computation at entry/exit points of regions [S1, unofficial].
*   **Strengths:** Improves 3D shape perception and establishes orientations [S1, unofficial].
*   **Limitations:** Relies on local gradients computed from the trilinear derivative, which may be discontinuous across shared cell faces [S1, unofficial].
*   **When to Use:** When enhancing the perception of structure and orientation in volume data is the primary goal [S1, unofficial].
*   **When Not to Use:** When physically accurate light transport or global illumination effects are required [G].

## Background
The method was implemented within a hierarchically accelerated ray casting volume renderer [S1, unofficial]. It was developed to address the lack of surface-like appearance cues in standard volume rendering [S1, unofficial]. The approach uses the derivative of the trilinear interpolation function for gradient calculation, leveraging the existing data structure for efficiency [S1, unofficial]. Comparisons with unshaded rendering demonstrated that shading helps considerably in bringing out features and establishing orientations [S1, unofficial].

## Sources
[S1] Hierarchically Accelerated Ray Casting for Volume Rendering with ..., https://tr.soe.ucsc.edu/sites/default/files/technical-reports/UCSC-CRL-95-31.pdf, fetched 2026-10-27 (unofficial)
[S2] OmerNYU/Kaboom_Diffusion, https://github.com/OmerNYU/Kaboom_Diffusion, fetched 2026-10-26 (unofficial)

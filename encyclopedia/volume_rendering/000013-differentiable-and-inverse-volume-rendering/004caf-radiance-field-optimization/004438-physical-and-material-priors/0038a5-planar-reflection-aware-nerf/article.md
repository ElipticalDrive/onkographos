# Planar Reflection-Aware NeRF
Also called: Planar reflection-aware novel view synthesis
## Overview
Planar Reflection-Aware NeRF is a neural rendering method that explicitly models planar reflectors (e.g., windows) to prevent the creation of false geometry along the primary ray [S1]. It solves the problem where standard NeRF variants interpret high-frequency planar reflections as erroneous scene structures, leading to duplicated and inaccurate scene representations [S1]. Unlike siblings that model specularities or refractive indices, this method casts explicit reflected rays to capture the source of reflections, ensuring clean, reflection-free primary views while reconstructing detailed reflected content [S1].
## How it works
**Inputs:** Multi-view image capture data; detected planar reflector parameters (e.g., window plane equations) [S1].
**Outputs:** Composed color $C_{comp}(\mathbf{r})$ for each camera ray $\mathbf{r}$; updated radiance field, attenuation field, and plane parameters [S1].

**Data Structures:**
1. **Radiance Field:** A neural network taking 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input, outputting volumetric density $\sigma$ and color $\mathbf{c}$ [S1].
2. **Attenuation Field:** A neural network taking 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input, outputting a scalar attenuation factor $A$ [S1].
3. **Plane Parameters:** For each detected planar reflector, a set of parameters defining the plane equation (e.g., normal $\mathbf{n}$ and distance $d_{plane}$) [S1].

**Numbered Steps:**
1. **Plane Detection:** Detect potential planar reflectors in the scene from the multi-view input [S1].
2. **Primary Ray Sampling:** For each camera ray $\mathbf{r} = (\mathbf{o}, \mathbf{d})$, sample $N$ 3D points $\mathbf{x}_i$ along the ray [S1]. Query the radiance field at each $\mathbf{x}_i$ with direction $\mathbf{d}$ to obtain density $\sigma_i$ and color $\mathbf{c}_i$ [S1].
3. **Primary Volume Rendering:** Compute the primary color $C(\mathbf{r})$ using standard volume rendering integration over the sampled points [S1].
4. **Intersection Check:** Check if the primary ray $\mathbf{r}$ intersects any detected planar reflector [S1]. If an intersection exists at point $\mathbf{x}$, proceed to step 5.
5. **Reflected Ray Generation:** Compute the reflected ray direction $\mathbf{d}'$ using the law of reflection:
    $$ \mathbf{d}' = \mathbf{d} - 2(\mathbf{d} \cdot \mathbf{n})\mathbf{n} $$
    where $\mathbf{n}$ is the normal of the intersecting plane at $\mathbf{x}$ [S1]. Define the reflected ray $\mathbf{r}' = (\mathbf{x}, \mathbf{d}')$ [S1].
6. **Reflected Ray Sampling:** Sample $N$ 3D points along $\mathbf{r}'$ [S1]. Query the *same* radiance field at each point with direction $\mathbf{d}'$ to obtain density and color [S1].
7. **Reflected Volume Rendering:** Compute the reflected color $C(\mathbf{r}')$ by volume rendering along $\mathbf{r}'$ [S1].
8. **Attenuation Query:** Query the attenuation field $A(\mathbf{r}')$ to model the Fresnel effect, account for HDR tonemapping, and absorb errors due to intensity clipping [S1].
9. **Color Composition:** Compute the final composed color:
    $$ C_{comp}(\mathbf{r}) = C(\mathbf{r}) + C(\mathbf{r}') \cdot A(\mathbf{r}') $$
    [S1].
10. **Loss Calculation:** Calculate the photometric loss $L_{photo}$ between $C_{comp}(\mathbf{r})$ and the ground truth image color [S1]. Calculate the gradient of the primary color $|\nabla C(\mathbf{r})|$ and the reflected color $|\nabla C(\mathbf{r}')|$ [S1]. Apply a sparse edge regularization loss $L_{edge}$ between these gradients to discourage false geometry [S1].
11. **Optimization:** Backpropagate the total loss ($L_{photo} + L_{edge}$) to update the radiance field, attenuation field, and plane parameters [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_planar_reflection_aware_nerf(ray_o, ray_d, planes, radiance_field, attenuation_field, num_samples=64):
    # Step 2: Sample primary ray uniformly along [0, 1]
    t = [i / (num_samples - 1) for i in range(num_samples)]
    points_primary = [ray_o + ti * ray_d for ti in t]
    dirs_primary = [ray_d] * num_samples
    
    # Query radiance field
    sigma_primary, color_primary = radiance_field(points_primary, dirs_primary)
    
    # Step 3: Standard volume rendering (alpha compositing)
    deltas = [t[i+1] - t[i] for i in range(num_samples - 1)]
    alpha = [1.0 - math.exp(-sigma_primary[i] * deltas[i]) for i in range(num_samples - 1)]
    transmittance = [1.0]
    for i in range(num_samples - 1):
        transmittance.append(transmittance[-1] * (1.0 - alpha[i]))
    weights = [alpha[i] * transmittance[i] for i in range(num_samples - 1)]
    C_primary = sum(w * c for w, c in zip(weights, color_primary[:-1]))
    
    # Step 4: Check for plane intersection
    intersection_point, plane_normal = find_intersection(ray_o, ray_d, planes)
    
    if intersection_point is not None:
        # Step 5: Compute reflected direction
        dot_product = sum(ray_d[i] * plane_normal[i] for i in range(3))
        ray_d_reflected = [ray_d[i] - 2 * dot_product * plane_normal[i] for i in range(3)]
        
        # Step 6: Sample reflected ray starting from intersection
        t_ref = [i / (num_samples - 1) for i in range(num_samples)]
        points_reflected = [intersection_point + ti * ray_d_reflected for ti in t_ref]
        dirs_reflected = [ray_d_reflected] * num_samples
        
        # Step 7: Render reflected color using same radiance field
        sigma_reflected, color_reflected = radiance_field(points_reflected, dirs_reflected)
        deltas_ref = [t_ref[i+1] - t_ref[i] for i in range(num_samples - 1)]
        alpha_ref = [1.0 - math.exp(-sigma_reflected[i] * deltas_ref[i]) for i in range(num_samples - 1)]
        transmittance_ref = [1.0]
        for i in range(num_samples - 1):
            transmittance_ref.append(transmittance_ref[-1] * (1.0 - alpha_ref[i]))
        weights_ref = [alpha_ref[i] * transmittance_ref[i] for i in range(num_samples - 1)]
        C_reflected = sum(w * c for w, c in zip(weights_ref, color_reflected[:-1]))
        
        # Step 8: Query attenuation field
        A = attenuation_field(intersection_point, ray_d_reflected)
        
        # Step 9: Compose color
        C_comp = C_primary + C_reflected * A
        
        # Step 10: Compute gradients for regularization
        grad_primary = compute_gradient(C_primary)
        grad_reflected = compute_gradient(C_reflected)
        L_edge = sparse_edge_loss(grad_primary, grad_reflected)
    else:
        C_comp = C_primary
        L_edge = 0.0
        
    return C_comp, L_edge

def find_intersection(ray_o, ray_d, planes):
    for plane in planes:
        n = plane['normal']
        d_plane = plane['distance']
        denom = sum(ray_d[i] * n[i] for i in range(3))
        if abs(denom) > 1e-6:
            t = (d_plane - sum(ray_o[i] * n[i] for i in range(3))) / denom
            if t > 0:
                return [ray_o[i] + t * ray_d[i] for i in range(3)], n
    return None, None

def compute_gradient(color):
    # Approximate gradient magnitude using finite differences across spatial dimensions
    return math.sqrt(sum(color[i]**2 for i in range(3)))

def sparse_edge_loss(grad_primary, grad_reflected):
    return (grad_primary - grad_reflected) ** 2
```

**Parameters:**
*   Number of samples per ray: Not given in the sources [S1].
*   Loss weights for $L_{photo}$ and $L_{edge}$: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The attenuation field is introduced to absorb errors due to intensity clipping [S1].
*   **Boundaries:** The method relies on accurate detection of planar reflectors [S1].

## Subtopics

### Refractive Index Tomography using Neural Fields
Models refraction through volumetric media with varying refractive indices [G]. Choose when dealing with transparent/translucent objects rather than reflective surfaces [4146-refractive-index-tomography-using-neural-fields.md].

### VDN-NeRF
Uses volume density networks for specific rendering tasks [G]. Choose for general volume rendering without explicit reflection modeling [7383-vdn-nerf.md].

### Inverse Rendering and Optical Properties
Reconstructs material properties and lighting [G]. Choose when detailed material decomposition is required beyond planar reflections [7914-inverse-rendering-and-optical-properties.md].

### Neural Radiative Transfer via Physics-Informed Optimization
Incorporates physical radiative transfer equations [G]. Choose for scenes with complex light transport beyond simple reflections [10842-neural-radiative-transfer-via-physics-informed-optimization.md].

### Neural Illumination Fields (NeIF)
Models illumination fields for relighting [G]. Choose when dynamic lighting changes are the primary goal [10930-neural-illumination-fields-neif.md].

### Multi-Sensor and Physical Priors
Uses multi-sensor data for reconstruction [G]. Choose when additional sensor data is available [11031-multi-sensor-and-physical-priors.md].

### Two-Renderer Reconstruction Pipeline
Uses separate renderers for different effects [G]. Choose when modular rendering pipelines are preferred [19456-two-renderer-reconstruction-pipeline.md].

## Operating characteristics
*   **Time Complexity:** Higher than standard NeRF due to the additional sampling and rendering along reflected rays [S1].
*   **Memory Complexity:** Requires storing parameters for the radiance field, attenuation field, and plane parameters [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Prevents false geometry from reflections; captures high-frequency reflections accurately [S1].
*   **Limitations:** Requires detection of planar reflectors; computationally more expensive due to reflected ray casting [S1].
*   **When to use:** Scenes with prominent planar reflectors (e.g., windows, mirrors) where standard NeRF fails [S1].
*   **When not to use:** Scenes without planar reflectors or where computational cost is prohibitive [S1].

## Background
The method was introduced in "Planar Reflection-Aware Neural Radiance Fields" [S1]. It addresses the limitation of existing NeRF variants that struggle with complex planar reflections, often interpreting them as erroneous scene geometries [S1]. The work builds on the idea of explicit ray casting for reflections, similar to RefNeRF but focused on planar surfaces [S1].

## Sources
[S1] Planar Reflection-Aware Neural Radiance Fields, https://doi.org/10.1145/3680528.3687560, fetched 2026-10-30

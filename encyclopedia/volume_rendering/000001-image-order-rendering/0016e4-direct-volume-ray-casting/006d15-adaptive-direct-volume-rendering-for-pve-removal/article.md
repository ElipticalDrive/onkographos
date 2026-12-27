# Adaptive Direct Volume Rendering for PVE Removal

Also called: Air-Fluid Transition Reconstruction, PVE Removal, Partial Volume Effect Removal via Adaptive Direct Volume Rendering

## Overview
This method removes partial volume artifacts (undesirable surfaces) at air-to-fluid transitions by combining iso-surface rendering with an intermediate direct volume rendering step [S1]. It distinguishes itself from standard direct volume ray casting by using an adaptive sample count based on the angle between the local surface normal and the view direction, and by employing linear interpolation between tri-cubically filtered points to increase transfer function sample density without expensive 3D data oversampling [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume dataset $V$, a pre-computed iso-surface mesh or hit points, camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), and a constant integer $k$ [S1].
*   **Output:** A 2D image with partial volume artifacts removed at air-fluid boundaries [S1].

**Data Structures:**
*   **Volume Data:** 3D scalar grid with tri-cubic interpolation support [S1].
*   **Surface Data:** List of iso-surface intersection points and their associated local normals $\mathbf{N}$ [S1].
*   **Transfer Function:** A parametric function $T(I, G)$ mapping intensity $I$ and gradient magnitude $G$ to color $\mathbf{c}$ and opacity $\alpha$, implemented implicitly within the shader to avoid texture lookups [S1].

**Parameters:**
*   $k$: A constant integer weighting the number of samples. Defined as $k \in \mathbb{Z}, k = \text{const}$ [S1]. Typical value: Not explicitly specified in sources [S1].
*   $\Delta t$: Step size along the ray, typically equal to the voxel size or a fraction thereof [G].

**Algorithm Steps:**

1.  **Iso-surface Detection:** Identify visible iso-surface intersections for the ray and refine hit points [S1].
2.  **Transition Probability Analysis:** For each hit point, search along the local normal $\mathbf{N}$ for high intensity values to determine an air-fluid transition probability $p$ [S1].
3.  **Adaptive Sampling Setup:** If $p > 0$ (indicating a potential fluid transition area), calculate the number of samples $s$ for the direct volume rendering step using the formula:
    $$
    s = \lfloor k \times (\mathbf{N} \cdot \mathbf{D}) \rfloor
    $$
    where $\mathbf{D}$ is the view direction vector [S1]. The dot product $\mathbf{N} \cdot \mathbf{D}$ represents the cosine of the angle between the normal and view direction [G]. The actual ray direction is not changed to avoid distortion [S1]. Clamp $s$ to a minimum of 1 to handle back-facing surfaces or negative dot products [G].
4.  **Direct Volume Rendering with Linear Interpolation:**
    *   Perform direct volume rendering for $s$ steps into the volume [S1].
    *   To increase the density of transfer function samples without oversampling the 3D data, use linear interpolation between two successive tri-cubically filtered points along the ray [S1].
    *   Compute the intensity $I$ and gradient magnitude $G$ at each sample position [S1].
    *   Apply the 2D parametric transfer function $T(I, G)$ [S1]. This TF suppresses high gradient samples and renders medium intensity values, specifically excluding contrast-enhanced high densities and large gradient values [S1].
    *   Integrate the samples along the ray using the standard volume rendering equation [G].
5.  **Termination and Fallback:**
    *   Terminate the ray after $s$ steps or when full opacity is reached [S1].
    *   If $s$ steps are traversed with no surface rendered, initiate a secondary isosurface search starting at the last sampling position [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_pve_removal_ray_cast(ray_origin, ray_direction, volume, hit_pos, normal, k, step_size):
    """
    Renders a single ray using adaptive direct volume rendering for PVE removal.
    
    Args:
        ray_origin: 3D vector, camera origin.
        ray_direction: 3D vector, normalized view direction D.
        volume: Volume data structure with tricubic access.
        hit_pos: 3D vector, iso-surface hit point.
        normal: 3D vector, local surface normal N.
        k: Integer constant for sample weighting.
        step_size: Float, distance between samples along the ray.
        
    Returns:
        color: 3D vector, final pixel color.
        opacity: float, final pixel opacity.
    """
    # 1. Calculate adaptive sample count
    dot_nd = dot(normalize(normal), normalize(ray_direction))
    s = max(1, floor(k * dot_nd))  # Clamp to 1 to handle back-facing or negative dot products [G]

    # 2. Initialize ray segment starting at the iso-surface hit point
    t = 0.0
    color_acc = (0.0, 0.0, 0.0)
    opacity_acc = 0.0
    last_pos = hit_pos

    # 3. Coarse sampling: s+1 positions along the ray segment
    coarse_vals = []
    for i in range(s + 1):
        pos = hit_pos + ray_direction * (t + i * step_size)
        coarse_vals.append(volume.tricubic_interpolate(pos))
        last_pos = pos

    # 4. Marching loop with linear interpolation for TF evaluation
    for i in range(s):
        # Linear interpolation between successive coarse points to increase TF density [S1]
        val_int = lerp(coarse_vals[i], coarse_vals[i+1], 0.5)

        # Compute gradient magnitude at the interpolated position [G]
        pos = hit_pos + ray_direction * (t + (i + 0.5) * step_size)
        grad_mag = compute_gradient_magnitude(pos, volume)

        # Apply 2D parametric TF implicitly in shader [S1]
        color, alpha = transfer_function_2d(val_int, grad_mag)

        # Front-to-back compositing (standard volume rendering equation) [G]
        color_acc = color_acc + (1.0 - opacity_acc) * color * alpha
        opacity_acc = opacity_acc + (1.0 - opacity_acc) * alpha

        if opacity_acc >= 1.0:
            break

    # 5. Fallback secondary search if no surface rendered after s steps [S1]
    if opacity_acc < 1.0:
        sec_hit = secondary_isosurface_search(last_pos, ray_direction, volume)
        if sec_hit:
            sec_color, sec_alpha = render_isosurface(sec_hit, ray_direction)
            color_acc = color_acc + (1.0 - opacity_acc) * sec_color * sec_alpha
            opacity_acc = opacity_acc + (1.0 - opacity_acc) * sec_alpha

    return color_acc, opacity_acc

def compute_gradient_magnitude(pos, volume):
    # Central difference approximation in voxel space [G]
    dx = volume.sample(pos + (1.0, 0.0, 0.0)) - volume.sample(pos - (1.0, 0.0, 0.0))
    dy = volume.sample(pos + (0.0, 1.0, 0.0)) - volume.sample(pos - (0.0, 1.0, 0.0))
    dz = volume.sample(pos + (0.0, 0.0, 1.0)) - volume.sample(pos - (0.0, 0.0, 1.0))
    return sqrt(dx*dx + dy*dy + dz*dz)

def transfer_function_2d(intensity, gradient_mag):
    # Suppresses high gradient samples and high densities [S1]
    if gradient_mag > 0.5 or intensity > 0.8:  # Thresholds [G]
        return (0.0, 0.0, 0.0), 0.0
    # Map medium intensity to color/opacity [G]
    alpha = intensity * 0.5
    color = (intensity, intensity * 0.8, intensity * 0.6)
    return color, alpha

def secondary_isosurface_search(start_pos, direction, volume):
    # Simple ray march for secondary hit [G]
    t = 0.0
    while t < 100.0:
        pos = start_pos + t * direction
        if volume.sample(pos) > 0.5:
            return pos
        t += 0.1
    return None

def render_isosurface(hit_pos, direction):
    # Standard iso-surface shading [G]
    return (0.8, 0.8, 0.8), 1.0
```

**Edge Cases and Pitfalls:**
*   **Normal Distortion:** High intensity values inside the dataset can distort normals along the three-material transition area (air/fluid/soft tissue) [S1]. This is partially corrected by the surface reconstruction step, making explicit gradient adjustment unnecessary [S1].
*   **Back-facing Surfaces:** The formula $s = \lfloor k \times (\mathbf{N} \cdot \mathbf{D}) \rfloor$ yields 0 or negative values if the normal points away from the viewer [G]. The implementation must clamp $s$ to a minimum of 1 to prevent zero-step loops [G].
*   **Precision:** The linear interpolation between tri-cubically filtered points reduces the need for additional tricubical interpolations, which helps maintain performance but relies on the accuracy of the initial tri-cubic sampling [S1].

## Operating characteristics
*   **Time Complexity:** The adaptive sampling adjusts $s$ based on $\mathbf{N} \cdot \mathbf{D}$; higher dot products (head-on views) yield more samples, while grazing angles yield fewer [S1]. The primary computational cost is tri-cubic interpolation and 2D TF evaluation, but linear interpolation reduces the total sample count compared to full 3D oversampling [S1].
*   **Memory Complexity:** Low; requires no additional memory for pre-integrated TF tables, unlike comparable alternatives [S1].
*   **Performance:** Experiments maintained an average framerate of more than 30 fps at a screen resolution of 512×512 pixels [S1].
*   **Strengths:** Effective removal of partial volume artifacts at air-fluid boundaries. Real-time capable. No extra memory for TF tables.
*   **Limitations:** Relies on accurate iso-surface detection and normal estimation. Distorted normals in three-material transitions can affect results, though the method is partially robust to this [S1].
*   **When to Use:** Virtual colonoscopy and other medical imaging applications where air-fluid transitions are common and partial volume artifacts are problematic [S1].
*   **When Not to Use:** Scenes without distinct air-fluid boundaries or where high-frequency surface details are not critical [G].

## Background
This method was proposed for virtual colonoscopy to remove partial volume artifacts at air-fluid transitions [S1]. It addresses the specific problem of partial volume effects, which can lead to undesirable surfaces in the rendered image [S1]. The approach combines iso-surface rendering with direct volume rendering, leveraging a 2D transfer function and adaptive sampling to reconstruct thin surface layers robustly [S1].

## Sources
[S1] Real-time Surface Analysis and Tagged Material Cleansing for Virtual Colonoscopy, https://doi.org/10.2312/vg/vg10/029-036, fetched 2026-10-30

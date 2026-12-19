# Stylization and Non-Photorealistic Rendering Styles


## Overview
This family encompasses techniques that apply non-photorealistic rendering (NPR) to volumetric data to enhance the perception of internal structure, shape, orientation, and depth [G]. Unlike standard direct volume rendering (DVR), it decouples illumination from physical light transport, using mathematical functions of view direction, light direction, and local volumetric properties to modulate color and opacity [G]. It distinguishes itself from surface-based NPR by determining features through the analysis of continuous local volumetric properties rather than explicit mesh extraction [G]. It sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) and [Volume Painting](19398-volume-painting.md) by providing a general framework for stylized lighting and feature abstraction [G].

## Shared principles
The family shares the goal of enhancing volume visualization through stylized lighting and feature abstraction [G]. All methods operate on fragment-level data, typically utilizing the volume sample gradient as a proxy for surface normal orientation [G]. They decouple illumination from the physical light transport equation, instead using mathematical functions of the view direction, light direction, and scalar field properties to modulate color [G]. Common inputs include the normalized gradient $\nabla f_n$, light vectors $L$, and base colors derived from transfer functions [G]. The output is a final color $c$ that combines ambient/gaseous components with directed illumination effects [G].

The framework utilizes four types of properties for enhancement:
1. Volume sample location and value [G].
2. Local volumetric properties, such as gradient and minimal change direction [G].
3. View direction [G].
4. Light information [G].

Volumetric illustration differs from surface-based NPR in several important ways [G]. In surface NPR, surfaces (features) are well-defined, whereas with volumes, feature areas within the volume must be determined through analysis of local volumetric properties because volumetric features vary continuously throughout three-dimensional space [G].

## Subtopics

### [Stylization and Pattern Generation](7612-stylization-and-pattern-generation.md)
Stylization and Pattern Generation is a family of Non-Photorealistic Rendering (NPR) techniques for volume visualization [G]. It solves the problem of conveying complex 3D structure, curvature, and spatial relationships in continuous volumetric data, which lacks the well-defined surfaces of polygonal meshes [G]. Unlike siblings like [Stipple Volume Rendering](6321-stipple-volume-rendering.md) which uses point primitives, or [Example-Based Volume Illustration](6614-example-based-volume-illustration.md) which uses texture stamps, this family encompasses methods that generate explicit geometric lines, procedural patterns, or empirical media appearances to simulate artistic styles like engraving, stippling, or watercolor [G].

### [Illustrative and Non-Photorealistic Rendering Styles](19663-illustrative-and-non-photorealistic-rendering-styles.md)
This family applies non-photorealistic rendering (NPR) techniques to volumetric data to enhance the perception of internal structure, shape, orientation, and depth [G]. Unlike standard direct volume rendering (DVR), it decouples illumination from physical light transport, using mathematical functions of view direction, light direction, and local volumetric properties to modulate color and opacity [G]. It distinguishes itself from surface-based NPR by determining features through the analysis of continuous local volumetric properties rather than explicit mesh extraction [G]. It sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) and [Volume Painting](19398-volume-painting.md) by providing a general framework for stylized lighting and feature abstraction [G].

### [CartoonVolumeStyle](22173-cartoonvolumestyle.md)
CartoonVolumeStyle is a non-photorealistic volume rendering technique that produces a cel-shaded appearance by mapping surface normal orientations to a discrete set of flat colors. It solves the problem of visualizing volumetric structure without the smooth gradients of photorealistic rendering, instead using distinct color bands to emphasize shape and boundaries. It differs from [Boundary Enhancement Volume Style](10863-boundary-enhancement-volume-style.md) by relying on normal-view angle quantization rather than gradient magnitude, and from [Stylization and Pattern Generation](7612-stylization-and-pattern-generation.md) by using a fixed HSV-based interpolation scheme for its color palette.

**Inputs and Outputs:**
*   **Input:** A volume dataset and its associated surface normals.
*   **Output:** A 2D image where each pixel is assigned one of $N$ discrete colors based on the angle between the local surface normal and the view direction.

**Data Structures:**
*   **Surface Normals:** A 3D texture (`X3DTexture3DNode`) with at least 3 components (RGB representing X, Y, Z).
*   **Colors:** `SFColorRGBA` fields for `parallelColor` and `orthogonalColor`.
*   **Parameters:** `colorSteps` (integer), `parallelColor`, `orthogonalColor`, `surfaceNormals`.

**Parameters:**
*   `parallelColor`: Default `(0, 0, 0, 1)`. Color for surface normals orthogonal to the viewer (surface plane parallel to view direction).
*   `orthogonalColor`: Default `(1, 1, 1, 1)`. Color for surface normals parallel to the viewer (surface plane orthogonal to view direction).
*   `colorSteps`: Default `4`, range `[1, 64]`. Number of distinct colors taken from interpolated colors.
*   `surfaceNormals`: Default `NULL`. If missing or mismatched, the implementation interpolates, averages, or generates normals algorithmically.

**Algorithm:**
1.  Determine the angle $\theta$ of the surface normal relative to the view position.
2.  Do not render surfaces further than orthogonal to the viewpoint (back-facing); they have no color calculated.
3.  Divide the range $\pi/2$ by `colorSteps` to determine range sizes.
4.  For ranges other than the two ends, find the midpoint angle and determine the interpolated color at that point.
5.  Interpolate colors between `parallelColor` and `orthogonalColor` in HSV colour space for RGB components, and linearly for alpha.
6.  If `colorSteps` is 1, only `orthogonalColor` is used.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cartoon_volume_style(surface_normals, view_direction, parallel_color, orthogonal_color, color_steps):
    """
    Renders a volume using the CartoonVolumeStyle method.
    
    Args:
        surface_normals: Flat list of 3D vectors (Nx, Ny, Nz) matching volume dimensions.
        view_direction: 3D vector (normalized) pointing from surface to camera.
        parallel_color: Tuple (R, G, B, A) for normals orthogonal to viewer.
        orthogonal_color: Tuple (R, G, B, A) for normals parallel to viewer.
        color_steps: Integer number of color bands.
        
    Returns:
        List of final colors for each voxel.
    """
    # Precompute HSV for colors
    p_hsv = rgb_to_hsv(parallel_color)
    o_hsv = rgb_to_hsv(orthogonal_color)
    
    # Determine color bands
    if color_steps == 1:
        bands = []
    else:
        delta_theta = (math.pi / 2) / color_steps
        bands = []
        
        # First band: orthogonalColor
        bands.append({'range': (0, delta_theta), 'color': orthogonal_color})
        
        # Intermediate bands
        for i in range(1, color_steps - 1):
            mid_theta = i * delta_theta + delta_theta / 2
            t = (2 * mid_theta) / math.pi
            
            # Interpolate HSV for RGB, linearly for alpha
            h = o_hsv[0] + t * (p_hsv[0] - o_hsv[0])
            s = o_hsv[1] + t * (p_hsv[1] - o_hsv[1])
            v = o_hsv[2] + t * (p_hsv[2] - o_hsv[2])
            a = orthogonal_color[3] + t * (parallel_color[3] - orthogonal_color[3])
            
            bands.append({'range': (i * delta_theta, (i + 1) * delta_theta), 
                          'color': hsv_to_rgb((h, s, v, a))})
                          
        # Last band: parallelColor
        bands.append({'range': ((color_steps - 1) * delta_theta, math.pi / 2), 
                      'color': parallel_color})
                      
    # Render
    image = []
    for voxel in surface_normals:
        n = normalize(voxel)
        cos_theta = dot(n, view_direction)
        
        # Back-face culling: do not render surfaces further than orthogonal to viewpoint
        if cos_theta <= 0:
            continue
            
        theta = math.acos(cos_theta)
        
        if color_steps == 1:
            color = orthogonal_color
        else:
            delta_theta = (math.pi / 2) / color_steps
            band_index = int(theta / delta_theta)
            if band_index >= color_steps:
                band_index = color_steps - 1
            color = bands[band_index]['color']
        image.append(color)
        
    return image

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def rgb_to_hsv(color):
    r, g, b, a = color
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    diff = max_c - min_c
    if diff == 0:
        h = 0
    elif max_c == r:
        h = 60 * (((g - b) / diff) % 6)
    elif max_c == g:
        h = 60 * (((b - r) / diff) + 2)
    else:
        h = 60 * (((r - g) / diff) + 4)
    s = 0 if max_c == 0 else diff / max_c
    v = max_c
    return (h, s, v, a)

def hsv_to_rgb(hsv):
    h, s, v, a = hsv
    c = v * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = v - c
    if 0 <= h < 60:
        r, g, b = c, x, 0
    elif 60 <= h < 120:
        r, g, b = x, c, 0
    elif 120 <= h < 180:
        r, g, b = 0, c, x
    elif 180 <= h < 240:
        r, g, b = 0, x, c
    elif 240 <= h < 300:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x
    return (r + m, g + m, b + m, a)
```

**Edge Cases and Pitfalls:**
*   **Back-facing surfaces:** Surfaces with $\theta > \pi/2$ are completely invisible and receive no color calculation.
*   **Normal Accuracy:** If `surfaceNormals` is not provided, the implementation interpolates, averages, or generates normals algorithmically.
*   **ColorSteps=1:** Results in a single-color rendering using `orthogonalColor`.

#### Illustrative Shading Techniques
##### step
- [S1, unofficial] Apply tone selection based on the distance between the camera and the object.
- [S1, unofficial] Apply saturation adaptation based on the distance from the ray intersection point to the external contour of the object.
- [S1, unofficial] Include silhouettes for neurons that are close to the camera.
- [S1, unofficial] Highlight bifurcations in dendrites and connection points between dendrites and somas.

#### Transition Parameterization
##### formula
- [S2] Stage transitions: $T_S = 1$ (Silhouettes). $T_C = \text{clamp}_{[0,1]}(\Gamma)$. $T_{SC} = \text{clamp}_{[0,1]}(\Gamma-1)$ (Suggestive Contours). $T_H = \text{clamp}_{[0,1]}(\Gamma-2)$ (Hatching). $T_P = \text{clamp}_{[0,1]}(\Gamma-3)$ (Phong).
- [S2] Contour width $a$: $a = \text{width} \cdot T_{S,C}$. Width is predefined (0.006) controlling max contour width as fraction of bounding sphere [S2].
- [S2] Suggestive Contour parameters: $t_d = (1 - T_{SC}) \cdot t_{d,\min} + t_{d,\min}$. $\theta_{c} = \pi/2 - (\pi/2 - \theta_{c,\min}) \cdot T_{SC}$. $t_{d,\min}$ and $\theta_{c,\min}$ are predefined minimal thresholds.
- [S2] Hatching threshold: $\theta_{c} = \frac{1}{2} \pi \cdot (1 - T_H)$.
- [S2] Phong Shading Opacity $O_p$: $\theta_{c}(T_P) = \frac{1}{2} \pi \cdot (1 - T_P)$. $w_a(T_P) = \text{clamp}_{[0,1]} \left( \frac{\arccos(-\langle n,v \rangle) - \theta_{c}(T_P)}{\frac{1}{2} \pi - \theta_{c}(T_P)} \right)$. $w_k(T_P) = -\langle k,v \rangle(1 - T_P) - T_P$. $O_p = \text{clamp}_{[0,1]}(w_a(T_P) \cdot w_k(T_P))$.
- [S2] Final Phong Opacity $O_{pm}$: For $\Gamma > 4$, $T_{S,C,SC,H,P} = 1 - \text{clamp}_{[0,1]}(\Gamma-4)$. $O_{pm} = T_P \cdot O_p + (1 - T_P)$.

##### parameter
- [S2] Gamma $\Gamma$: User parameter $\Gamma \in [0,5]$ defining transition level.

## Background
The family originates from the need to improve the interpretability of complex volumetric data, particularly in biomedical visualization, by leveraging artistic conventions [S1, unofficial][S2]. Early work focused on specific domains, such as neural cell morphology, introducing ad-hoc ray-casting methods to apply illustrative strategies like tone selection and silhouette inclusion [S1, unofficial]. Later developments, such as Sline, introduced seamless parameterization to transition between multiple shading stages (silhouettes, contours, hatching, Phong) within a single interactive framework [S2]. These methods are primarily used in scientific visualization and medical imaging to highlight structural features like bifurcations, boundaries, and internal organs [S1, unofficial][S2].

## Sources
[S1] Non-Photorealistic Rendering of Neural Cells from their Morphological Description, https://zenodo.org/records/5505327, fetched 2026-10-26 (unofficial)
[S2] Sline: Seamless Line Illustration for Interactive Biomedical Visualization, https://doi.org/10.2312/vcbm.20161281, fetched 2026-10-29

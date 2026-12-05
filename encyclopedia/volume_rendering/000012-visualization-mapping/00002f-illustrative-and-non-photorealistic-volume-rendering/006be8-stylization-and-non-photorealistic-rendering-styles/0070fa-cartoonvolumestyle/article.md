# CartoonVolumeStyle

## Overview
CartoonVolumeStyle is a non-photorealistic volume rendering technique that produces a cel-shaded appearance by mapping surface normal orientations to a discrete set of flat colors [S1, unofficial]. It solves the problem of visualizing volumetric structure without the smooth gradients of photorealistic rendering, instead using distinct color bands to emphasize shape and boundaries [S1, unofficial]. It differs from [BoundaryEnhancementVolumeStyle](52-boundary-enhancement-volume-style.md) by relying on normal-view angle quantization rather than gradient magnitude, and from [Stylization and Pattern Generation](7612-stylization-and-pattern-generation.md) by using a fixed HSV-based interpolation scheme for its color palette [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset and its associated surface normals.
*   **Output:** A 2D image where each pixel is assigned one of $N$ discrete colors based on the angle between the local surface normal and the view direction [S1, unofficial].

**Data Structures:**
*   **Surface Normals:** A 3D texture (`X3DTexture3DNode`) with at least 3 components (RGB representing X, Y, Z) [S1, unofficial].
*   **Colors:** `SFColorRGBA` fields for `parallelColor` and `orthogonalColor` [S1, unofficial].
*   **Parameters:** `colorSteps` (integer), `parallelColor`, `orthogonalColor`, `surfaceNormals` [S1, unofficial].

**Parameters:**
*   `parallelColor`: Default `(0, 0, 0, 1)`. Color for surface normals orthogonal to the viewer (surface plane parallel to view direction) [S1, unofficial].
*   `orthogonalColor`: Default `(1, 1, 1, 1)`. Color for surface normals parallel to the viewer (surface plane orthogonal to view direction) [S1, unofficial].
*   `colorSteps`: Default `4`, range `[1, 64]`. Number of distinct colors taken from interpolated colors [S1, unofficial].
*   `surfaceNormals`: Default `NULL`. If missing or mismatched, the implementation interpolates, averages, or generates normals algorithmically [S1, unofficial].

**Algorithm:**
1.  Determine the angle $\theta$ of the surface normal relative to the view position [S1, unofficial].
2.  Do not render surfaces further than orthogonal to the viewpoint (back-facing); they have no color calculated [S1, unofficial].
3.  Divide the range $\pi/2$ by `colorSteps` to determine range sizes [S1, unofficial].
4.  For ranges other than the two ends, find the midpoint angle and determine the interpolated color at that point [S1, unofficial].
5.  Interpolate colors between `parallelColor` and `orthogonalColor` in HSV colour space for RGB components, and linearly for alpha [S1, unofficial].
6.  If `colorSteps` is 1, only `orthogonalColor` is used [S1, unofficial].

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
        final_color = orthogonal_color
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
        
        # Find band
        color = orthogonal_color
        for band in bands:
            if band['range'][0] <= theta < band['range'][1]:
                color = band['color']
                break
            if theta == math.pi / 2:
                color = parallel_color
                break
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
*   **Back-facing surfaces:** Surfaces with $\theta > \pi/2$ are completely invisible and receive no color calculation [S1, unofficial].
*   **Normal Accuracy:** If `surfaceNormals` is not provided, the implementation interpolates, averages, or generates normals algorithmically [S1, unofficial].
*   **ColorSteps=1:** Results in a single-color rendering using `orthogonalColor` [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
CartoonVolumeStyle is defined in the X3D standard specification for volume rendering styles [S1, unofficial]. It was developed as part of the X3D amendment for medical image volume rendering, segmentation, and registration [S1, unofficial]. The style is part of the X3D Volume Rendering API, providing a standardized way to apply cel-shading effects to volumetric data [S1, unofficial].

## Sources
[S1] DTIC ADA469447: Development of an Amendment to X3D to Create a Standard Specification of Medical Image Volume Rendering, Segmentation, and Registration, https://archive.org/details/DTIC_ADA469447, fetched 2026-10-26 (unofficial)

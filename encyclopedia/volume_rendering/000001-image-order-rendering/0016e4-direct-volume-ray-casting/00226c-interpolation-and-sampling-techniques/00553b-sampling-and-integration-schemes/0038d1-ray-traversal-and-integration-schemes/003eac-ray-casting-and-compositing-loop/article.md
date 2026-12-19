# Ray Casting and Compositing Loop

Also called: Basic Ray Casting, Ray Casting Volume Rendering, Ray Casting with Compositing, Standard Ray Casting Loop

## Overview
Ray casting and compositing is a core direct volume rendering technique where parallel or perspective rays traverse a volume, sampling scalar values at intervals and accumulating color and opacity via front-to-back or back-to-front integration to mimic light attenuation [S1, unofficial]. Unlike [IsoSurface Ray Marching](2788-ray-marching-and-discretization.md) which detects zero crossings and computes normals, this method uses direct scalar-to-color mapping without explicit surface extraction [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D scalar volume texture (`u_Volume3DSampler`, `sampler3D`) [S2, unofficial].
*   **Input:** Camera position (`u_cameraPosition`, `vec3`) [S2, unofficial].
*   **Input:** Step size (`u_stepSize`, `vec3`) [S2, unofficial].
*   **Input:** Texture coordinates for the screen quad (`oTexCoords`, `smooth in vec3`) [S2, unofficial].
*   **Input:** Volume bounds (`texMin`, `vec3` and `texMax`, `vec3`) [G].
*   **Output:** Final fragment color and opacity (`FragColor`, `vec4`) [S2, unofficial].

**Data Structures**
*   `FragColor`: A `vec4` accumulator storing the current composite color (RGB) and opacity (A). Initialized to `(0.0, 0.0, 0.0, 0.0)` for front-to-back compositing [S2, unofficial].
*   `dataPosition`: A `vec3` representing the current sampling position in texture coordinate space [S2, unofficial].
*   `geometryDirection`: A `vec3` representing the normalized ray direction in texture coordinate space [S2, unofficial].
*   `directionStep`: A `vec3` representing the displacement vector per sample step [S2, unofficial].

**Parameters**
*   `MAX_SAMPLES`: Integer constant defining the maximum number of ray march steps per ray. Typical value: 300 [S2, unofficial].
*   `Early Ray Termination Threshold`: Float threshold for opacity. Typical value: 0.99 [S3, unofficial].

**Algorithm Steps**
1.  **Ray Initialization**:
    *   Calculate the ray direction in texture space by subtracting 0.5 from `oTexCoords`, subtracting the camera position, and normalizing:
        $$ \text{geometryDirection} = \text{normalize}(\text{oTexCoords} - 0.5 - \text{u\_cameraPosition}) $$
        [S2, unofficial]
    *   Calculate the step vector by multiplying the direction by the uniform step size:
        $$ \text{directionStep} = \text{geometryDirection} \times \text{u\_stepSize} $$
        [S2, unofficial]
    *   Initialize the current position `dataPosition` to the interpolated 3D texture coordinates `oTexCoords` [S2, unofficial].

2.  **Ray Traversal Loop**:
    *   Iterate `i` from 0 to `MAX_SAMPLES` [S2, unofficial].
    *   **Boundary Check**: Determine if the current `dataPosition` has exited the volume bounds `[texMin, texMax]` using the sign-dot product method:
        $$ \text{if } \text{dot}(\text{sign}(\text{dataPosition} - \text{texMin}), \text{sign}(\text{texMax} - \text{dataPosition})) < 3.0 \text{: break} $$
        [S2, unofficial]
    *   **Sampling**: Sample the scalar value from the volume texture at `dataPosition`:
        $$ f_{\text{sample}} = \text{texture}(u\_Volume3DSampler, \text{dataPosition}) $$
        [S2, unofficial]
    *   **Transfer Function (Implicit)**: The scalar `f_sample` is mapped to color and opacity. In the basic loop described in [S2, unofficial], the scalar itself is treated as the color contribution:
        $$ \text{sample\_color} = \text{vec3}(f_{\text{sample}}) $$
        [S2, unofficial]
    *   **Compositing (Front-to-Back)**:
        *   Calculate the contribution of the current sample:
            $$ \alpha_{\text{prev}} = f_{\text{sample}} - (f_{\text{sample}} \times \text{FragColor}.a) $$
            [S2, unofficial]
        *   Update the accumulated color:
            $$ \text{FragColor}.rgb = \alpha_{\text{prev}} \times \text{sample\_color} + \text{FragColor}.rgb $$
            [S2, unofficial]
        *   Update the accumulated opacity:
            $$ \text{FragColor}.a = \text{FragColor}.a + \alpha_{\text{prev}} $$
            [S2, unofficial]
    *   **Early Ray Termination (ERT)**: If the accumulated opacity exceeds the threshold (0.99), break the loop [S3, unofficial].
    *   **Advance Position**:
        $$ \text{dataPosition} = \text{dataPosition} + \text{directionStep} $$
        [S2, unofficial]

3.  **Output**: Write `FragColor` to the framebuffer [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Boundary Intersection**: For methods using implicit functions like MLS (Moving Least Squares), intersection points with the volume boundary are critical because the approximation is ill-defined away from data points [S3, unofficial].
*   **Non-Convex Volumes**: Standard ray casting with simple boundary checks may fail for non-convex volumes if the ray enters and exits multiple times. Advanced variants use interval-based traversal [S3, unofficial].
*   **Precision**: Floating-point precision in texture coordinate calculations can lead to jitter or gaps if step sizes are not aligned with the voxel grid [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_casting_loop(oTexCoords, u_cameraPosition, u_stepSize, u_Volume3DSampler, texMin, texMax, MAX_SAMPLES=300, ERT_THRESHOLD=0.99):
    """
    Renders a single pixel using front-to-back ray casting.
    
    Args:
        oTexCoords: vec3, texture coordinates for the current pixel.
        u_cameraPosition: vec3, camera position in texture space.
        u_stepSize: vec3, step size per sample.
        u_Volume3DSampler: sampler3D, the volume texture.
        texMin: vec3, minimum volume bounds.
        texMax: vec3, maximum volume bounds.
        MAX_SAMPLES: int, maximum steps per ray.
        ERT_THRESHOLD: float, opacity threshold for early termination.
        
    Returns:
        vec4, the final composited color and opacity.
    """
    
    # 1. Initialize Ray
    geometry_direction = normalize(oTexCoords - 0.5 - u_cameraPosition)
    direction_step = geometry_direction * u_stepSize
    data_position = oTexCoords
    frag_color = vec4(0.0, 0.0, 0.0, 0.0)
    
    # 2. Traverse Ray
    for i in range(MAX_SAMPLES):
        # Boundary Check: Exit if outside bounds [texMin, texMax]
        if dot(sign(data_position - texMin), sign(texMax - data_position)) < 3.0:
            break
            
        # Sample Volume
        f_sample = texture(u_Volume3DSampler, data_position).r
        
        # Transfer Function (Implicit)
        sample_color = vec3(f_sample)
        
        # Compositing (Front-to-Back)
        prev_alpha = f_sample - (f_sample * frag_color.a)
        frag_color.rgb = prev_alpha * sample_color + frag_color.rgb
        frag_color.a = frag_color.a + prev_alpha
        
        # Early Ray Termination
        if frag_color.a > ERT_THRESHOLD:
            break
            
        # Advance Position
        data_position = data_position + direction_step
        
    return frag_color
```

## Subtopics

### [Wavelet-Assisted Volume Ray Casting](10893-wavelet-assisted-volume-ray-casting.md)
Uses wavelet coefficients to determine adaptive sampling distances, skipping low-frequency regions to accelerate rendering.

### [Accumulative Rendering](14504-accumulative-rendering.md)
Designed for incremental data acquisition, combining previous output with new slices to avoid reprocessing the entire volume.

### [Template-based Ray-Casting](14511-template-based-ray-casting.md)
Casts rays from a base plane to ensure consistent voxel access patterns and eliminate rounding errors, using pre-computed ray templates.

### [Resampling Point Shading](14923-resampling-point-shading.md)
Improves shading accuracy by applying lighting models at resampling points using interpolated normals, avoiding Mach band artifacts.

### [Depth Compositing Speculated Intersections](21035-depth-compositing-speculated-intersections.md)
Handles multiple potential intersections per ray during speculative traversal, selecting the closest valid hit.

### Multi-Cast / Super-Sampling Ray Casting
Instead of sampling one ray per pixel, this variant samples 4 rays per pixel to improve image quality by reducing aliasing. The results are averaged. This produces better image quality but takes four times longer to render [S4, unofficial].

### GPU-based VF-Ray
A hardware-based ray casting algorithm for tetrahedral meshes implemented on GPU using CUDA. It restructures the original VF-Ray data structures to improve performance and memory usage, using only half the memory of the software version and 77% to 90% less memory than other hardware-based algorithms, allowing rendering of larger datasets [S5].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Interactive rates are achievable on modern GPUs due to parallelization across pixels [S1, unofficial].
*   **Strengths:** Simple to implement, hardware-friendly, supports direct visualization of internal structures without surface extraction [S2, unofficial].
*   **Limitations:** Early ray termination helps but is ineffective for transparent volumes [S3, unofficial].
*   **When to Use:** General-purpose volume visualization, medical imaging, real-time exploration [S5].
*   **When Not to Use:** When high-fidelity surface extraction is required (use [IsoSurface Ray Marching](2788-ray-marching-and-discretization.md)), or when global illumination effects like shadows and scattering are critical (use [Monte Carlo Path Tracing](4980-monte-carlo-path-tracing-for-volume-rendering.md)) [S2, unofficial].

## Background
Ray casting and compositing is a foundational technique in direct volume rendering, shifting from surface-based methods to direct volume methods [S1, unofficial]. It was established in foundational works that introduced probabilistic classification and gradient detection for boundary shading [S1, unofficial]. Optimizations such as shear-warp factorization and GPU-accelerated texture-based rendering have enabled interactive rates on modern hardware [S1, unofficial]. The technique is widely used in medical imaging, geological data visualization, and scientific analysis [S5].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S2] Volumetric Render Engine - GitHub, https://github.com/mikejernil/volumetric-render-engine, fetched 2026-10-27 (unofficial)
[S3] Volume MLS Ray Casting, https://miriah.github.io/publications/volume_mls.pdf, fetched 2026-10-29 (unofficial)
[S4] Introduction to volume rendering, https://slidetodoc.com/introduction-to-volume-rendering-presented-by-zvi-devir/, fetched 2026-10-29 (unofficial)
[S5] Memory Efficient GPU-Based Ray Casting for Unstructured Volume Rendering, https://doi.org/10.2312/vg.vg-pbg08.155-162, fetched 2026-11-05

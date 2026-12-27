# Two-Pass Depth Ray Casting

Also called: Depth Peeling Ray Casting, Double-Sided Raycasting with Front/Back Buffer Accumulation, Entry/Exit Depth Ray Casting, Krüger Ray-Casting, Ray-Casting de Krüger, Volumetric Ray-Casting (Ray-Marching)

## Overview
Two-Pass Depth Ray Casting is a direct volume rendering technique that determines the integration interval for each pixel by rendering the volume's bounding box twice to capture entry and exit points, then marching along the resulting ray segment [S2, unofficial][S3, unofficial]. It differs from standard ray casting by avoiding per-ray geometric intersection tests, instead relying on depth-buffered rasterization of the bounding box to define the start and end of the ray [S1, unofficial]. It differs from [Multi-layer Volume Ray Casting](9441-multi-layer-volume-ray-casting.md) by using a single continuous interval per pixel rather than a pre-computed list of non-overlapping segments [G].

## How it works
**Inputs:**
- 3D volume texture ($t_{Volume}$) containing scalar field data [S2, unofficial][S3, unofficial].
- Transfer function texture ($t_{TFFunc}$) mapping scalar values to RGBA [S2, unofficial].
- Volume resolution ($t_{DIM}$) as a `vec3` [S2, unofficial].
- Value span ($v_{Min}, v_{Max}$) for normalization [S2, unofficial].
- Bounding box geometry (cube) [S2, unofficial].

**Outputs:**
- Final color buffer with accumulated volume rendering [S2, unofficial].

**Data Structures:**
1. **Bounding Box Geometry:**
   - Vertices: 8 vertices, each with 3 floats for position $(x,y,z)$ and 3 floats for color $(r,g,b)$ [S2, unofficial].
   - Indices: 36 `uint32`s forming 12 triangles (2 per face) [S2, unofficial].
2. **Render Targets (Pass 1 & 2):**
   - Two 2D textures ($t_{Entry}$, $t_{Exit}$) sized to the viewport width and height [S2, unofficial].
   - Format: Floating-point (e.g., `RGBA32F`) to store 3D world-space coordinates [S3, unofficial].
   - Filters: `NearestFilter` or `LinearFilter` depending on implementation [S3, unofficial].
3. **Framebuffers:**
   - Three framebuffers: $m_{ProjInFB}$ (entry), $m_{ProjOutFB}$ (exit), $m_{RenderFB}$ (final) [S2, unofficial].

**Parameters:**
- `steps`: Number of ray marching steps. Default 256 [S3, unofficial].
- `mStepScale`: Scaling factor for step size. Default 0.5 [S4, unofficial].
- `colorTreshLow`, `colorTreshHigh`: Intensity thresholds for filtering [S3, unofficial].
- `contrast`, `brightness`: Post-processing adjustments [S3, unofficial].
- `alphaCorrection`: Scalar multiplier for alpha calculation [S3, unofficial].

**Steps:**

1. **Pass 1: Entry Point Determination**
   - Clear depth buffer to 1.0.
   - Render the bounding box with **back-face culling** enabled and depth test set to `DEPTH_LESS` [S2, unofficial].
   - Fragment shader outputs the world-space coordinates of the intersection point to the render target [S2, unofficial][S3, unofficial].
   - This captures the nearest intersection (ray entry) for each pixel [S2, unofficial].

2. **Pass 2: Exit Point Determination**
   - Clear depth buffer to 0.0.
   - Render the bounding box with **front-face culling** enabled and depth test set to `DEPTH_GREATER` [S2, unofficial].
   - Fragment shader outputs the world-space coordinates of the intersection point to the render target [S2, unofficial][S3, unofficial].
   - This captures the farthest intersection (ray exit) for each pixel [S2, unofficial].

3. **Pass 3: Ray Casting and Accumulation**
   - Render a fullscreen quad to $m_{RenderFB}$ [S2, unofficial].
   - Bind $t_{Entry}$ and $t_{Exit}$ as textures [S2, unofficial].
   - For each pixel:
     - Sample entry position $P_{front}$ from $t_{Entry}$ and exit position $P_{back}$ from $t_{Exit}$ [S3, unofficial].
     - Compute ray vector: $\vec{ray} = P_{back} - P_{front}$ [S3, unofficial].
     - Compute ray length: $L = \|\vec{ray}\|$ [S3, unofficial].
     - Compute step direction: $\vec{d} = \text{normalize}(\vec{ray}) / \text{steps}$ [S3, unofficial].
     - Compute step length: $\Delta l = \|\vec{d}\|$ [S3, unofficial].
     - Initialize `currentPosition` = $P_{front}$, `accumulatedColor` = $(0,0,0,0)$, `accumulatedLength` = $0.0$ [S3, unofficial].
     - Loop for $i = 0$ to `steps`:
       - Sample volume intensity: $I = \text{texture}(t_{Volume}, \text{currentPosition})$ [S3, unofficial].
       - Apply contrast and brightness: $I' = \text{contrast} \cdot I + \text{brightness}$ [S3, unofficial].
       - Apply thresholding: if $I' \le \text{colorTreshLow}$ or $I' \ge \text{colorTreshHigh}$, set $I' = 0.0$ [S3, unofficial].
       - Compute color contribution based on $I'$ and `alphaCorrection` [S3, unofficial].
       - Composite front-to-back using alpha blending: $\alpha_{contrib} = \alpha \cdot (1 - \alpha_{acc})$, $\text{accumulatedColor} += \text{color} \cdot \alpha_{contrib}$, $\alpha_{acc} += \alpha_{contrib}$ [S2, unofficial].
       - Early termination: if $\alpha_{acc} \ge 1.0$ or `accumulatedLength` $\ge L$, break loop [S1, unofficial][S3, unofficial].
       - Update position: $\text{currentPosition} += \vec{d}$ and `accumulatedLength` += $\Delta l$ [S3, unofficial].
   - Output `accumulatedColor` [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vec3(x, y, z): return (x, y, z)
def vec4(r, g, b, a): return (r, g, b, a)
def length(v): return (v[0]**2 + v[1]**2 + v[2]**2)**0.5
def normalize(v):
    l = length(v)
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0.0, 0.0, 0.0)

def sample_2d(tex, uv):
    # Standard 2D texture sampling at normalized coordinates [G]
    return tex[uv]

def sample_3d(tex, pos):
    # Standard 3D texture trilinear sampling [G]
    return tex[pos]

def apply_transfer_function(tex, val):
    # Maps scalar value to RGBA using transfer function [G]
    return tex.sample(val)

def two_pass_depth_ray_casting(width, height, volume_tex, tf_tex, bbox, steps=256):
    # Pass 1: Entry Point Determination
    entry_tex = allocate_2d_texture(width, height, 'RGBA32F')
    clear_depth(1.0)
    set_culling('BACK_FACE')
    set_depth_test('LESS')
    rasterize_cube(bbox)

    # Pass 2: Exit Point Determination
    exit_tex = allocate_2d_texture(width, height, 'RGBA32F')
    clear_depth(0.0)
    set_culling('FRONT_FACE')
    set_depth_test('GREATER')
    rasterize_cube(bbox)

    # Pass 3: Ray Casting and Accumulation
    final_tex = allocate_2d_texture(width, height, 'RGBA32F')
    bind_texture(0, entry_tex)
    bind_texture(1, exit_tex)
    bind_texture(2, volume_tex)
    bind_texture(3, tf_tex)
    rasterize_quad()
    return final_tex

def ray_cast_fragment(entry_tex, exit_tex, volume_tex, tf_tex, steps=256, contrast=1.0, brightness=0.0, colorTreshLow=0.0, colorTreshHigh=1.0, alphaCorrection=1.0):
    # Standard fragment coordinate input [G]
    uv = (frag_coord_x / width, frag_coord_y / height)
    p_front = sample_2d(entry_tex, uv).xyz
    p_back = sample_2d(exit_tex, uv).xyz

    # Handle invalid intersections (e.g., edges where back face wasn't rendered)
    if p_front == vec3(0.0, 0.0, 0.0) or p_back == vec3(0.0, 0.0, 0.0):
        return vec4(0.0, 0.0, 0.0, 0.0)

    ray_vec = p_back - p_front
    ray_len = length(ray_vec)
    step_dir = normalize(ray_vec) / steps
    delta_len = length(step_dir)
    current_pos = p_front
    acc_color = vec4(0.0, 0.0, 0.0, 0.0)
    acc_alpha = 0.0

    for i in range(steps):
        val = sample_3d(volume_tex, current_pos)
        color, alpha = apply_transfer_function(tf_tex, val)

        # Apply contrast and brightness adjustments [S3, unofficial]
        intensity = val.r
        intensity = contrast * intensity + brightness

        # Apply thresholding [S3, unofficial]
        if intensity <= colorTreshLow or intensity >= colorTreshHigh:
            intensity = 0.0

        # Compute color contribution [S3, unofficial]
        if intensity >= 0.5:
            intensity = intensity * 2.56 * alphaCorrection / steps
            color = vec4(intensity, 0.0, 0.0, intensity)
        else:
            intensity = intensity * 2.56 * alphaCorrection / steps
            color = vec4(intensity, intensity, intensity, intensity)

        # Front-to-back alpha compositing [S2, unofficial]
        alpha_contrib = alpha * (1.0 - acc_alpha)
        acc_color = acc_color + color * alpha_contrib
        acc_alpha = acc_alpha + alpha_contrib

        # Early termination [S1, unofficial][S3, unofficial]
        if acc_alpha >= 1.0 or length(current_pos - p_front) >= ray_len:
            break

        current_pos = current_pos + step_dir

    return acc_color
```

**Edge Cases and Pitfalls:**
- Zero-sized viewport causes invalid framebuffer operations; handled by checking viewport dimensions before resizing [S2, unofficial].
- If the sampled back position is $(0,0,0)$, it indicates an invalid intersection (likely at the edge of the cube where no back-face was rendered); the fragment returns black [S3, unofficial].
- Boundary handling in gradient computation: if a neighbor index is out of bounds, the sample value is treated as $0.0$ [S4, unofficial].

## Subtopics

### [Volume Raycasting with Front/Back Face Depth Textures](13618-volume-raycasting-with-front-back-face-depth-textures.md)
Encodes full 3D coordinates in the depth/color attachments rather than just depth values, allowing direct sampling of entry/exit points without additional geometry reconstruction.

### [Hardware-Assisted Volume Ray-Casting with Depth Buffer Culling](23613-hardware-assisted-volume-ray-casting-with-depth-buffer-culli.md)
Uses the depth buffer to create a 3D stencil, skipping empty space in the ray marching pass, reducing computation for sparse volumes.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Performance is impacted by the amount of data due to the rasterization of support primitives (bounding box) and the volume texture size [S1, unofficial]. Early depth testing can significantly reduce the average number of steps per pixel by terminating rays that have reached full opacity [S1, unofficial].
- **Strengths:** Simple to implement on GPU; avoids complex ray-triangle intersection code; leverages hardware depth testing [S1, unofficial].
- **Limitations:** Does not scale well with large data volumes; limited to convex bounding boxes or requires multiple bounding boxes for complex shapes; precision issues at volume boundaries [S1, unofficial][S3, unofficial].
- **When to use:** Interactive rendering of regular voxel grids on modern GPUs; scenes where the volume is contained within a simple bounding box [G].
- **When not to use:** Not given in the sources.

## Background
The method was first proposed by Krüger [KW03] for Shader Model 2.0 GPUs [S1, unofficial]. It was later extended by Scharsach [Sch05] to leverage Shader Model 3.0 features, including dynamic branching and block-based volume loading [S1, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S2] hands133/opengl-directVolumeRenderer, https://github.com/hands133/opengl-directVolumeRenderer, fetched 2026-10-26 (unofficial)
[S3] arisetiawan4601/dicom-volume-renderer, https://github.com/arisetiawan4601/dicom-volume-renderer, fetched 2026-10-27 (unofficial)
[S4] mihaipopescu/DigitalVolumeLibrary, https://github.com/mihaipopescu/DigitalVolumeLibrary, fetched 2026-10-27 (unofficial)

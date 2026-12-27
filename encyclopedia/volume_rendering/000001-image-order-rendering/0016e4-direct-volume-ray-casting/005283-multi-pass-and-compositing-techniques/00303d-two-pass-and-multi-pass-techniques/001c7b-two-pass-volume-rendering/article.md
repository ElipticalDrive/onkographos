# Two-pass volume rendering

Also called: Light/Volume two-pass, Slice-based two-pass volume rendering

## Overview
Two-pass volume rendering is a direct volume ray casting technique that separates light attenuation computation from color compositing into two distinct rasterization passes [S1, unofficial]. It differs from single-pass methods by decoupling these operations into a two-stage pipeline where intermediate light accumulation is persisted in a 2D light buffer and consumed by a subsequent eye pass [S1, unofficial].

## How it works
The method generates proxy geometry (slice planes) along the half-vector direction spanning the volume bounds and processes them in two stages per slice [S1, unofficial]. The first stage (Light Pass) accumulates light attenuation [S1, unofficial]. The second stage (Eye Pass) composites color and opacity using the attenuated light from the first stage [S1, unofficial].

### Inputs and Outputs
*   **Input**: 3D volume texture (density/scalar field), 1D or 2D transfer function texture, camera and light view-projection matrices, slice proxy geometry, number of slices [S1, unofficial].
*   **Output**: Eye buffer (framebuffer) [S1, unofficial].
*   **Intermediate**: Light buffer (2D texture storing accumulated light color and opacity) [S1, unofficial].

### Data Structures

**Push Constants**
The technique specifies two push constant layouts passed to the shader pipelines [S1, unofficial].

1.  `LightPC` (Light Pass):
    *   `lightMVP`: `mat4` (Light view-projection matrix).
    *   `opacityCorrection`: `float` (Scalar multiplier for opacity).
    *   `m_densityMin`: `float` (Lower density threshold).
    *   `m_densityMax`: `float` (Upper density threshold).
    *   Total size: `sizeof(LightPC)` [S1, unofficial].

2.  `EyePC` (Eye Pass):
    *   `eyeMVP`: `mat4` (Eye view-projection matrix).
    *   `lightMVP`: `mat4` (Light view-projection matrix, reused for sampling light buffer).
    *   `opacityCorrection`: `float`.
    *   `m_ambient`: `float` (Ambient light intensity).
    *   `m_densityMin`: `float`.
    *   `m_densityMax`: `float`.
    *   Total size: `sizeof(EyePC)` [S1, unofficial].

**Descriptor Set Bindings**
*   **Volume Set**:
    *   Binding 0: Volume texture (3D) [S1, unofficial].
    *   Binding 1: Transfer function texture (1D or 2D) [S1, unofficial].
*   **Eye Set**:
    *   Binding 0: Volume texture (3D) [S1, unofficial].
    *   Binding 1: Transfer function texture (1D or 2D) [S1, unofficial].
    *   Binding 2: Light buffer texture (2D) [S1, unofficial].
*   **Composite Set**:
    *   Binding 0: Eye buffer (Frame buffer) [S1, unofficial].

**Light Buffer Layout**
*   Resolution: `kLightSize` (square) [S1, unofficial].
*   Format: RGBA8 [S1, unofficial].
*   Initialization: Cleared to light color with alpha set to $0.0$ [S1, unofficial].

### Numbered Steps

1.  **Generate Slice Geometry**:
    *   Calculate the half-vector direction from camera and light positions [S1, unofficial].
    *   Generate slice proxy geometry spanning volume bounds [S1, unofficial].
    *   Order slices from light end to eye end by setting `reverse=true` to ensure front-to-back processing from the light [S1, unofficial].

2.  **Initialize Buffers**:
    *   Clear light buffer with light color and alpha $0.0$ [S1, unofficial].
    *   Clear eye buffer with black $(0,0,0,0)$ [S1, unofficial].

3.  **Iterate Slices**:
    For each slice $i$ from light end to eye end:
    a.  **Light Pass**:
        *   Bind light buffer as render target [S1, unofficial].
        *   Bind volume set descriptors [S1, unofficial].
        *   Push `LightPC` constants [S1, unofficial].
        *   Draw slice geometry [S1, unofficial].
        *   Blend Mode: Premultiplied Over [S1, unofficial].
        *   *Shader Logic*: Sample volume, compute density, accumulate light attenuation [S1, unofficial]. Write to light buffer.
    b.  **Eye Pass**:
        *   Bind eye buffer as render target [S1, unofficial].
        *   Bind eye set descriptors (including light buffer at binding 2) [S1, unofficial].
        *   Push `EyePC` constants [S1, unofficial].
        *   Draw slice geometry [S1, unofficial].
        *   Blend Mode: 'Under' (accumulates color and opacity front-to-back) [S1, unofficial].
        *   *Shader Logic*: Sample volume, apply transfer function, sample light buffer for attenuation, composite color [S1, unofficial].

### Formulas

**Opacity Correction**
To maintain correct total opacity regardless of the number of slices rendered, an opacity correction scalar is applied [S1, unofficial]:

$$
opacityCorrection = \frac{kReferenceSlices}{m\_numSlices}
$$

Where:
*   $kReferenceSlices$ is a reference slice count (e.g., 256) [S1, unofficial].
*   $m\_numSlices$ is the actual number of slices rendered [S1, unofficial].

**Light Attenuation (Light Pass)**
The light pass accumulates light using premultiplied over blending [S1, unofficial].

**Color Compositing (Eye Pass)**
The eye pass composites slices front-to-back using the attenuated light from the light buffer, applying an 'under' blend to accumulate color and opacity [S1, unofficial].

### Parameters

*   `opacityCorrection`: Scalar multiplier applied to slice opacity. Calculated as the ratio of a reference slice count to the actual slice count [S1, unofficial].
*   `m_densityMin`, `m_densityMax`: Density thresholds passed to shaders [S1, unofficial].
*   `kLightSize`: Square resolution of the light buffer texture [S1, unofficial].
*   `kReferenceSlices`: Reference slice count for opacity correction (e.g., 256) [S1, unofficial].
*   `m_numSlices`: Number of slices to render (e.g., 16 to 768) [S1, unofficial].
*   `m_densityScale`: Scale factor for density values (e.g., 0.0 to 4.0) [S1, unofficial].

### Edge Cases and Pitfalls

*   **Upside Down Volume**: Volume data uploaded from CPU stores rows top-to-bottom, causing the rendered volume to appear upside down. This is handled by a `flipY` function that mirrors the data along the Y axis before GPU upload [S1, unofficial].
*   **Slice Iteration Order**: Slice iteration order must strictly match the front-to-back requirement from the light. The implementation fixes `reverse=true` unconditionally, as no modern GPU configuration requires the opposite order [S1, unofficial].
*   **Opacity Consistency**: Without `opacityCorrection`, changing the number of slices changes the total opacity and image intensity. The correction factor ensures image intensity stays constant as slice count changes [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
kReferenceSlices = 256

# Helper definitions
def create_texture_2d(width, height, format):
    return {"width": width, "height": height, "format": format}

def clear_render_target(target, color, alpha):
    target["color"] = color
    target["alpha"] = alpha

def generate_slices(box_half_min, box_half_max, direction, num_slices, reverse):
    # Returns list of slice geometries ordered according to reverse flag
    return [f"slice_{i}" for i in range(num_slices)]

def bind_descriptor_set(set_name):
    pass

def push_constants(constants):
    pass

def draw_slice(geometry):
    pass

def set_blend_mode(mode):
    pass

def bind_render_target(target):
    pass

# Setup
light_buffer = create_texture_2d(1024, 1024, "RGBA8")
eye_buffer = create_texture_2d(1920, 1080, "RGBA8")
volume_tex = {"data": [], "flip_y": True}
tf_tex = {"data": []}

# Clear buffers
clear_render_target(light_buffer, color=(1.0, 1.0, 1.0, 1.0), alpha=0.0)
clear_render_target(eye_buffer, color=(0.0, 0.0, 0.0, 0.0), alpha=0.0)

# Generate slice geometry along half-vector direction
half_vector = (1.0, 0.0, 0.0) # Placeholder for actual half-vector calculation
slices = generate_slices(
    box_half_min=-0.5,
    box_half_max=0.5,
    direction=half_vector,
    num_slices=256,
    reverse=True
)

# Render Loop
for slice_geom in slices:
    # --- Light Pass ---
    bind_render_target(light_buffer)
    bind_descriptor_set("Volume")
    push_constants({
        "lightMVP": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
        "opacityCorrection": kReferenceSlices / 256,
        "m_densityMin": 0.0,
        "m_densityMax": 1.0
    })
    draw_slice(slice_geom)
    set_blend_mode("PREMULTIPLIED_OVER")

    # --- Eye Pass ---
    bind_render_target(eye_buffer)
    bind_descriptor_set("Eye")
    push_constants({
        "eyeMVP": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
        "lightMVP": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
        "opacityCorrection": kReferenceSlices / 256,
        "m_ambient": 0.2,
        "m_densityMin": 0.0,
        "m_densityMax": 1.0
    })
    draw_slice(slice_geom)
    set_blend_mode("UNDER")
```

## Subtopics

### [Two-Pass Lighting and Shading](13390-two-pass-lighting-and-shading.md)
Decouples light transport (attenuation/scattering) from final compositing. Pre-computes light accumulation in a voxel grid for real-time rendering. Differs from standard ray casting by moving light integration off the critical path. Choose when complex lighting is required and can be pre-computed efficiently.

### Half-angle slicing
Uses half-angle vectors for slice generation to optimize ray traversal. Choose when view-dependent sampling efficiency is prioritized over uniform slice distribution.

### Multi-pass GPU Ray-Casting with Early Ray Termination
Incorporates early ray termination across multiple passes to optimize performance. Choose when large transparent or sparse volumes benefit from skipping empty space.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Depends heavily on GPU blending hardware support for 'Under' and 'Over' modes. Efficient reuse of light buffer avoids recomputing attenuation [S1, unofficial].
*   **Strengths**: Decouples complex light transport from compositing, allowing for more sophisticated lighting models without impacting compositing performance [G].
*   **Limitations**: Requires two render passes per slice, increasing draw call overhead. Light buffer resolution must be sufficient to avoid artifacts [G].
*   **When to Use**: When decoupling light attenuation from color compositing is beneficial [S1, unofficial].
*   **When Not to Use**: Not given in the sources.

## Background
The technique is based on the design described in GPUGems Fig. 39-1 [S1, unofficial]. It is implemented in the GPUGemsVolumeRendering demo [S1, unofficial]. The approach builds on the core loop structure of image-order rendering and direct volume ray casting, splitting the computational engine across two passes to persist intermediate state in 2D textures [G].

## Sources
[S1] sho3la/GPUGemsVolumeRendering, https://github.com/sho3la/GPUGemsVolumeRendering, fetched 2026-10-26 (unofficial)

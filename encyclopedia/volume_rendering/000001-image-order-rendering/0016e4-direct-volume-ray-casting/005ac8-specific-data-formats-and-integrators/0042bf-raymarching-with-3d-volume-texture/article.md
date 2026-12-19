# Raymarching with 3D Volume Texture

Also called: 3D Texture Raycasting, 3D texture raymarching, Ray tracing through 3D mesh, RayMarchedAtlasVolume, Wolfenstein-style 3D raycasting

## Overview
This method renders volumetric data by storing the voxel space in a GPU 3D texture (`sampler3D`) and performing raycasting directly in the fragment shader [S2, unofficial]. It replaces 2D texture atlases with a single 3D volume texture, enabling larger XYZ volumes and sharing the in-memory representation with path-tracing and isosurface modes [S2, unofficial]. Unlike meshing methods that require building and uploading geometry, this approach avoids the overhead of many draw calls and VBO management by rendering a single screen-covering quad [S1, unofficial]. It builds on the core mechanism of [Direct volume ray casting](19-direct-volume-ray-casting.md) and differs from [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md) and [NeRF/CuVol/NVol/SVox1](23842-nerf-cuvol-nvol-svox1.md) by relying on hardware 3D texture sampling rather than fixed-point arithmetic or neural/voxel hybrid representations.

## How it works
### Inputs and Outputs
**Inputs:**
*   `volumeTexture`: A `sampler3D` holding the volume data (8-bit precision) [S2, unofficial].
*   `gLutTexture`: A `sampler2D` holding a combined 256×4 Lookup Table (LUT) for color/alpha reconstruction [S2, unofficial].
*   `gNChannels`: Integer specifying the number of active channels (up to 4) [S2, unofficial].
*   `volumeScale`: `vec3` scaling the volume dimensions for step calculation [S2, unofficial].
*   `BREAK_STEPS`: Uniform controlling the base number of steps [S2, unofficial].
*   `maxSteps`: Uniform defining the maximum number of steps [S2, unofficial].
*   `eye_d`: Ray direction vector [S2, unofficial].
*   `CLIP_NEAR`, `CLIP_FAR`: Near and far clip distances [S2, unofficial].
*   `SLICES`: Constant float indicating the number of slices (depth) in the volume [S2, unofficial].

**Outputs:**
*   Fragment color and alpha, reconstructed from sampled intensity and the LUT [S2, unofficial].

### Data Structures
**3D Volume Texture (`volumeTexture`)**
*   Type: `Data3DTexture` [S2, unofficial].
*   Precision: 8-bit [S2, unofficial].
*   Layout: The CPU data buffer is laid out as `data[i + ix * 4 + iy * 4 * sx + iz * 4 * sx * sy]`, where `i` is the channel index (0-3), `ix, iy, iz` are coordinates, and `sx, sy` are width/height [S2, unofficial].

**Lookup Table (`gLutTexture`)**
*   Type: `DataTexture` (2D) [S2, unofficial].
*   Dimensions: 256×4 [S2, unofficial].
*   Content: Combined LUT for up to 4 active channels [S2, unofficial].

### Steps
1.  **Setup**: Render a single quad covering the screen using one `glDraw` call [S1, unofficial].
2.  **Step Calculation**: Calculate scaled steps based on the ray direction and volume scale:
    $$ \text{scaledSteps} = \text{BREAK\_STEPS} \times \left\| \frac{\text{eye\_d.xyz}}{\text{volumeScale}} \right\| $$
    Clamp the steps to the range $[1.0, \text{maxSteps}]$:
    $$ \text{csteps} = \text{clamp}(\text{scaledSteps}, 1.0, \text{maxSteps}) $$
    [S2, unofficial]
3.  **Inverse Step Size**: Compute the inverse step size for ray marching:
    $$ \text{invstep} = \frac{\text{CLIP\_FAR} - \text{CLIP\_NEAR}}{\text{csteps}} $$
    [S2, unofficial]
4.  **Ray Dither**: Compute a random dither value based on the eye direction's xy components:
    $$ r = \text{rand}(\text{eye\_d.xy}) $$
    [S2, unofficial]
    *Note: The original implementation disabled dithering for single-slice volumes (`SLICES == 1.0`) to avoid Moiré patterns, but this check was removed in the 3D texture implementation [S2, unofficial].*
5.  **Ray Marching Loop**: Iterate `csteps` times along the ray [S2, unofficial]. In each iteration:
    *   Sample the volume texture at the current ray position using `sampler3D` [S2, unofficial].
    *   Reconstruct color and alpha using the sampled intensity and the `gLutTexture` [S2, unofficial].
    *   Apply compositing (standard volume rendering integration) [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))

def rand(vec2):
    return (math.sin(vec2[0] * 12.9898 + vec2[1] * 78.233) * 43758.5453) % 1.0

def texture_sample(tex, p):
    # GPU sampler3D call abstracted; returns normalized intensity [0, 1]
    return 0.0

def lut_sample(tex, uv):
    # GPU sampler2D call abstracted; returns vec4 (r, g, b, a)
    return (0.0, 0.0, 0.0, 0.0)

def ray_march(origin, direction, clip_near, clip_far, break_steps, volume_scale, max_steps, n_channels):
    # 1. Calculate scaled steps
    dir_scaled = (direction[0] / volume_scale[0], direction[1] / volume_scale[1], direction[2] / volume_scale[2])
    scaled_steps = break_steps * math.sqrt(dir_scaled[0]**2 + dir_scaled[1]**2 + dir_scaled[2]**2)
    csteps = clamp(scaled_steps, 1.0, max_steps)

    # 2. Compute inverse step size
    invstep = (clip_far - clip_near) / csteps

    # 3. Ray dither
    r = rand((direction[0], direction[1]))

    color = [0.0, 0.0, 0.0]
    alpha = 0.0

    # 4. Ray marching loop
    for i in range(int(csteps)):
        t = clip_near + i * invstep + r * invstep
        pos = (origin[0] + direction[0] * t, origin[1] + direction[1] * t, origin[2] + direction[2] * t)

        # 5. Sample volume texture
        intensity = texture_sample(None, pos)

        # 6. Reconstruct color/alpha using LUT
        # The exact LUT indexing formula is not provided in the sources.
        lut_u = intensity * 255.0
        lut_v = n_channels / 4.0
        r_val, g_val, b_val, a_val = lut_sample(None, (lut_u, lut_v))

        # 7. Composite (front-to-back)
        color[0] += (1.0 - alpha) * a_val * r_val
        color[1] += (1.0 - alpha) * a_val * g_val
        color[2] += (1.0 - alpha) * a_val * b_val
        alpha += (1.0 - alpha) * a_val

        if alpha >= 1.0:
            break

    return color, alpha
```

### Parameters
*   `BREAK_STEPS`: Controls the base number of steps [S2, unofficial].
*   `volumeScale`: Scales the volume dimensions [S2, unofficial].
*   `maxSteps`: Upper bound for the number of steps [S2, unofficial].
*   `gNChannels`: Number of active channels (1-4) [S2, unofficial].

### Edge Cases and Pitfalls
*   **WebGL1 Compatibility**: The method requires WebGL2 (`Data3DTexture`/`sampler3D`) and fails on WebGL1 fallback paths [S2, unofficial].
*   **Single-Slice Moiré**: Random ray dithering causes Moiré patterns in single-slice volumes [S2, unofficial].
*   **Masking Semantics**: Masking is applied by scaling per-voxel intensity before LUT lookup, affecting alpha/color, not just RGB [S2, unofficial].
*   **Performance**: `VolumeDataUpdater` traverses the full 3D volume twice per active channel when masking is enabled (once for intensity, once for mask) [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of steps (`csteps`) and the number of pixels [S2, unofficial].
*   **Memory Complexity**: Proportional to the volume size ($W \times H \times D \times 4$ bytes for 8-bit 4-channel data) [S2, unofficial].
*   **Measured Performance**: Rendered 128×128×128 or 256×256×256 voxels in 12.4ms [S1, unofficial].
*   **Strengths**: Avoids overhead of many draw calls and VBO management; allows larger XYZ volumes; shares memory representation with path-tracing and isosurface modes; simpler edge handling than texture atlases [S1, S2, unofficial].
*   **Limitations**: Requires WebGL2; limited to 4 channels; 8-bit precision; masking performance penalty due to double traversal [S2, unofficial].
*   **When to use**: When rendering large volumes in WebGL2 environments where memory sharing with other rendering modes is beneficial [S2, unofficial].
*   **When not to use**: On WebGL1 hardware; when higher than 8-bit precision is required; when masking performance is critical and the double traversal is unacceptable [S2, unofficial].

## Background
This method was introduced by toloudis in Pull Request #370 for AllenCell/vole-core, dated Jan 30, 2026 [S2, unofficial]. It evolved from a texture atlas-based approach to a 3D texture-based approach to simplify representation and enable larger volumes [S2, unofficial].

## Sources
[S1] OpenGL Meshing Slower Than Not Meshing, https://stackoverflow.com/questions/66466017/opengl-meshing-slower-than-not-meshing, fetched 2026-10-26 (unofficial)
[S2] convert raymarch to use 3d texture instead of atlas., https://github.com/AllenCell/vole-core/pull/370, fetched 2026-10-27 (unofficial)

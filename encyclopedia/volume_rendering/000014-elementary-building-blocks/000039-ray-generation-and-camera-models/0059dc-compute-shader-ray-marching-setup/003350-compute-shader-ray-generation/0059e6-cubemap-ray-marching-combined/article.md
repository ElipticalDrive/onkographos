# Cubemap Ray Marching (Combined)
## Overview
Cubemap Ray Marching (Combined) is a compute shader dispatch setup method for rendering volumetric effects across a cube map environment [S1, unofficial]. It configures the required shader resources and dispatches the `CS_RAY_MARCH` kernel to process multiple cube map faces in parallel [S1, unofficial].
## How it works
**Inputs and Outputs:**
- **Inputs:** Constant buffer views (CBVs) for per-object, per-frame, and sample resolution (`CB_SAMPLE_RES`); optional CBV for cube face culling controlled by `_CPU_CUBE_FACE_CULL_`; shader resource views (SRVs) for colors at index 0 and spherical harmonic coefficients at index 1 (if `m_coeffSH` is present); a `LINEAR_CLAMP` sampler; grid dimensions (`m_gridSize`); cube face count (`m_cubeFaceCount`); and a specific LOD value [S1, unofficial].
- **Outputs:** Unordered Access View (UAV) for the cube map at the specified LOD [S1, unofficial].

**Data Structures:**
- `m_gridSize`: 3D vector containing the simulation grid dimensions [S1, unofficial].
- `m_cubeFaceCount`: Integer specifying the number of cube map faces to process [S1, unofficial].
- `CB_SAMPLE_RES`: Constant buffer holding sample resolution parameters [S1, unofficial].
- `_CPU_CUBE_FACE_CULL_`: Macro controlling face culling behavior (1 or 2) [S1, unofficial].

**Steps:**
1. Set the compute shader to `CS_RAY_MARCH` [S1, unofficial].
2. Bind the UAV for the cube map at the specific LOD [S1, unofficial].
3. Bind CBVs for per-object, per-frame, and sample resolution (`CB_SAMPLE_RES`) [S1, unofficial].
4. Conditionally bind a CBV for cube face culling or a list if the `_CPU_CUBE_FACE_CULL_` macro is set to 1 or 2 [S1, unofficial].
5. Bind the SRV for colors at descriptor index 0 [S1, unofficial].
6. If `m_coeffSH` is present, bind the SRV for spherical harmonic coefficients at descriptor index 1 [S1, unofficial].
7. Bind a `LINEAR_CLAMP` sampler [S1, unofficial].
8. Calculate the dispatch grid size by shifting `m_gridSize.x` right by the LOD value [S1, unofficial].
9. Dispatch the compute shader with group counts where the x and y components are the shifted grid dimensions divided by 8, and the z component equals `m_cubeFaceCount` [S1, unofficial].

**Formulas:**
- $x_{\text{groups}} = \lfloor (m\_gridSize.x \gg \text{LOD}) / 8 \rfloor$ [S1, unofficial]
- $z_{\text{groups}} = m\_cubeFaceCount$ [S1, unofficial]
The sources specify dividing the x and y components by 8 for the dispatch groups, but only detail the bitwise shift for the x component [S1, unofficial].

**Parameters:**
- `m_gridSize.x`: Grid dimension [S1, unofficial].
- `m_cubeFaceCount`: Number of cube faces [S1, unofficial].
- `_CPU_CUBE_FACE_CULL_`: Macro controlling face culling behavior (1 or 2) [S1, unofficial].
- Typical values: Not given in the sources.

**Edge Cases:**
- If `m_coeffSH` is not present, the SRV for spherical harmonic coefficients is skipped [S1, unofficial].
- The face culling CBV is only bound when `_CPU_CUBE_FACE_CULL_` equals 1 or 2 [S1, unofficial].
- Division by 8 assumes a thread group width of 8; if the hardware group size differs, the divisor must match the actual thread group dimensions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_cubemap_ray_marching(m_gridSize_x, m_gridSize_y, m_cubeFaceCount, lod, cpu_cull_macro, has_sh_coeff):
    # 1. Set compute shader to CS_RAY_MARCH
    shader_state = "CS_RAY_MARCH"

    # 2. Bind UAV for cube map at specific LOD
    uav_bindings = [{"resource": "cube_map", "lod": lod}]

    # 3. Bind CBVs for per-object, per-frame, and sample resolution
    cbv_bindings = [
        {"type": "per_object"},
        {"type": "per_frame"},
        {"type": "sample_resolution", "name": "CB_SAMPLE_RES"}
    ]

    # 4. Conditionally bind CBV for cube face culling
    if cpu_cull_macro in (1, 2):
        cbv_bindings.append({"type": "cube_face_culling"})

    # 5. Bind SRV for colors at index 0
    srv_bindings = [{"index": 0, "type": "colors"}]

    # 6. Bind SRV for spherical harmonic coefficients at index 1 if present
    if has_sh_coeff:
        srv_bindings.append({"index": 1, "type": "sh_coefficients"})

    # 7. Bind LINEAR_CLAMP sampler
    sampler_bindings = [{"filter": "LINEAR_CLAMP"}]

    # 8 & 9. Calculate dispatch group counts and dispatch
    x_raw = m_gridSize_x >> lod
    x_groups = x_raw // 8
    y_groups = m_gridSize_y // 8
    z_groups = m_cubeFaceCount
    dispatch_groups = (x_groups, y_groups, z_groups)
```
## Subtopics

### [Cube Camera Volumetric Shadows](17333-cube-camera-volumetric-shadows.md)
A method to cast volumetric shadows in all directions from a single light source by using a CubeCamera to capture depth from six directions, overcoming the limitation of a single directional light camera. Unlike the single-direction light camera approach which requires the light camera to point at the viewer to maximize shadow map coverage, the cube camera captures shadows in all directions but is considered a 'hack' with lower quality than other examples.

## Operating characteristics
Not given in the sources.
## Background
This method is part of the FluidX12 sample, which demonstrates real-time fluid simulation and rendering using DirectX 12 [S1, unofficial]. It is used within the context of rendering volumetric effects in a compute shader environment [S1, unofficial].
## Sources
[S1] StarsX/FluidX12, https://github.com/StarsX/FluidX12, fetched 2026-10-26 (unofficial)

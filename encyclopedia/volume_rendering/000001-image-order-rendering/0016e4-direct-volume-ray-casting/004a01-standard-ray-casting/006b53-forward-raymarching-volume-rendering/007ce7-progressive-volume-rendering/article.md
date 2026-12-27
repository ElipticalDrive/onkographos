# Progressive Volume Rendering

Also called: Raycast Frustum Progressive Rendering

## Overview
Progressive Volume Rendering is a technique that renders entry and exit points of rays through a volume frustum, updating the view progressively over multiple passes using a 'progress' level and 'pgrLevel' parameter to control refinement [S1, unofficial]. It differs from standard forward raymarching by decoupling the determination of ray boundaries (entry/exit) from the volumetric integration, allowing for iterative visual feedback where the geometry of the volume interaction is revealed in stages [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: Volume texture (`texVolume`), view/projection matrices (`matProj`, `matView`, `matModel`), volume dimensions (`volDim`), progressive iteration counter (`progress`), and refinement level (`pgrLevel`) [S1, unofficial].
- **Outputs**: Entry point texture (`texEntry`), exit point texture (`texExit`), and final rendered color buffer [S1, unofficial].

**Data Structures**
- **Entry/Exit Textures**: 2D textures of size `_texWidth` x `_texHeight` (default `_defaultFBOSize`), storing 3D vectors (`vec3`) representing world-space entry and exit coordinates [S1, unofficial].
- **Volume Data**: 3D texture with dimensions `_volWidth` x `_volHeight` x `_volDepth`, accessed via `volSize` uniform [S1, unofficial].
- **Geometry**: Canonical cube corners transformed to world space to define the view frustum boundaries [S1, unofficial].

**Steps**
1. **Initialize OpenGL Resources**: Create plane shapes and initialize Painter objects for the cube, near plane, and far plane. Assign specific shaders: `raycastcube.vert`, `raycastcubeprogressive.frag`, and `raycastplaneprogressive.frag` [S1, unofficial].
2. **Compute Near Plane Geometry**: Invert the combined Model-View-Projection matrix (`imvp = (matProj() * matView() * matModel()).inverted()`) [S1, unofficial]. Transform canonical cube corners `(-1,-1,-1)` to `(1,1,-1)` into world space, storing vertices `p0-p3` [S1, unofficial].
3. **Compute Far Plane Geometry**: Use the same inverted matrix to transform canonical cube corners `(-1,-1,1)` to `(1,1,1)` into world space, storing vertices `p0-p3` [S1, unofficial].
4. **Render Cube for Entry**: Enable depth test and cull front faces. Call `_pCube->paint` with uniforms `mvp`, `volDim`, `progress`, and `pgrLevel`. Disable culling and depth test afterward [S1, unofficial].
5. **Render Cube for Exit**: Enable depth test and cull back faces. Call `_pCube->paint` with the same uniforms. Disable culling and depth test afterward [S1, unofficial].
6. **Advance Progress**: Increment `_progress` counter. Reset update flags (`_isEntryUpdated`, `_isExitUpdated` to false). Check if finished by comparing `_progress >= nProgress()` [S1, unofficial].

**Formulas and Parameters**
- **Matrix Inversion**: `imvp = (P * V * M)^{-1}` [S1, unofficial].
- **Vertex Transformation**: `world_pos = imvp * canonical_corner` [S1, unofficial].
- **Progressive Discard**: In `raycastcubeprogressive.frag`, fragments are discarded if `progress != mod(fragY, int(pow(4.0, float(pgrLevel))))` [S1, unofficial].
- **Parameters**:
  - `_progress`: Current iteration count, starts at 0 [S1, unofficial].
  - `_pgrLevel`: Current progressive level controlling refinement, set via `setProgressLevel()` [S1, unofficial].
  - `_texWidth`, `_texHeight`: Dimensions of entry/exit textures and FBOs [S1, unofficial].
  - `_volWidth`, `_volHeight`, `_volDepth`: Dimensions of volume data [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def progressive_volume_rendering():
    # 1. Initialize Resources
    create_plane_shape()
    init_painter_cube(shader_vert="raycastcube.vert", shader_frag="raycastcubeprogressive.frag")
    init_painter_near_plane(shader_frag="raycastplaneprogressive.frag")
    init_painter_far_plane(shader_frag="raycastplaneprogressive.frag")

    # 2. Compute Geometry
    imvp = invert(mat_proj() * mat_view() * mat_model())
    
    # Near plane corners (-1,-1,-1) to (1,1,-1)
    near_p0 = transform(imvp, vec3(-1, -1, -1))
    near_p1 = transform(imvp, vec3(1, -1, -1))
    near_p2 = transform(imvp, vec3(1, 1, -1))
    near_p3 = transform(imvp, vec3(-1, 1, -1))
    
    # Far plane corners (-1,-1,1) to (1,1,1)
    far_p0 = transform(imvp, vec3(-1, -1, 1))
    far_p1 = transform(imvp, vec3(1, -1, 1))
    far_p2 = transform(imvp, vec3(1, 1, 1))
    far_p3 = transform(imvp, vec3(-1, 1, 1))

    # 3. Render Entry Points
    enable_depth_test()
    cull_front_faces()
    set_uniform("mvp", mat_proj() * mat_view() * mat_model())
    set_uniform("volDim", vec3(_volWidth, _volHeight, _volDepth))
    set_uniform("progress", _progress)
    set_uniform("pgrLevel", _pgrLevel)
    _pCube->paint()
    disable_culling()
    disable_depth_test()

    # 4. Render Exit Points
    enable_depth_test()
    cull_back_faces()
    set_uniform("mvp", mat_proj() * mat_view() * mat_model())
    set_uniform("volDim", vec3(_volWidth, _volHeight, _volDepth))
    set_uniform("progress", _progress)
    set_uniform("pgrLevel", _pgrLevel)
    _pCube->paint()
    disable_culling()
    disable_depth_test()

    # 5. Advance Progress
    _progress += 1
    _isEntryUpdated = False
    _isExitUpdated = False
    if _progress >= n_progress():
        finish_rendering()
```

**Edge Cases and Pitfalls**
- **Precision**: Matrix inversion must be accurate to avoid misalignment of entry/exit points [S1, unofficial].
- **Boundaries**: The progressive discard logic relies on `fragY` and `pgrLevel`; incorrect modulo arithmetic may cause visual artifacts or missing data [S1, unofficial].
- **Degenerate Input**: If `maxLength < stepSize` in the raymarching phase, the ray is discarded [S1, unofficial].

## Subtopics

### Raycast Frustum Geometry
Defines the view volume boundaries using transformed canonical cubes. Sets apart by explicitly computing entry/exit planes for progressive refinement. Choose when iterative visibility updates are needed.

### Progressive Refinement Levels
Controls the granularity of updates via `pgrLevel`. Sets apart by allowing coarse-to-fine visualization. Choose when bandwidth or interactive feedback is prioritized over full resolution.

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of progressive passes and volume samples per ray. Each pass updates a subset of the view based on `pgrLevel` [S1, unofficial].
- **Memory Complexity**: O(W*H) for entry/exit textures, where W and H are screen dimensions. O(V) for volume data [S1, unofficial].
- **Measured Performance**: Not given in the sources.
- **Scaling**: Scales with `pgrLevel`; higher levels provide finer updates but require more passes [S1, unofficial].
- **Strengths**: Provides immediate visual feedback; allows for adaptive refinement [S1, unofficial].
- **Limitations**: Requires multiple passes for full resolution; potential for visual artifacts during intermediate steps [S1, unofficial].
- **When to Use**: Interactive applications requiring progressive visualization [S1, unofficial].
- **When Not to Use**: Real-time applications requiring single-pass full resolution [S1, unofficial].

## Background
Originated in the `chrisyeshi/VolRen` repository, an unofficial implementation of volume rendering techniques [S1, unofficial]. The method is part of a broader effort to implement efficient volume rendering using OpenGL shaders [S1, unofficial].

## Sources
[S1] chrisyeshi/VolRen, https://github.com/chrisyeshi/VolRen, fetched 2026-12-26 (unofficial)

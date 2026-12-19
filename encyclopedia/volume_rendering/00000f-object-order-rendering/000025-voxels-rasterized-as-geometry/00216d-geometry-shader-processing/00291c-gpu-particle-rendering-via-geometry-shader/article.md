# GPU Particle Rendering via Geometry Shader

Also called: Billboarded Particles, GPU billboarded particles, GPURenderParticles, Sprite Billboarding with GS

## Overview
A rendering technique that generates 2D sprite quads from point primitives using a Geometry Shader (GS), allowing for efficient particle rendering on the GPU without CPU-side mesh generation [S1, unofficial]. It solves the problem of rendering large numbers of billboarded particles by expanding single points into screen-aligned quads in a single draw call per particle type, enabling distance-based culling [S2, unofficial]. Unlike hardware instancing pipelines that rely on fixed-function repetition, this method performs transformations programmatically within the geometry stage [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of point primitives, one per particle, carrying position, UV coordinates, size, and color data [S1, unofficial].
*   **Output:** A stream of triangle strips (or independent triangles) representing billboarded quads, followed by fragment shading [S1, unofficial].

**Data Structures:**
The vertex shader input structure (`vs_in`) contains:
*   `pos`: `float4` (POSITION) – Particle position [S1, unofficial].
*   `uv`: `float4` (TEXCOORD0) – UV coordinates for the sprite texture [S1, unofficial].
*   `size`: `float4` (TEXCOORD1) – Particle size parameter [S1, unofficial].
*   `col`: `float4` (COLOR) – Particle color [S1, unofficial].

The geometry shader output structure (`gs_out`) contains:
*   `pos`: `float4` (SV_POSITION) – Clip-space position [S1, unofficial].
*   `uv`: `float2` (TEXCOORD0) – Interpolated UVs [S1, unofficial].
*   `col`: `float4` (COLOR) – Interpolated color [S1, unofficial].

**Parameters:**
*   `_Size`: Controls the size of the particle sprite. Range: $(0, 0.3]$, Default: $0.1$ [S1, unofficial].
*   `_Sprite`: The 2D texture used for the particle sprite [S1, unofficial].
*   `_ScreenParams`: Screen resolution $(x, y)$ used for aspect ratio correction [S1, unofficial].
*   `UNITY_MATRIX_MVP`: Model-View-Projection matrix [S1, unofficial].

**Steps:**
1.  **CPU Update:** Update particle positions, velocities, and colors on the CPU rendering thread before each frame [S2, unofficial].
2.  **Vertex Shader:** Pass input position, UV, size, and color directly to the geometry shader output structure [S1, unofficial].
3.  **Geometry Shader Input:** Receive a single point primitive (`input[0]`) [S1, unofficial].
4.  **Clip Space Transformation:** Transform the input point position to clip space:
    $$ corLoc = UNITY\_MATRIX\_MVP \times input[0].pos $$
5.  **Screen-Space Offset Calculation:** Calculate screen-space offsets $dx$ and $dy$ based on the `_Size` parameter and screen aspect ratio to maintain square sprites in screen space [S1, unofficial]:
    $$ dx = \_Size $$
    $$ dy = \_Size \times \frac{\_ScreenParams.x}{\_ScreenParams.y} $$
6.  **Quad Generation:** Generate 4 vertices for a quad by adding/subtracting $dx$ and $dy$ to $corLoc$ [S1, unofficial]. Vertices are appended in the following order to form an independent triangle strip (or two triangles):
    *   Vertex 0: $(-dx, dy)$, UV $(0, 0)$
    *   Vertex 1: $(dx, dy)$, UV $(1, 0)$
    *   Vertex 2: $(-dx, -dy)$, UV $(0, 1)$
    *   Vertex 3: $(dx, -dy)$, UV $(1, 1)$ [S1, unofficial].
7.  **Stream Restart:** Call `outStream.RestartStrip()` after appending all 4 vertices to form an independent primitive [S1, unofficial].
8.  **Fragment Shader:** Sample the sprite texture using the interpolated UVs and multiply by the vertex color:
    $$ col = tex2D(\_Sprite, i.uv) \times i.col $$
    [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vec_add(v1, v2):
    return [v1[i] + v2[i] for i in range(len(v1))]

def vec4(x, y, z, w):
    return [x, y, z, w]

def vec2(x, y):
    return [x, y]

def mat_mul(mat, vec):
    return [sum(mat[i][j] * vec[j] for j in range(4)) for i in range(4)]

def vertex_shader(pos, uv, size, col):
    return {'pos': pos, 'uv': uv, 'size': size, 'col': col}

def geometry_shader(vs_out):
    cor_loc = mat_mul(UNITY_MATRIX_MVP, vs_out['pos'])
    dx = vs_out['size']
    dy = vs_out['size'] * (_ScreenParams[0] / _ScreenParams[1])
    output = []
    corners = [(-dx, dy), (dx, dy), (-dx, -dy), (dx, -dy)]
    uvs = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for i, (ox, oy) in enumerate(corners):
        v = {'pos': vec_add(cor_loc, vec4(ox, oy, 0, 0)),
             'uv': vec2(uvs[i][0], uvs[i][1]),
             'col': vs_out['col']}
        output.append(v)
    output.append({'restart_strip': True})
    return output

def fragment_shader(gs_out):
    return tex2d(_Sprite, gs_out['uv']) * gs_out['col']
```

**Edge Cases and Pitfalls:**
*   **Aspect Ratio Distortion:** The $dy$ calculation uses the screen aspect ratio ($\_ScreenParams.x / \_ScreenParams.y$) to maintain square sprites in screen space, while $dx$ does not, which creates rectangular quads if not handled consistently [S1, unofficial].
*   **Topology Mismatch:** The rendering code may use `MeshTopology.LineStrip` with `Graphics.DrawProcedural`, but the GS generates quads/triangles, requiring a topology correction to `MeshTopology.TriangleStrip` or `TriangleList` [S1, unofficial].
*   **Texture Atlas Interpolation:** When using a texture atlas, a single integer tracks the current atlas texture index, which is interpolated with the next texture index to create smooth animation transitions [S2, unofficial].

## Subtopics

### [Geometry Shader Instancing](12567-geometry-shader-instancing.md)
Amplifies point primitives into surfels or voxels and instances them on the GPU using the programmable Geometry Shader unit. It solves the problem of efficiently rendering large point clouds without CPU-side mesh generation, offering an alternative to hardware-controlled instancing pipelines by keeping the geometry description in a user-defined shader program. Unlike hardware instancing, which relies on fixed-function repetition, this method performs object, world, view, and projection transformations programmatically within the geometry stage. Choose it when programmatic control over geometry transformations is preferred over fixed-function repetition.

### [GPU-based SPH Simulation with Adaptive Sampling](21092-gpu-based-sph-simulation-with-adaptive-sampling.md)
Implements Smoothed Particle Hydrodynamics (SPH) on the GPU by inverting the standard gathering computation into a distribution process, effectively treating particle interactions as 3D splatting. It solves the parallelization bottleneck of neighbor searches by mapping particles to a 3D grid (bucket space) and accumulating contributions via texture storage, enabling adaptive sampling (splitting and merging) directly within the rendering pipeline. Unlike gathering methods that require explicit neighbor lists, this approach leverages the GPU's rasterization and fragment accumulation capabilities to handle density and force calculations in parallel. Choose it when parallel neighbor searches and adaptive sampling are required without explicit neighbor lists.

## Operating characteristics
*   **Performance:** A single draw call per particle type enables distance-based culling [S2, unofficial].
*   **Strengths:** No CPU-side mesh generation is required [S1, unofficial].
*   **Limitations:** Aspect ratio distortion occurs if $dy$ is not scaled consistently with $dx$ [S1, unofficial]. A topology mismatch may occur if `MeshTopology.LineStrip` is used with `Graphics.DrawProcedural` while the GS outputs quads/triangles [S1, unofficial].
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
Not given in the sources. [G]

## Sources
[S1] kristofe/UnityGPUMarchingCubes, https://github.com/kristofe/UnityGPUMarchingCubes, fetched 2026-10-26 (unofficial)
[S2] rpereira-dev/CubeEngine, https://github.com/rpereira-dev/CubeEngine, fetched 2026-10-27 (unofficial)

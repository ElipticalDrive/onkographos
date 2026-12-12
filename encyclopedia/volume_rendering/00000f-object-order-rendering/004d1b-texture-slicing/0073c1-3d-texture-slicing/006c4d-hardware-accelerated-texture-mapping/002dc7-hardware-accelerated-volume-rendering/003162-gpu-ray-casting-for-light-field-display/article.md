# GPU Ray Casting for Light Field Display

Also called: Direct Volume Rendering on Light Field Display, Interactive Light Field Volume Rendering, MCOP Ray Casting with Adaptive Mipmap Level Selection, MCOP projection, Multi-viewer 3D Volume Rendering

## Overview
GPU Ray Casting for Light Field Display is a direct volume rendering method designed for interactive light field displays, computing rays from projector positions through screen pixels into the volume using Multi-Camera Optical Projection (MCOP) [S1]. It sets itself apart from standard ray casting by explicitly modeling the projector geometry to avoid interpolation errors inherent in vertex attribute interpolation, and from traditional multiview technologies by providing a fully continuous perceived image rather than discrete viewing zones [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume data stored in a 4-component 3D texture (RGB: precomputed gradient, A: voxel value); a 1D RGBA lookup table; projector position $E_w$; virtual observer parameters $V_d$ (distance) and $V_h$ (height); model-view matrix; proxy geometry vertices.
*   **Outputs:** Final color and opacity per fragment.

**Data Structures:**
*   `ray_t`: Struct containing `org` (float3), `dir` (float3), and `len` (float).
*   `fragment_out`: Struct containing `color` (float4).
*   **Volume Texture:** Single 4-component texture. RGB channels store unscaled precomputed gradients; A channel stores voxel values [S1].
*   **Lookup Table:** 1D RGBA texture for interactively modifiable transfer functions [S1].

**Steps:**
1.  **Proxy Geometry Setup:** Use a coarsely tessellated (8x8 quads) slightly enlarged bounding volume as proxy geometry [S1].
2.  **Vertex Shader MCOP Projection:** Stream proxy vertices through a vertex shader performing MCOP projection. Pass normalized and unnormalized projected coordinates to the fragment stage [S1]. Standard fixed-function pipeline interpolation is avoided because MCOP cannot be recast into a traditional homogeneous matrix, and linear interpolation of vertex attributes produces incorrect per-pixel ray parameters [S1].
3.  **Ray Origin Computation:** In the fragment shader, receive the unnormalized projected position $S$ (screen pixel position in display reference frame) [S1].
4.  **Ray Direction Calculation:** Compute ray direction $d$ using MCOP projection parameterized by emitter $E$ and virtual viewer $V$:
    $$ d = \left[ \frac{S_x - E_x}{E_z}, \frac{S_y - V_y}{V_z}, -1 \right] $$
    where $E = (E_x, E_y, E_z)$ is the projector position and $V$ defines the virtual viewer [S1].
5.  **Coordinate Transformation:** Transform the infinite ray defined by $S$ and $d$ into local volume coordinates (coincident with texture coordinates) by applying the world-to-texture homogeneous transform matrix (stored in the OpenGL model-view register) [S1].
6.  **Ray Clipping and Validation:** Clip the line against the unit box to compute ray entry point and integration lengths. If the length is null (or less than epsilon), discard the fragment as invalid [S1].
7.  **Ray Marching Loop:** Step through the ray in a loop, performing volume resampling and compositing until the volume is exited or full opacity is reached. Match resampling and integration kernels with the actual representable voxel size based on depth-dependent spatial resolution [S1].
8.  **Mipmap Level Selection:** Store the volume texture in a Mipmap pyramid. Access it using `tex3Dlod`. At each sampling step, compute the depth $z$ of the current sample by transforming its position in texture space to world (screen-aligned) space using a single dot product for the z-coordinate. Choose the coarsest mipmap level $l$ with a sufficiently small voxel size:
    $$ l = \text{median}(0, L_{max}, \lfloor \log_2 \frac{s(z)}{v_0} \rfloor) $$
    where $s(z)$ is the variable step-size, $L_{max}$ is the maximum available Mipmap level, and $v_0$ is the voxel size at the finest Mipmap level [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Uniforms
Ew: float3          # Projector position
Vd: float           # Virtual observer distance
Vh: float           # Virtual observer height
log2V: float        # log2 of voxel size
DL: float           # Step size
S0: float           # Screen pixel size
tanPhi: float       # Angular spread factor
mv_inv: float4x4    # Inverse model-view matrix

struct ray_t:
    org: float3
    dir: float3
    len: float

struct fragment_out:
    color: float4

def ray_at_xy(x: float, y: float) -> ray_t:
    # Compute ray passing through pixel in world coords
    ray_o = float4(x, y, 0, 0)
    ray_d = float4(-(Ew.x - x) / Ew.z, (Vh - y) / Vd, -1, 0)
    
    # Transform from world to texture coordinates
    tex_o = mul(mv_inv, ray_o).xyz
    tex_e = mul(mv_inv, ray_o + ray_d).xyz
    
    # Clip ray to volume box
    dir = normalize(tex_e - tex_o)
    tmin_tmax = clip_to_unit_box(tex_o, dir)
    
    result = ray_t()
    result.org = tex_o + dir * tmin_tmax.x
    result.len = tmin_tmax.y - tmin_tmax.x
    result.dir = dir
    return result

def fragment_shader(Qw: float2) -> fragment_out:
    OUT = fragment_out()
    
    # Compute ray in tex coords
    ray = ray_at_xy(Qw.x, Qw.y)
    
    if ray.len < Epsilon:
        discard()
    else:
        # Ray composition
        delta_dir = ray.dir * DL
        N = int(ray.len / DL)
        uvw = ray.org
        I = float3(0, 0, 0)
        a = 0.0
        
        for i in range(N):
            if a >= a_max:
                break
                
            # Find distance from screen
            z = abs(dot(glstate.matrix.modelview[0][2], float4(uvw.xyz, 1.0)))
            
            # Compute mipmap level and sample texture
            mipmap_l = log2(S0 + 2 * tanPhi * z) - log2V
            gggv = mipmap_value(uvw.xyz, mipmap_l)
            
            # Apply transfer function and shading to get C_i and a_i
            # Implementation details omitted in source code
            C_i = ...
            a_i = ...
            
            # Accumulation and stepping
            I = I + (1.0 - a) * C_i
            a = a + (1.0 - a) * a_i
            uvw += delta_dir
            
        OUT.color = float4(I, a)
    return OUT
```

**Parameters:**
*   `Ew`: Projector position [S1].
*   `Vd`: Virtual observer distance [S1].
*   `Vh`: Virtual observer height [S1].
*   `log2V`: Log2 of voxel size [S1].
*   `DL`: Step size [S1].
*   `S0`: Screen pixel size [S1].
*   `tanPhi`: Angular spread factor [S1].
*   Proxy Tessellation: 8x8 quads [S1].

**Edge Cases and Pitfalls:**
*   **Vertex Attribute Interpolation Error:** Standard interpolation does not produce correct per-pixel ray parameter values due to the non-homogeneous nature of MCOP. This is handled by computing projections in the vertex shader using proxy geometry [S1].
*   **Tile Misalignment Artifacts:** When objects are moved with a too-slow refresh rate, misalignment between tiles can become visible because the 96 display projectors are updated in batches of 16 [S1].
*   **Out of Bounds:** If ray length is less than epsilon, the fragment is discarded [S1].

## Subtopics

### MCOP Projection
A projection model that parameterizes rays by emitter and virtual viewer positions, ensuring continuous perceived images unlike discrete multiview technologies [S1].

### Depth-Dependent Mipmap Sampling
A technique where mipmap levels are selected based on the distance from the screen to match the resampling kernel with the actual representable voxel size [S1].

## Operating characteristics
*   **Time Complexity:** High computational load due to millions of rays propagated for hundreds of steps. Performance is limited by single GPU volume renderer speed at full resolution (1 ray/pixel, 1 sample/voxel) [S1].
*   **Memory Complexity:** Requires storage for the 3D volume texture (4 components) and a 1D lookup table [S1].
*   **Measured Performance:** To improve interactive frame rates, the sampling rate is lowered during interaction by reducing pixel count (2.5mm precision on screen) and doubling the integration step-size [S1].
*   **Strengths:** Provides a fully continuous perceived image, allowing users to exploit accommodation, stereo, and motion parallax. Specular highlights correctly follow the recording camera’s viewpoint [S1].
*   **Limitations:** Single GPU performance bottleneck at full resolution; tile misalignment artifacts if refresh rate is too slow relative to object movement [S1].
*   **When to use:** Interactive light field displays requiring continuous 3D volume visualization.
*   **When not to use:** Static displays or scenarios where discrete viewing zones are acceptable and GPU resources are severely constrained.

## Background
The method was introduced by Agus et al. in 2008 as a GPU-accelerated direct volume rendering technique for interactive light field displays [S1]. It addresses the limitations of contemporary multiview technologies that force users into fixed positions due to abrupt view-image changes when crossing discrete viewing zones [S1]. The approach builds on the principles of hardware-accelerated volume rendering, specifically leveraging proxy geometry and texture slicing concepts adapted for the MCOP projection model [S1].

## Sources
[S1] GPU Accelerated Direct Volume Rendering on an Interactive Light Field Display, https://doi.org/10.1111/j.1467-8659.2008.01120.x, fetched 2026-10-29

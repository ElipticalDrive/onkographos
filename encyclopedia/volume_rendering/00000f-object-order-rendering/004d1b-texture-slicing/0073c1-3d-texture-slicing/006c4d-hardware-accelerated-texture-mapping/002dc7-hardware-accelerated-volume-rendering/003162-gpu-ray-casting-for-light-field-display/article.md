# GPU Ray Casting for Light Field Display

Also called: Direct Volume Rendering on Light Field Display, Interactive Light Field Volume Rendering, MCOP Ray Casting with Adaptive Mipmap Level Selection, MCOP projection, Multi-viewer 3D Volume Rendering

## Overview
GPU Ray Casting for Light Field Display is a direct volume rendering technique designed for interactive light field displays that computes rays from projector positions through screen pixels into the volume using Multi-Camera Optical Projection (MCOP) [S1]. It sets itself apart from standard ray casting by using a coarsely tessellated proxy geometry to compute correct per-pixel ray parameters in the vertex shader, avoiding interpolation errors inherent in standard fixed-function pipelines, and employs depth-dependent mipmap level selection to match sampling rates to spatial resolution [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volumetric data stored in a 3D texture (RGB: precomputed gradient, A: voxel value) [S1]; 1D RGBA lookup table for transfer functions [S1]; MCOP parameters: Projector position $E_w$ (float3), Virtual observer distance $V_d$ (float), Virtual observer height $V_h$ (float) [S1]; Rendering parameters: Step size $DL$ (float), Screen pixel size $S_0$ (float), Angular spread factor $\tan\Phi$ (float), Log2 of finest voxel size $\log_2 V$ (float) [S1]; Model-view inverse matrix $M_{v}^{-1}$ and model-view matrix $M_{v}$ [S1].
*   **Outputs:** Final color and accumulated opacity per fragment [S1].

**Data Structures:**
*   `ray_t`: Struct containing `org` (float3), `dir` (float3), `len` (float) [S1].
*   `fragment_out`: Struct containing `color` (float4) [S1].

**Numbered Steps:**
1.  **Proxy Geometry Setup:** Render a coarsely tessellated proxy (8x8 quads) of a slightly enlarged bounding volume [S1].
2.  **Vertex Shader Projection:** For each vertex, compute the MCOP projection to determine the screen pixel position $S$ in the display reference frame [S1]. Pass normalized and unnormalized projected coordinates to the fragment stage [S1].
3.  **Ray Origin and Direction Computation:** In the fragment shader, receive the unnormalized projected position $S$ [S1]. Compute the ray direction $\vec{d}$ using MCOP parameters:
    $$ \vec{d} = \left[ \frac{S_x - E_x}{E_z}, \frac{S_y - V_y}{V_z}, -1 \right] $$
    where $E = (E_x, E_y, E_z)$ is the projector position and $V = (V_x, V_y, V_z)$ represents virtual viewer parameters (derived from $V_d, V_h$) [S1].
4.  **Coordinate Transformation:** Transform the ray from world coordinates to local volume (texture) coordinates using the inverse model-view matrix $M_{v}^{-1}$ [S1].
5.  **Ray Clipping:** Clip the ray against the unit box to find entry distance $t_{min}$ and exit distance $t_{max}$ [S1]. If the ray length $t_{max} - t_{min}$ is null or less than epsilon, discard the fragment [S1].
6.  **Initialization:** Initialize accumulated color $I = (0,0,0)$, accumulated opacity $a = 0.0$, current position $uvw = \text{entry point}$, and step vector $\Delta \vec{dir} = \vec{dir} \cdot DL$ [S1]. Compute total steps $N = \lfloor \text{len} / DL \rfloor$ [S1].
7.  **Ray Marching Loop:** Iterate $i$ from 0 to $N$ while $a < a_{max}$ (threshold, e.g., 0.95) [S1]:
    a.  **Mipmap Level Selection:** Compute depth $z$ from the screen by transforming the current sample position $uvw$ to world space and taking the dot product with the third row of the model-view matrix: $z = | \vec{m}_{2} \cdot (uvw, 1) |$, where $\vec{m}_{2}$ corresponds to `glstate.matrix.modelview[0][2]` in GLSL [S1]. Compute mipmap level $l$:
        $$ l = \text{median}\left(0, L_{max}, \left\lfloor \log_2 \frac{s(z)}{v_0} \right\rfloor \right) $$
        where $s(z)$ is the variable step size ($S_0 + 2 \tan\Phi \cdot z$), $v_0$ is the finest voxel size, and $L_{max}$ is the maximum mipmap level [S1]. The source code snippet uses: `mipmap_l = log2(S0 + 2*tanPhi*z) - log2V` [S1].
    b.  **Sampling:** Sample the 3D texture at $uvw$ using the computed mipmap level $l$ via `tex3Dlod` or equivalent, retrieving color $C_i$ and opacity $\alpha_i$ [S1].
    c.  **Compositing:** Update accumulated color and opacity using front-to-back compositing:
        $$ I = I + (1.0 - a) \cdot C_i $$
        $$ a = a + (1.0 - a) \cdot \alpha_i $$
        [S1].
    d.  **Step:** Advance position: $uvw = uvw + \Delta \vec{dir}$ [S1].
8.  **Output:** Return the final accumulated color and opacity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def clip_to_unit_box(origin, direction):
    """Clips a ray against the [0,1]^3 unit box. Returns (tmin, tmax)."""
    tmin = -math.inf
    tmax = math.inf
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < 0.0 or origin[i] > 1.0:
                return 0.0, 0.0
            continue
        t1 = (0.0 - origin[i]) / direction[i]
        t2 = (1.0 - origin[i]) / direction[i]
        t_enter = min(t1, t2)
        t_exit = max(t1, t2)
        if t_enter > tmin: tmin = t_enter
        if t_exit < tmax: tmax = t_exit
        if tmin > tmax: return 0.0, 0.0
    if tmax < 0.0: return 0.0, 0.0
    if tmin < 0.0: tmin = 0.0
    return tmin, tmax

def texture_3d_lod(uvw, level):
    """Hardware 3D texture lookup with mipmap level. Returns RGBA."""
    # Standard hardware intrinsic [G]
    return (0.5, 0.5, 0.5, 0.5)

def ray_cast(ray_o, ray_d, mv_inv, mv, DL, S0, tanPhi, log2V, a_max=0.95):
    """
    Ray casting loop for light field display.
    ray_o, ray_d: World space ray origin and direction.
    mv_inv: Inverse model-view matrix (world to texture coords).
    mv: Model-view matrix (for depth calculation).
    """
    # Transform ray to texture coordinates [0,1]^3
    def transform_point(p, mat):
        return (
            mat[0][0]*p[0] + mat[0][1]*p[1] + mat[0][2]*p[2] + mat[0][3],
            mat[1][0]*p[0] + mat[1][1]*p[1] + mat[1][2]*p[2] + mat[1][3],
            mat[2][0]*p[0] + mat[2][1]*p[1] + mat[2][2]*p[2] + mat[2][3]
        )
    
    tex_o = transform_point(ray_o, mv_inv)
    tex_e = transform_point((ray_o[0]+ray_d[0], ray_o[1]+ray_d[1], ray_o[2]+ray_d[2]), mv_inv)
    
    dir_norm = tuple((tex_e[i] - tex_o[i]) / math.sqrt(sum((tex_e[j]-tex_o[j])**2 for j in range(3))) for i in range(3))
    tmin, tmax = clip_to_unit_box(tex_o, dir_norm)
    
    if tmax <= tmin:
        return (0.0, 0.0, 0.0, 0.0)
        
    ray_len = tmax - tmin
    if ray_len < 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
        
    org = tuple(tex_o[i] + dir_norm[i] * tmin for i in range(3))
    delta_dir = tuple(dir_norm[i] * DL for i in range(3))
    N = int(ray_len / DL)
    
    uvw = list(org)
    I = [0.0, 0.0, 0.0]
    a = 0.0
    
    # Third row of model-view matrix for z-calc (GLSL: glstate.matrix.modelview[0][2])
    mv_row2 = mv[2] 
    
    for i in range(N):
        if a >= a_max:
            break
            
        # Compute depth z
        z = abs(mv_row2[0]*uvw[0] + mv_row2[1]*uvw[1] + mv_row2[2]*uvw[2] + mv_row2[3])
        
        # Mipmap level
        mipmap_l = math.log2(S0 + 2 * tanPhi * z) - log2V
        mipmap_l = max(0.0, min(mipmap_l, 8.0)) # Clamp to typical L_max [G]
        
        # Sample texture
        sample = texture_3d_lod(uvw, mipmap_l)
        C_i = sample[:3]
        alpha_tex = sample[3]
        
        # Apply transfer function and shading [G]
        # Standard implementation: scale gradient for shading, map alpha value
        C_i = tuple(c * 255.0 for c in C_i)
        a_i = alpha_tex
        
        # Front-to-back compositing
        factor = (1.0 - a) * a_i
        I = [I[j] + factor * C_i[j] for j in range(3)]
        a += factor
        
        # Step
        uvw = [uvw[j] + delta_dir[j] for j in range(3)]
        
    return tuple(I + [a])
```

**Parameters:**
*   $E_w$: Projector position (float3) [S1].
*   $V_d$: Virtual observer distance (float) [S1].
*   $V_h$: Virtual observer height (float) [S1].
*   $\log_2 V$: Log2 of voxel size (float) [S1].
*   $DL$: Step size (float) [S1].
*   $S_0$: Screen pixel size (float) [S1].
*   $\tan\Phi$: Angular spread factor (float) [S1].
*   Proxy Tessellation: 8x8 quads [S1].

**Edge Cases and Pitfalls:**
*   **Vertex Attribute Interpolation Error:** Standard linear interpolation of vertex attributes does not produce correct per-pixel ray parameters for MCOP projection because the projection cannot be recast into a traditional homogeneous matrix and long lines appear curved [S1]. This is mitigated by using the proxy geometry and computing projections in the vertex shader [S1].
*   **Tile Misalignment:** If the refresh rate is too slow, misalignment between tiles becomes visible because the 96 display projectors are updated in batches of 16 [S1].
*   **Out of Bounds:** If the clipped ray length is null or less than epsilon, the fragment is discarded [S1].
*   **Depth-Dependent Resolution:** The sampling kernel must match the actual representable voxel size based on depth to avoid aliasing or blurring [S1].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot P)$, where $N$ is the number of samples per ray and $P$ is the number of pixels (projectors) [S1]. Performance is limited by the high number of rays (millions) and steps required for full resolution [S1].
*   **Memory Complexity:** $O(V)$ for the 3D volume texture and $O(L)$ for the 1D lookup table, where $V$ is the volume size and $L$ is the lookup table size [S1].
*   **Measured Performance:** At full resolution (1 ray/pixel, 1 sample/voxel), performance is insufficient for interactive frame rates due to the millions of rays [S1]. Interactive rates are achieved by lowering the sampling rate (reducing pixel count to 2.5mm precision and doubling step size) [S1].
*   **Strengths:** Provides a fully continuous perceived image for multiple viewers, unlike discrete multiview technologies [S1]. Correctly handles parallax and accommodation cues [S1].
*   **Limitations:** Single GPU performance bottleneck at full resolution [S1]. Tile misalignment artifacts if refresh rate is low [S1].
*   **When to use:** Interactive light field displays requiring continuous multi-view volume rendering [S1].
*   **When not to use:** Static single-view rendering where simpler ray casting suffices, or hardware without sufficient GPU compute power for millions of rays [S1].

## Background
*   **Origin:** Proposed by Agus et al. in 2008 [S1].
*   **History:** Developed to address the limitations of contemporary multiview technologies that force users into fixed positions due to abrupt view-image changes [S1]. It builds on GPU-accelerated volume rendering techniques [S1].
*   **Usage:** Used in interactive light field displays, such as the Chameleon system, for rendering datasets like Visible Human head and rotational angiography [S1].

## Sources
[S1] GPU Accelerated Direct Volume Rendering on an Interactive Light Field Display, https://doi.org/10.1111/j.1467-8659.2008.01120.x, fetched 2026-10-29

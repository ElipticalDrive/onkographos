# Layered Volume Rendering with Light Propagation

Also called: Layer-based volumetric ray marching, Plane-sweep volume rendering

## Overview
Layered Volume Rendering with Light Propagation is a compute-shader-based technique that renders volumetric data by processing a stack of parallel planes (layers) rather than sampling along continuous view rays through a 3D volume [S1, unofficial]. It decouples the propagation of light transport (irradiance and direction) from the accumulation of view-dependent color [S1, unofficial]. Unlike standard ray casting which integrates the rendering equation per pixel per step, this method propagates light buffers across layers, applying transfer functions and refraction gradients at each plane intersection, then accumulates the result into the final image buffer [S1, unofficial]. It is distinct from [Two-Pass Depth Ray Casting](3377-two-pass-depth-ray-casting.md) by using explicit parallel planes and from [Multi-layer Volume Ray Casting](9441-multi-layer-volume-ray-casting.md) by explicitly tracking and updating light direction vectors for refraction effects [S1, unofficial].

## How it works
The method operates in two main phases per frame: Light Propagation and Ray Propagation/Accumulation, executed as compute shaders iterating over a stack of $N$ parallel planes [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `ldb_in`: Light direction buffer (vec3), sampled at UV coordinates [S1, unofficial].
*   `lb_in`: Light color/irradiance buffer (vec3), sampled at previous light hit points [S1, unofficial].
*   `vpb_in`: View position buffer (vec3), world space positions of view rays [S1, unofficial].
*   `vdb_in`: View direction buffer (vec3), normalized view ray directions [S1, unofficial].
*   `cb_in`: Color buffer (vec4), accumulated color and alpha from previous layers [S1, unofficial].
*   `mb_in`: Material buffer (vec4), accumulated material properties (tint/opacity) [S1, unofficial].
*   `volume_density`: 3D texture or 2D slice texture containing density values [S1, unofficial].
*   `volume_transfer`: 2D texture mapping `(density_in, density_prev)` to `alpha` [S1, unofficial].
*   `medium_transfer`: 2D texture mapping `(density_in, density_prev)` to `tint` (vec3) and `material_weight` (float) [S1, unofficial].
*   `ubo`: Uniform buffer object containing:
    *   `plane_pixel_size`: World units per pixel on the plane [S1, unofficial].
    *   `distance_between_planes`: Constant Z-distance $\Delta z$ between consecutive layers [S1, unofficial].
    *   `lightVSPos`: View-space position of the light source [S1, unofficial].
    *   `light_color`: View-space color/intensity of the light source [S1, unofficial].
    *   `plane_count`: Total number of layers $N$ [S1, unofficial].
    *   `middle_of_front_plane_vs.z`: Z-coordinate of the front plane in view space [S1, unofficial].

**Outputs:**
*   `lb_out`: Updated light color buffer [S1, unofficial].
*   `ldb_out`: Updated light direction buffer [S1, unofficial].
*   `cb_out`: Final accumulated color/alpha buffer [S1, unofficial].
*   `mb_out`: Final accumulated material buffer [S1, unofficial].
*   `vpb_out`: Next view position buffer [S1, unofficial].
*   `vdb_out`: Next view direction buffer [S1, unofficial].

### Data Structures
Buffers are accessed via `imageLoad`/`imageStore` using `ivec2` pixel coordinates derived from `gl_GlobalInvocationID` [S1, unofficial].
*   **Light Buffers (`lb`, `ldb`):** Store irradiance and direction for light transport [S1, unofficial].
*   **View Buffers (`vpb`, `vdb`):** Store the current intersection point and direction of the view ray on the current plane [S1, unofficial].
*   **Accumulation Buffers (`cb`, `mb`):** Store the integrated color and material properties [S1, unofficial].
*   **Transfer Functions:** 2D textures sampled with density pairs [S1, unofficial].

### Numbered Steps
1.  **Coordinate Calculation**: Compute UV coordinates from `gl_GlobalInvocationID`. Calculate the current layer's Z-coordinate in view space: $z_{current} = z_{front} - \text{layer\_index} \cdot \Delta z$, where $z_{front}$ is `ubo.middle_of_front_plane_vs.z` and $\Delta z$ is `ubo.distance_between_planes` [S1, unofficial].
2.  **Light Propagation Intersection**: Sample the current light direction $\mathbf{L}_{dir}$ from `ldb_in` at the current UV. Intersect a ray starting at $(0.5, 0.5, z_{current} + \Delta z)$ with direction $-\mathbf{L}_{dir}$ against the plane at $z_{current}$ to find the hit point $\mathbf{P}_{prev}$ on the current plane [S1, unofficial].
3.  **Light Propagation Sampling & Averaging**: Sample the light color $\mathbf{L}_{prev}$ from `lb_in` at $\mathbf{P}_{prev}.xy$. Sample `ldb_in` at $\mathbf{P}_{prev}.xy$ and apply 4-tap averaging to the light direction: $\mathbf{L}_{dir, avg} = 0.5 \cdot \mathbf{L}_{center} + 0.125 \cdot (\mathbf{L}_{N} + \mathbf{L}_{S} + \mathbf{L}_{E} + \mathbf{L}_{W})$. Normalize $\mathbf{L}_{dir, avg}$. If $\|\mathbf{L}_{dir, avg}\| < 10^{-6}$, set $\mathbf{L}_{dir, avg} = (0, 0, 1)$ [G] to prevent NaNs [S1, unofficial].
4.  **Irradiance Scaling**: Compute screen-space area factors for the current pixel and the previous hit point: $S_{curr} = \left| \frac{\partial u}{\partial x} \right| \cdot \left| \frac{\partial v}{\partial y} \right|$, $S_{prev} = \left| \frac{\partial u_{prev}}{\partial x} \right| \cdot \left| \frac{\partial v_{prev}}{\partial y} \right|$. Compute irradiance scaling factor $I$: $I = S_{prev} / S_{curr}$ if $S_{curr} > 10^{-8}$, else $1.0$ [S1, unofficial].
5.  **Transfer Function Application**: Convert UV and $\mathbf{P}_{prev}.xy$ to world positions at $z_{current}$ and $z_{current} + \Delta z$. Sample `volume_density` at both positions to get $\rho_{curr}$ and $\rho_{prev}$. Sample `volume_transfer` with `vec2(ρ_curr, ρ_prev)` to get $\alpha$. Sample `medium_transfer` with `vec2(ρ_curr, ρ_prev)` to get tint $\mathbf{T}$ and material weight $w$. Compute the transmitted light: $\mathbf{L}_{out} = \mathbf{L}_{prev} \cdot I \cdot (1.0 - \alpha) \cdot \mathbf{T}$. Clamp $\mathbf{L}_{out}$ to a minimum of `vec3(20.0)` [G]. Store $\mathbf{L}_{out}$ to `lb_out` [S1, unofficial].
6.  **Light Refraction Update**: Compute the midpoint in world space: $\mathbf{M}_{ws} = (\mathbf{P}_{curr, ws} + \mathbf{P}_{prev, ws}) \cdot 0.5$. Get the refraction gradient $\nabla \mathbf{L}$ (source calls it `ref_grad`) from the volume density gradient at $\mathbf{M}_{ws}$. Update the light direction for the next layer: $\mathbf{L}_{next} = \mathbf{L}_{prev} + \nabla \mathbf{L} \cdot \Delta z$. Normalize $\mathbf{L}_{next}$ and store to `ldb_out` [S1, unofficial].
7.  **Ray Propagation Setup**: Sample view position $\mathbf{V}_{pos}$ from `vpb_in` and direction $\mathbf{V}_{dir}$ from `vdb_in`. Convert $\mathbf{V}_{pos}$ to world space. Sample `cb_in` for $\mathbf{C}_{prev}$ and $\mathbf{A}_{prev}$. Sample `mb_in` for $\mathbf{M}_{prev}$. Sample `lb_in` for the light ID/color $\mathbf{I}_{light}$ [S1, unofficial].
8.  **Ray Propagation Intersection**: Intersect the view ray starting at $\mathbf{V}_{pos}$ with direction $-\mathbf{V}_{dir}$ against the plane at $z_{current} + \Delta z$ to get the previous view position $\mathbf{V}_{prev}$. Convert to world space [S1, unofficial].
9.  **Ray Propagation Shading**: Compute the volume gradient $\mathbf{N}$ at $\mathbf{V}_{pos, ws} + 0.5$. Let $\mathbf{V} = \text{normalize}(-\mathbf{V}_{dir})$. Compute light direction $\mathbf{L}_{dir} = \text{normalize}(\text{ubo.lightVSPos} - \mathbf{V}_{pos})$. Compute half-vector $\mathbf{H} = \text{normalize}(\mathbf{L}_{dir} + \mathbf{V})$. Compute specular term: $\text{spec} = \max(\mathbf{N} \cdot \mathbf{H}, 0.0)^{128.0}$. Compute specular intensity: $\mathbf{I}_{spec} = \text{ubo.light\_color} \cdot \text{spec} \cdot 0.05$. Compute material mask: $\text{mask} = \text{smoothstep}(0.0, 0.05, \rho_{curr})$ [S1, unofficial].
10. **Ray Propagation Accumulation**: Update color $\mathbf{C}_{curr}$ and alpha $\mathbf{A}_{curr}$: $\mathbf{C}_{curr} = \mathbf{C}_{prev} + (1.0 - \mathbf{A}_{prev}) \cdot \mathbf{M}_{prev} \cdot (\alpha \cdot \mathbf{I}_{light} + \mathbf{I}_{spec} \cdot \text{mask})$. $\mathbf{A}_{curr} = \mathbf{A}_{prev} + (1.0 - \mathbf{A}_{prev}) \cdot \alpha$. Update material buffer $\mathbf{M}_{curr}$: $\mathbf{M}_{curr} = \mathbf{M}_{prev} \cdot (1.0 - w) + \mathbf{M}_{prev} \cdot \mathbf{m}_{xyz} \cdot w$, where $\mathbf{m}_{xyz}$ and $w$ come from `medium_transfer` [S1, unofficial].
11. **Ray Propagation Refraction & Next Step**: Compute midpoint $\mathbf{M}_{ws} = (\mathbf{V}_{pos, ws} + \mathbf{V}_{prev, ws}) \cdot 0.5 + 0.5$. Get refraction gradient $\nabla \mathbf{V}$ (`vd_grad`). Update view direction: $\mathbf{V}_{next} = \mathbf{V}_{dir} + \nabla \mathbf{V} \cdot \Delta z$. Normalize $\mathbf{V}_{next}$. Intersect ray from $\mathbf{V}_{pos}$ with $\mathbf{V}_{next}$ against plane at $z_{current} - \Delta z$ to get $\mathbf{V}_{next\_pos}$ [S1, unofficial].
12. **Background Replacement**: If `layer_index == plane_count - 1` (last layer): Draw checkerboard background: $\text{scale} = 16$, $\text{check\_uv} = \mathbf{V}_{next\_pos, xy} \cdot \text{scale}$, $f = \text{mod}(\lfloor \text{check\_uv}_x \rfloor + \lfloor \text{check\_uv}_y \rfloor, 2.0)$, $\mathbf{C}_{bg} = \text{mix}(\text{vec3}(0.2), \text{vec3}(0.5), f)$. Blend background with accumulated color: $\mathbf{C}_{final} = \mathbf{C}_{curr} + (1.0 - \mathbf{A}_{curr}) \cdot \mathbf{C}_{bg}$. Set $\mathbf{A}_{curr} = 1.0$ [S1, unofficial].
13. **Output Storage**: Store $\mathbf{C}_{final}$ and $\mathbf{A}_{curr}$ to `cb_out`. Store $\mathbf{M}_{curr}$ to `mb_out`. Store $\mathbf{V}_{next\_pos}$ to `vpb_out`. Store $\mathbf{V}_{next}$ to `vdb_out` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def intersect_ray_plane(origin, direction, plane_z):
    # Intersect ray with horizontal plane at plane_z
    if abs(direction.z) < 1e-8:
        return origin  # Parallel to plane, fallback to origin
    t = (plane_z - origin.z) / direction.z
    return origin + direction * t

def compute_layer(uv, layer_index, ubo, textures, buffers):
    # 1. Coordinate Calculation
    z_current = ubo.middle_of_front_plane_vs.z - float(layer_index) * ubo.distance_between_planes
    
    # 2. Light Propagation Intersection
    ld_current = buffers['ldb_in'][uv].xyz
    lp_prev = intersect_ray_plane(vec3(0.5, 0.5, z_current + ubo.distance_between_planes), -ld_current, z_current)
    
    # 3. Light Propagation Sampling & Averaging
    L_prev = buffers['lb_in'][lp_prev.xy].xyz
    ld_prev_raw = buffers['ldb_in'][lp_prev.xy].xyz
    neighbors = [
        buffers['ldb_in'][lp_prev.xy + vec2(1, 0)].xyz,
        buffers['ldb_in'][lp_prev.xy + vec2(-1, 0)].xyz,
        buffers['ldb_in'][lp_prev.xy + vec2(0, 1)].xyz,
        buffers['ldb_in'][lp_prev.xy + vec2(0, -1)].xyz
    ]
    ld_avg = 0.5 * ld_prev_raw + 0.125 * (neighbors[0] + neighbors[1] + neighbors[2] + neighbors[3])
    ld_norm = normalize(ld_avg)
    if length(ld_norm) < 1e-6:
        ld_norm = vec3(0, 0, 1)
        
    # 4. Irradiance Scaling
    # Screen-space derivatives (GLSL intrinsics dFdx/dFdy)
    S_curr = abs(dFdx(uv.x)) * abs(dFdy(uv.y))
    S_prev = abs(dFdx(lp_prev.x)) * abs(dFdy(lp_prev.y))
    I = S_prev / S_curr if S_curr > 1e-8 else 1.0
    
    # 5. Transfer Function Application
    uv_ws = uv * ubo.plane_pixel_size
    lp_prev_ws = lp_prev.xy * ubo.plane_pixel_size
    rho_curr = textures['volume_density'].sample(uv_ws, z_current)
    rho_prev = textures['volume_density'].sample(lp_prev_ws, z_current + ubo.distance_between_planes)
    
    alpha = textures['volume_transfer'].sample(vec2(rho_curr, rho_prev)).x
    tint_data = textures['medium_transfer'].sample(vec2(rho_curr, rho_prev))
    tint = mix(vec3(1.0), tint_data.rgb, tint_data.a)
    
    L_out = L_prev * I * (1.0 - alpha) * tint
    L_out = max(L_out, vec3(20.0))
    buffers['lb_out'][uv] = L_out
    
    # 6. Light Refraction Update
    mid_ws = (uv_ws + lp_prev_ws) * 0.5
    # Compute refraction gradient from volume density (not given in sources)
    ref_grad = compute_refraction_gradient(mid_ws)
    ld_next = ld_norm + ref_grad * ubo.distance_between_planes
    ld_next = normalize(ld_next)
    buffers['ldb_out'][uv] = ld_next
    
    # 7. Ray Propagation Setup
    vp_current = buffers['vpb_in'][uv].xyz
    vd_current = buffers['vdb_in'][uv].xyz
    vp_ws = vp_current
    C_prev = buffers['cb_in'][uv].xyz
    A_prev = buffers['cb_in'][uv].w
    M_prev = buffers['mb_in'][uv].xyzw
    id_light = buffers['lb_in'][uv].xyz
    
    # 8. Ray Propagation Intersection
    vp_prev = intersect_ray_plane(vp_ws, -vd_current, z_current + ubo.distance_between_planes)
    vp_prev_ws = vp_prev
    
    # 9. Ray Propagation Shading
    # Compute volume gradient N (not given in sources)
    N = compute_volume_gradient(vp_ws + 0.5)
    V = normalize(-vd_current)
    L_dir = normalize(ubo.lightVSPos - vp_current)
    H = normalize(L_dir + V)
    spec = pow(max(dot(N, H), 0.0), 128.0)
    is_spec = ubo.light_color * spec * 0.05
    material_mask = smoothstep(0.0, 0.05, rho_curr)
    
    # 10. Ray Propagation Accumulation
    C_curr = C_prev + (1.0 - A_prev) * M_prev * (alpha * id_light + is_spec * material_mask)
    A_curr = A_prev + (1.0 - A_prev) * alpha
    M_curr = M_prev * (1.0 - tint_data.a) + M_prev * tint_data.xyz * tint_data.a
    
    # 11. Ray Propagation Refraction & Next Step
    mid_ws_ray = (vp_ws + vp_prev_ws) * 0.5 + 0.5
    # Compute refraction gradient for view direction (not given in sources)
    vd_grad = compute_refraction_gradient(mid_ws_ray)
    vd_next = vd_current + vd_grad * ubo.distance_between_planes
    vd_next = normalize(vd_next)
    vp_next = intersect_ray_plane(vp_ws, vd_next, z_current - ubo.distance_between_planes)
    
    # 12. Background Replacement
    if layer_index == ubo.plane_count - 1:
        scale = 16.0
        check_uv = vp_next.xy * scale
        f = mod(floor(check_uv.x) + floor(check_uv.y), 2.0)
        bg = mix(vec3(0.2), vec3(0.5), f)
        C_curr = C_curr + (1.0 - A_curr) * bg
        A_curr = 1.0
        
    # 13. Output Storage
    buffers['cb_out'][uv] = vec4(C_curr, A_curr)
    buffers['mb_out'][uv] = M_curr
    buffers['vpb_out'][uv] = vp_next
    buffers['vdb_out'][uv] = vd_next
```

### Parameters
*   `ubo.plane_pixel_size`: Pixel size of the rendering planes in world units.
*   `ubo.distance_between_planes`: Constant Z-distance between consecutive layers.
*   `ubo.lightVSPos`: View-space position of the light source.
*   `ubo.light_color`: View-space color/intensity of the light source.
Typical values: Not given in the sources.

### Edge Cases and Pitfalls
*   **Zero-length light direction**: If the normalized light direction after averaging has length $< 10^{-6}$, it is replaced with $(0, 0, 1)$ to prevent NaN propagation [S1, unofficial].
*   **Division by zero in irradiance scaling**: If $S_{curr} < 10^{-8}$, the irradiance factor $I$ is clamped to $1.0$ [S1, unofficial].
*   **Layer boundary handling**: On the last layer (`layer_index == plane_count - 1`), the accumulated alpha is forced to $1.0$ and a checkerboard background is blended in to prevent transparent edges [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot W \cdot H)$ where $N$ is the number of planes, and $W \times H$ is the resolution. Each pixel is processed once per plane.
*   **Memory Complexity**: $O(W \cdot H)$ for the buffers (light, view, color, material). The volume data is sampled on demand.
*   **Performance**: The method is efficient on GPUs due to parallel compute shader execution. It avoids the overhead of ray marching through empty space by using explicit planes.
*   **Strengths**: Handles refraction and specular highlights efficiently by propagating light directions. Decouples light transport from view accumulation.
*   **Limitations**: Requires pre-computed or explicit plane stack. Refraction approximation is local (gradient-based). Not suitable for highly anisotropic scattering without modification.
*   **When to use**: Real-time volumetric rendering with refraction and specular effects on GPU.
*   **When not to use**: Static volumes with simple absorption/emission where ray marching is sufficient, or when high-fidelity global illumination is required beyond local refraction.

## Background
This method is described in the source [S1, unofficial] as part of the `vis-magnus-2018` project. It represents a compute-shader implementation of layered volume rendering with explicit light propagation.

## Sources
[S1] GitThirteen/vis-magnus-2018, https://github.com/GitThirteen/vis-magnus-2018, fetched 2026-10-26 (unofficial)

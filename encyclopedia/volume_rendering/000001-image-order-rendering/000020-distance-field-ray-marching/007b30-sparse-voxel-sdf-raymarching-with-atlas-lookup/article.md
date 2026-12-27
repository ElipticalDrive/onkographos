# Sparse Voxel SDF Raymarching with Atlas Lookup

Also called: RaymarchAtlas, SDF Atlas Raymarching with Sub-Voxel Refinement

## Overview
Sparse Voxel SDF Raymarching with Atlas Lookup is a rendering technique that accelerates distance queries for sparse voxel Signed Distance Fields (SDFs) using a 3D lookup table (LUT) that maps voxel coordinates to atlas textures [S1, unofficial]. It achieves sub-voxel surface precision through multi-point sampling within the current voxel's bounds when the coarse distance estimate is near the surface threshold [S1, unofficial]. It differs from basic sphere tracing [21-distance-field-ray-marching.md] by refining the hit position via local sampling [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized); global volume bounds; SDF LUT texture (3D); SDF Atlas texture (3D); slot list buffer; material parameters (color, roughness, metallic); ambient occlusion parameters [S1, unofficial].
*   **Outputs:** Final pixel color (sRGB); hit distance; surface normal [S1, unofficial].

**Data Structures:**
1.  **SDF LUT Texture:** 3D texture, resolution $128 \times 128 \times 128$, format RGBA8, linear filtering, clamp-to-edge wrapping [S1, unofficial]. Stores indices pointing to slots in the atlas [S1, unofficial].
2.  **SDF Atlas Texture:** 3D texture, resolution $1024 \times 1024 \times 256$, format R8 (single channel), linear filtering, clamp-to-edge wrapping [S1, unofficial]. Stores distance values [S1, unofficial].
3.  **Slot List Buffer:** Shader storage buffer, size $128^3 \times 4$ bytes, dynamic usage [S1, unofficial]. Maps atlas slots to cell coordinates [S1, unofficial].
4.  **Ray Structure:**
    ```python
    class Ray:
        pos: list  # Current world position [x, y, z]
        dir: list  # Normalized direction vector [x, y, z]
    ```

**Parameters:**
*   `uVoxelSide.x`: World size of one voxel [S1, unofficial].
*   `uVoxelSide.y`: Inverse voxel size ($1 / \text{voxel\_size}$) [S1, unofficial].
*   `uVolumeExtent`: Dimensions of the volume in voxels [S1, unofficial].
*   `maxIters`: Maximum raymarching iterations (default 300 in optimized version, 70 in basic) [S1, unofficial].
*   `limit`: Coarse stopping threshold, typically $1.0 \times \text{uVoxelSide.x}$ [S1, unofficial].
*   `limitSubVoxel`: Sub-voxel refinement threshold (default 0.02) [S1, unofficial].
*   `ATLAS_SIZE`: Dimension of the atlas texture (e.g., 1024) [S1, unofficial].
*   `ATLAS_SLOTS`: Number of slots per atlas cell [S1, unofficial].

**Algorithm Steps:**

1.  **Ray Initialization:**
    Compute ray origin $\mathbf{o}$ and direction $\mathbf{d}$ from near and far clip planes:
    $$ \mathbf{o} = \frac{\mathbf{n}_{near}}{w_{near}}, \quad \mathbf{d} = \text{normalize}(\mathbf{n}_{far} - \mathbf{o}) $$
    Initialize `camRay.pos = o`, `totalDist = 0.0`, `finalDist = distToSceneLut(o)`, `iters = 0` [S1, unofficial].

2.  **Box Intersection:**
    Perform ray-box intersection against the global volume bounds defined by $\mathbf{b}_{min} = -\mathbf{b}_{max} = \frac{1}{2} \text{uVoxelSide.x} \times \text{uVolumeExtent}$ [S1, unofficial].
    Calculate `minZeroDist = clamp(testDistance.x, 0.0, abs(testDistance.x))` [S1, unofficial].
    If the ray intersects the box, set `camRay.pos = o + d * minZeroDist` and adjust `testDistance.y` (exit distance) by subtracting `minZeroDist` [S1, unofficial].

3.  **Main Raymarching Loop:**
    Loop while `iters < maxIters` AND `((finalDist > limit OR reenter) AND totalDist < testDistance.y)` [S1, unofficial].
    Inside the loop:
    a.  Set `reenter = false`.
    b.  Advance ray: `camRay.pos += finalDist * camRay.dir` [S1, unofficial].
    c.  Update `totalDist = distance(camRay.pos, enterPoint)` [S1, unofficial].
    d.  Query distance: `finalDist = distToSceneLut(camRay.pos)` [S1, unofficial].
    e.  **Sub-Voxel Refinement Check:** If `finalDist <= limit` AND `totalDist < testDistance.y`:
        i.  Calculate current voxel bounds:
            $$ \mathbf{b}_{min} = \lfloor \text{camRay.pos} \times \text{uVoxelSide.y} \rfloor \times \text{uVoxelSide.x} $$
            $$ \mathbf{b}_{max} = \mathbf{b}_{min} + \text{uVoxelSide.x} $$
        ii. Perform ray-box intersection against $\mathbf{b}_{min}$ and $\mathbf{b}_{max}$ to get entry/exit distances $t_n, t_d$ [S1, unofficial].
        iii. Convert world position to LUT coordinate: $\mathbf{c}_{lut} = \text{WorldToLutCoord}(\text{camRay.pos})$ [S1, unofficial].
        iv. Fetch atlas index: $I = \text{texelFetch}(\text{uSdfLutTexture}, \text{clamp}(\mathbf{c}_{lut}, \text{ivec3}(0), \text{ivec3}(\text{uVolumeExtent.x} - 1)), 0)$ [S1, unofficial].
        v.  If $I \neq \mathbf{1}$ (empty voxel):
            1.  Calculate slot index: $s = \text{NormCoordToIndex}(I.rgb)$ [S1, unofficial].
            2.  Calculate cell coordinate: $\mathbf{c}_{cell} = \text{GetCellCoordFromIndex}(s, \text{ATLAS\_SLOTS}) \times 8$ [S1, unofficial].
            3.  Calculate sampling distances:
                $$ \Delta = t_d - \max(0.0, t_n) $$
                $$ t_A = t_n + 0.0001 $$
                $$ t_B = t_d \times 0.0 $$
                $$ t_C = t_d \times 0.15 $$
                $$ t_D = t_d \times 0.25 $$
                Set `maxDist = t_D` [S1, unofficial].
            4.  Compute sample points:
                $$ \mathbf{p}_A = \text{camRay.pos} + t_A \mathbf{d}, \quad \mathbf{p}_B = \text{camRay.pos} + t_B \mathbf{d} $$
                $$ \mathbf{p}_C = \text{camRay.pos} + t_C \mathbf{d}, \quad \mathbf{p}_D = \text{camRay.pos} + t_D \mathbf{d} $$
            5.  Compute normalized offsets within the atlas cell (8x8x8 sub-grid):
                $$ \mathbf{off} = \text{clamp}(\lfloor \text{fract}(\mathbf{p} \times \text{uVoxelSide.y}) \times 8.0 \rfloor, 0.5, 7.5) $$
                (Repeat for $\mathbf{off}_A, \mathbf{off}_B, \mathbf{off}_C, \mathbf{off}_D$) [S1, unofficial].
            6.  Sample atlas at $\mathbf{c}_{cell} + \mathbf{off}$ normalized by `ATLAS_SIZE`, combine with distance values into `vec2` pairs, and find minimum distance pair:
                $$ \text{minDist} = \min(\min(d_A, d_B), \min(d_C, d_D)) $$
            7.  **Refinement Decision:**
                *   If $\text{minDist}.x \le -\text{limitSubVoxel}$: The surface is behind the ray segment. Set `finalDist = 0.0` (hit) [S1, unofficial].
                *   If $\text{minDist}.x \ge \text{limitSubVoxel}$: The surface is far ahead. Set `reenter = true`, `finalDist = \text{maxDist} + 0.0001` [S1, unofficial].
                *   Otherwise: Continue with `finalDist` from the LUT query [S1, unofficial].

4.  **Termination and Shading:**
    If `finalDist < limitSubVoxel` (hit detected):
    a.  Estimate normal using finite differences on the atlas:
        $$ \mathbf{n} = \text{estimateNormalAtlas}(\text{camRay.pos}) $$
    b.  Compute Ambient Occlusion (AO):
        $$ \text{AO} = \text{CalcAOAtlas}(\text{camRay.pos}, \mathbf{n}) $$
        (Sample 5 points along normal with increasing height $h_i$, accumulate occlusion, scale by 0.95 decay [S1, unofficial]).
    c.  Apply material:
        $$ \text{color} = \text{ApplyMaterial}(\text{camRay.pos}, \mathbf{d}, \mathbf{n}, \text{AO}) $$
    d.  Convert to sRGB and apply vignette:
        $$ \mathbf{uv}_2 = \mathbf{uv} \times (1.0 - \mathbf{uv}.yx) $$
        $$ \text{vig} = \text{smoothstep}(0.0, 0.75, \text{mix}(0.35, 1.0, (\mathbf{uv}_2.x \mathbf{uv}_2.y \times 13.0)^{0.35})) $$
        $$ \text{finalColor} = \text{color} \times \text{vig} $$
    Else (miss):
    $$ \text{finalColor} = \text{backgroundColor} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raymarch_atlas(ray_origin, ray_direction, volume_bounds, lut_texture, atlas_texture, slot_list, params):
    """
    ray_origin: list [x, y, z]
    ray_direction: list [x, y, z] (normalized)
    volume_bounds: dict {'min': list, 'max': list}
    lut_texture: function(coord) -> list [r, g, b, a]
    atlas_texture: function(coord) -> float
    slot_list: function(slot) -> list [x, y, z]
    params: dict containing uVoxelSide, uVolumeExtent, maxIters, limit, limitSubVoxel
    """
    # 1. Ray Initialization
    cam_ray_pos = ray_origin
    cam_ray_dir = ray_direction
    total_dist = 0.0
    final_dist = query_sdf_lut(cam_ray_pos, lut_texture, slot_list, params)
    iters = 0
    reenter = False
    
    # 2. Box Intersection with Global Volume
    t_n, t_d = ray_box_intersect(ray_origin, ray_direction, volume_bounds['min'], volume_bounds['max'])
    min_zero_dist = max(0.0, min(t_n, abs(t_n)))
    
    if t_n < t_d: # Intersection exists
        cam_ray_pos = [ray_origin[i] + ray_direction[i] * min_zero_dist for i in range(3)]
        t_d -= min_zero_dist
        enter_point = cam_ray_pos
    else:
        return params['background_color']

    # 3. Main Loop
    while iters < params['maxIters'] and ((final_dist > params['limit'] or reenter) and total_dist < t_d):
        reenter = False
        cam_ray_pos = [cam_ray_pos[i] + final_dist * cam_ray_dir[i] for i in range(3)]
        total_dist = math.dist(cam_ray_pos, enter_point)
        final_dist = query_sdf_lut(cam_ray_pos, lut_texture, slot_list, params)
        
        # Sub-voxel refinement
        if final_dist <= params['limit'] and total_dist < t_d:
            voxel_scale_inv = params['uVoxelSide']['y']
            voxel_scale = params['uVoxelSide']['x']
            
            b_min = [math.floor(cam_ray_pos[i] * voxel_scale_inv) * voxel_scale for i in range(3)]
            b_max = [b_min[i] + voxel_scale for i in range(3)]
            
            tn, td = ray_box_intersect(cam_ray_pos, cam_ray_dir, b_min, b_max)
            
            # Convert to LUT coord
            lut_coord = world_to_lut_coord(cam_ray_pos, params)
            lut_coord_clamped = [max(0, min(lut_coord[i], params['uVolumeExtent'][i] - 1)) for i in range(3)]
            
            fetched_index = lut_texture(lut_coord_clamped)
            
            if fetched_index[:3] != [1.0, 1.0, 1.0]: # Not empty
                slot_idx = norm_coord_to_index(fetched_index[:3])
                cell_coord = get_cell_coord_from_index(slot_idx, params['ATLAS_SLOTS']) * 8
                
                # Sampling distances
                diff = td - max(0.0, tn)
                t_a = tn + 0.0001
                t_b = td * 0.0
                t_c = td * 0.15
                t_d_sample = td * 0.25
                max_dist = t_d_sample
                
                # Sample points
                p_a = [cam_ray_pos[i] + t_a * cam_ray_dir[i] for i in range(3)]
                p_b = [cam_ray_pos[i] + t_b * cam_ray_dir[i] for i in range(3)]
                p_c = [cam_ray_pos[i] + t_c * cam_ray_dir[i] for i in range(3)]
                p_d = [cam_ray_pos[i] + t_d_sample * cam_ray_dir[i] for i in range(3)]
                
                # Offsets
                off_a = clamp([math.floor(math.fmod(p_a[i] * voxel_scale_inv, 1.0) * 8.0) for i in range(3)], 0.5, 7.5)
                off_b = clamp([math.floor(math.fmod(p_b[i] * voxel_scale_inv, 1.0) * 8.0) for i in range(3)], 0.5, 7.5)
                off_c = clamp([math.floor(math.fmod(p_c[i] * voxel_scale_inv, 1.0) * 8.0) for i in range(3)], 0.5, 7.5)
                off_d = clamp([math.floor(math.fmod(p_d[i] * voxel_scale_inv, 1.0) * 8.0) for i in range(3)], 0.5, 7.5)
                
                # Fetch distances from atlas
                d_a = atlas_texture(cell_coord + off_a)
                d_b = atlas_texture(cell_coord + off_b)
                d_c = atlas_texture(cell_coord + off_c)
                d_d = atlas_texture(cell_coord + off_d)
                
                # Find min
                min_dist = min(d_a, min(d_b, min(d_c, d_d)))
                
                if min_dist <= -params['limitSubVoxel']:
                    final_dist = 0.0 # Hit
                elif min_dist >= params['limitSubVoxel']:
                    reenter = True
                    final_dist = max_dist + 0.0001
                # Else: keep final_dist from LUT
                
    # 4. Shading
    if final_dist < params['limitSubVoxel']:
        normal = estimate_normal_atlas(cam_ray_pos, atlas_texture, params)
        ao = calc_ao_atlas(cam_ray_pos, normal, atlas_texture, params)
        color = apply_material(cam_ray_pos, cam_ray_dir, normal, ao, params)
        
        # Vignette
        uv = get_fragment_uv()
        uv2 = [uv[i] * (1.0 - uv[2-i]) for i in range(2)]
        vig = uv2[0] * uv2[1] * 13.0
        vig = vig ** 0.35
        vig = 0.35 + vig * 0.65
        vig = smoothstep(0.0, 0.75, vig)
        color = [c * vig for c in color]
        
        return linear_to_srgb(color)
    else:
        return params['background_color']

def query_sdf_lut(pos, lut_texture, slot_list, params):
    """
    Sources do not give the exact coarse distance calculation formula.
    This stub performs the LUT fetch and slot lookup as described.
    """
    coord = world_to_lut_coord(pos, params)
    coord_clamped = [max(0, min(coord[i], params['uVolumeExtent'][i] - 1)) for i in range(3)]
    index = lut_texture(coord_clamped)
    if index[:3] == [1.0, 1.0, 1.0]:
        return 1000000.0 # Empty
    slot = norm_coord_to_index(index[:3])
    cell = get_cell_coord_from_index(slot, params['ATLAS_SLOTS']) * 8
    # Coarse distance fetch placeholder
    return atlas_texture(cell + [4.0, 4.0, 4.0])

def estimate_normal_atlas(pos, atlas_texture, params):
    # Central finite differences on atlas
    h = 0.0001
    dx = atlas_texture([pos[i] + h if i == 0 else pos[i] for i in range(3)]) - atlas_texture([pos[i] - h if i == 0 else pos[i] for i in range(3)])
    dy = atlas_texture([pos[i] + h if i == 1 else pos[i] for i in range(3)]) - atlas_texture([pos[i] - h if i == 1 else pos[i] for i in range(3)])
    dz = atlas_texture([pos[i] + h if i == 2 else pos[i] for i in range(3)]) - atlas_texture([pos[i] - h if i == 2 else pos[i] for i in range(3)])
    mag = math.sqrt(dx*dx + dy*dy + dz*dz)
    return [dx/mag, dy/mag, dz/mag]

def calc_ao_atlas(pos, normal, atlas_texture, params):
    occ = 0.0
    sca = 1.0
    pos = [pos[i] + normal[i] * 0.01 for i in range(3)]
    for i in range(5):
        hr = 0.01 + 0.23 * i / 4.0
        aopos = [pos[i] + normal[i] * hr for i in range(3)]
        dd = atlas_texture(aopos)
        occ += -(dd - hr) * sca
        sca *= 0.95
    return max(0.0, min(1.0, 1.0 - 1.6 * occ))

def ray_box_intersect(origin, direction, bmin, bmax):
    t_n = -float('inf')
    t_d = float('inf')
    for i in range(3):
        if abs(direction[i]) > 1e-8:
            t1 = (bmin[i] - origin[i]) / direction[i]
            t2 = (bmax[i] - origin[i]) / direction[i]
            t_n = max(t_n, min(t1, t2))
            t_d = min(t_d, max(t1, t2))
        else:
            if origin[i] < bmin[i] or origin[i] > bmax[i]:
                return -1.0, -1.0
    return t_n, t_d

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)

def linear_to_srgb(color):
    return [max(0.0, min(1.0, c)) for c in color] # Simplified for brevity

def get_fragment_uv():
    return [0.5, 0.5] # Placeholder

def world_to_lut_coord(pos, params):
    return [pos[i] * params['uVoxelSide']['y'] for i in range(3)]

def norm_coord_to_index(rgb):
    return int(rgb[0] * 255) + int(rgb[1] * 255 * 256) + int(rgb[2] * 255 * 65536)

def get_cell_coord_from_index(slot, atlas_slots):
    return [slot % 8, (slot // 8) % 8, slot // 64]

def apply_material(pos, ray_dir, normal, ao, params):
    return [0.5, 0.5, 0.5] # Placeholder
```

## Subtopics

### Sparse Voxel Octree (SVO) Raymarching
Uses a hierarchical tree structure for memory efficiency. Choose when geometry is highly sparse and hierarchical traversal is preferred over texture-based indexing [G].

### Voxel DDA Raymarching
Traverses voxels using DDA algorithm. Choose for simple voxel grids without SDFs or when exact voxel boundaries are required [G].

### Gridhopping
Uses precomputed distance fields on a grid with hopping steps. Choose for uniform grids where texture sampling overhead is acceptable but traversal speed is critical [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of raymarching steps. Each step involves a LUT texture fetch and potentially an atlas fetch. Sub-voxel refinement adds a constant overhead (4 atlas samples) per hit candidate [S1, unofficial].
*   **Memory Complexity:** Dominated by the SDF LUT ($128^3 \times 4$ bytes) and Atlas ($1024^3 \times 256 \times 1$ byte) [S1, unofficial].
*   **Performance:** The atlas lookup accelerates distance queries, but texture filtering artifacts require careful offsetting (e.g., `+0.0001`) [S1, unofficial].
*   **Strengths:** Efficient memory usage for sparse data; sub-voxel precision improves visual quality; simple implementation using standard 3D textures [S1, unofficial].
*   **Limitations:** Sub-voxel refinement can produce artifacts and requires many iterations; texture filtering can cause inaccuracies; fixed atlas size may limit resolution or require complex packing logic [S1, unofficial].
*   **When to use:** Real-time rendering of sparse SDF scenes where memory bandwidth is a bottleneck and sub-voxel accuracy is desired [S1, unofficial].
*   **When not to use:** Dense volumes or when exact geometric precision without sampling artifacts is required [G].

## Background
The method originates from the SDFEditor project by David Gallardo, implemented as a real-time raymarching technique for sparse voxel SDFs [S1, unofficial]. It leverages 3D texture atlases to pack voxel data, a technique common in texture compression, adapted for spatial data structures in raymarching. The sub-voxel refinement strategy addresses the limitation of coarse voxel-based distance queries, which can miss thin surfaces or produce jagged edges [S1, unofficial].

## Sources
[S1] GitHub - Sondro/SDFEditor: Signed Distance Field CSG Editor, https://github.com/Sondro/SDFEditor, fetched 2026-11-16 (unofficial)

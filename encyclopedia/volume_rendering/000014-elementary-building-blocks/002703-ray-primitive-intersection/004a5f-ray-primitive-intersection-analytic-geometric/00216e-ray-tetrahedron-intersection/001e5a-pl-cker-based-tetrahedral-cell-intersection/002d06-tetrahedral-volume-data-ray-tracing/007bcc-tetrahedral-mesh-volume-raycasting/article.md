# Tetrahedral Mesh Volume Raycasting

Also called: GPU-based volume rendering of tetrahedral meshes, TetraMesh Volume Raycaster

## Overview
A GPU-based volume rendering technique for tetrahedral meshes that traverses the mesh in data space to perform front-to-back volume integration with optional shading and background blending [S1, unofficial]. It differs from grid-based raycasting by operating directly on unstructured simplicial data, and from implicit BVH tracing by using explicit face-to-face traversal logic rather than hierarchical acceleration structures [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   Vertex attributes: `position` (data space), `worldPosition` (world space), `tetraFaceId` (current face ID) [S1, unofficial].
    *   Fragment inputs (passed from vertex shader): `camPos`, `camPosData` (camera position in data space), `color`, `tetraFaceId` [S1, unofficial].
    *   Uniforms: `maxSteps` (default 20), `REF_SAMPLING_INTERVAL` (default 150.0), `opacityScaling`, `tfScalarScaling`, lighting parameters, transfer function texture, background texture/depth, and camera/matrix structs (`geometry`, `camera`) [S1, unofficial].
*   **Outputs:**
    *   `FragData0`: Final color with alpha [S1, unofficial].
    *   `gl_FragDepth`: Depth value [S1, unofficial].

**Data Structures**
*   **Tetrahedron:** Defined by 4 vertices (`v[0..3]`) and associated face normals/jacobian inverses for gradient computation [S1, unofficial].
*   **Face IDs:** A lookup table mapping each face of a tetrahedron to the face ID of the neighboring tetrahedron sharing that face, enabling traversal [S1, unofficial].

**Algorithm Steps**

1.  **Initialization:**
    *   Compute ray direction in data space: $\vec{r}_{dir} = \text{normalize}(\vec{p}_{pos} - \vec{p}_{camData})$ [S1, unofficial].
    *   Compute ray direction in world space: $\vec{r}_{dirW} = \text{normalize}(\vec{p}_{world} - \vec{p}_{camW})$ [S1, unofficial].
    *   Compute entry distance: $t_{entry} = \|\vec{p}_{pos} - \vec{p}_{camData}\|$ [S1, unofficial].
    *   Initialize $t_{total} = t_{entry}$, $t_{firstHit} = 1.0 \times 10^8$, $steps = 0$, $bgBlended = \text{false}$ [S1, unofficial].
    *   If background is available, sample background color and depth. Convert background depth to data space depth $t_{background}$ using `convertScreenPosToDataDepth`. If $t_{background} < t_{entry}$ or background alpha is zero, set $bgBlended = \text{true}$ [S1, unofficial].

2.  **Traversal Loop:**
    *   While `tetraFaceId > -1` AND `steps < maxSteps` AND `dvrColor.a < ERT_THRESHOLD`:
        a.  **Find Next Intersection:**
            *   Compute face normals and dot products $\vec{v}_{dir}[i] = \vec{r}_{dir} \cdot \vec{n}_i$ for each of the 4 faces [S1, unofficial].
            *   Compute distances to next intersections: $vt[i] = \frac{(\vec{v}_j - \vec{p}_{pos}) \cdot \vec{n}_i}{\vec{v}_{dir}[i]}$ [S1, unofficial].
            *   Ignore intersections with parallel or behind faces ($\vec{v}_{dir}[i] < 0$) by setting $vt[i] = \text{invalidDist}$ [S1, unofficial].
            *   Ignore self-intersection with the current face (`localFaceId`) by setting $vt[\text{localFaceId}] = \text{invalidDist}$ [S1, unofficial].
            *   Find the minimum distance $t_{min}$ and corresponding face ID `vface` [S1, unofficial].
        b.  **Subdivision:**
            *   Set number of sub-steps $N = 100$ [S1, unofficial].
            *   Calculate step size $t_{\Delta} = t_{min} / N$ [S1, unofficial].
        c.  **Integration Loop:**
            *   For $i = 1$ to $N$:
                i.  Interpolate scalar value $s = \text{mix}(prevScalar, scalar, i / N)$ [S1, unofficial].
                ii. Check for background intersection: If $t_{background}$ falls within $(t_{total} + (i-1)t_{\Delta}, t_{total} + i t_{\Delta}]$, blend background into `dvrColor` and set $bgBlended = \text{true}$ [S1, unofficial].
                iii. Sample transfer function: $\vec{c} = \text{sampleTF}(s)$ [S1, unofficial].
                iv. If $\vec{c}.a > 0$, set $t_{firstHit} = t_{total} + i \cdot t_{\Delta}$ if not already set [S1, unofficial].
                v.  Apply lighting if enabled: Compute world position and gradient, then apply lighting model [S1, unofficial].
                vi. Volume Integration: Calculate absorption $\alpha = 1.0 - (1.0 - \vec{c}.a)^{t_{\Delta} \cdot \text{opacityScaling} \cdot 0.1 \cdot \text{REF\_SAMPLING\_INTERVAL}}$ [S1, unofficial].
                vii. Front-to-back Blending: $\vec{c}.rgb \leftarrow \vec{c}.rgb \cdot \vec{c}.a$; `dvrColor` $\leftarrow$ `dvrColor` + $(1.0 - \text{dvrColor}.a) \cdot \vec{c}$ [S1, unofficial].
        d.  **Post-Step Background Check:**
            *   If $bgBlended$ is false and $t_{background}$ falls within $(t_{total}, t_{total} + t_{min}]$, blend background and set $bgBlended = \text{true}$ [S1, unofficial].
        e.  **Update State:**
            *   Update current position: $\vec{p}_{pos} \leftarrow \vec{p}_{pos} + \vec{r}_{dir} \cdot t_{min}$ [S1, unofficial].
            *   Update total distance: $t_{total} \leftarrow t_{total} + t_{min}$ [S1, unofficial].
            *   Move to next tetrahedron: `tetraFaceId` $\leftarrow$ neighbor face ID corresponding to `vface` [S1, unofficial].
            *   Increment `steps` [S1, unofficial].

3.  **Finalization:**
    *   If background is used and $t_{background} > t_{total}$, blend background into `dvrColor` [S1, unofficial].
    *   Compute final depth: If $t_{firstHit} = 1.0 \times 10^8$, depth = 1.0; else depth = `normalizedDeviceDepth`($\vec{p}_{camData} + \vec{r}_{dir} \cdot t_{firstHit}$) [S1, unofficial].
    *   Output `gl_FragDepth` = $\min(\text{depth}, \text{bgDepthScreen})$ [S1, unofficial].
    *   Output `FragData0` = `dvrColor` [S1, unofficial].

**Formulas**
*   **Absorption:** $\alpha(t) = 1.0 - (1.0 - \alpha_{base})^{t \cdot \text{REF\_SAMPLING\_INTERVAL}}$ [S1, unofficial].
*   **Screen to Data Depth:** $t_{bg} = \|\vec{p}_{data} - \vec{p}_{camData}\|$ where $\vec{p}_{data} = \text{normalize}(\text{worldToData} \cdot \text{clipToWorld} \cdot (\vec{p}_{screen} \cdot 2.0 - 1.0))$ [S1, unofficial].
*   **Normalized Device Depth:** $d_{ndc} = \frac{\vec{mvp}_{2} \cdot \vec{p} + 1.0}{2.0}$ where $\vec{p} = (\vec{p}_{data}, 1.0)$ and $\vec{mvp}$ is the transpose of the model-view-projection matrix [S1, unofficial].

**Parameters**
*   `maxSteps`: Maximum tetrahedra traversed per ray. Default: 20 [S1, unofficial].
*   `REF_SAMPLING_INTERVAL`: Normalization constant for absorption. Default: 150.0 [S1, unofficial].
*   `opacityScaling`: Multiplier for opacity during absorption. Default: 1.0 [S1, unofficial].
*   `numSteps`: Fixed subdivision count per tetrahedron. Value: 100 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Self-Intersection:** The ray may intersect the face it just exited. This is handled by explicitly ignoring the intersection with the current face ID [S1, unofficial].
*   **Parallel Faces:** Intersections with faces parallel to the ray or behind the ray are ignored by checking the dot product of the ray direction and face normal [S1, unofficial].
*   **Background Precision:** Background blending checks are performed both inside and outside the sub-step loop to handle cases where the background depth falls exactly on a boundary due to floating-point precision [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for Tetrahedral Mesh Volume Raycasting
# Assumes access to tetrahedron data structures and neighbor lookups

def raycast_tetrahedral_mesh(fragment_input, tetra_mesh, camera, lighting, tf_texture, background):
    # 1. Initialization
    ray_dir_data = normalize(fragment_input.position - fragment_input.camPosData)
    ray_dir_world = normalize(fragment_input.worldPosition - camera.position)
    t_entry = length(fragment_input.position - fragment_input.camPosData)
    
    dvr_color = vec4(0.0)
    t_total = t_entry
    t_first_hit = 1.0e8
    steps = 0
    bg_blended = False
    invalid_dist = 1.0e6
    invalid_depth = 1.0e8
    ERT_THRESHOLD = 0.99
    REF_SAMPLING_INTERVAL = 150.0
    
    # Background setup
    bg_color = vec4(0.0)
    t_background = 1.0e8
    if background.available:
        screen_coords = fragment_input.screen_pos
        bg_color = texture(background.texture, screen_coords)
        bg_color.rgb *= bg_color.a
        t_background = convert_screen_to_data_depth(screen_coords, camera, tetra_mesh)
        if t_background < t_entry or bg_color.a == 0.0:
            bg_blended = True

    current_tetra_id = fragment_input.tetraId
    current_face_id = fragment_input.tetraFaceId
    
    # 2. Traversal Loop
    while current_face_id > -1 and steps < 20 and dvr_color.a < ERT_THRESHOLD:
        tetra = tetra_mesh.get_tetra(current_tetra_id)
        
        # Find next intersection
        vt = compute_face_intersections(tetra, ray_dir_data, fragment_input.position)
        
        # Ignore parallel/behind faces
        for i in range(4):
            if vt.dir[i] < 0.0:
                vt.dist[i] = invalid_dist
        
        # Ignore self-intersection
        vt.dist[current_face_id] = invalid_dist
        
        # Find closest
        t_min, vface = find_min_positive(vt.dist)
        
        if t_min == invalid_dist:
            break # No valid intersection found
            
        # Subdivision
        num_steps = 100
        t_delta = t_min / float(num_steps)
        prev_scalar = normalize_scalar(barycentric_interpolate(tetra, fragment_input.position))
        scalar = normalize_scalar(barycentric_interpolate(tetra, fragment_input.position + ray_dir_data * t_min))
        
        for i in range(1, num_steps + 1):
            t_current = t_total + t_delta * i
            pos_current = fragment_input.position + ray_dir_data * (t_delta * i)
            
            # Background check inside loop
            if not bg_blended and t_background > t_current - t_delta and t_background <= t_current:
                dvr_color += (1.0 - dvr_color.a) * bg_color
                bg_blended = True
                
            # Scalar and Gradient
            s = mix(prev_scalar, scalar, i / float(num_steps))
            gradient = get_tetra_gradient(tetra)
            gradient_world = tetra_mesh.data_to_world_normal_matrix * gradient
            
            # Transfer Function
            color = sample_tf(s, tf_texture)
            
            if color.a > 0.0:
                if t_first_hit == 1.0e8:
                    t_first_hit = t_current
                    
                # Lighting
                if lighting.enabled:
                    world_pos = tetra_mesh.data_to_world * vec4(pos_current, 1.0)
                    color.rgb = apply_lighting(lighting, color.rgb, gradient_world, -ray_dir_world, world_pos)
                
                # Absorption
                alpha_abs = 1.0 - pow(1.0 - color.a, t_delta * 1.0 * 0.1 * REF_SAMPLING_INTERVAL)
                
                # Front-to-back blending
                color.rgb *= color.a
                dvr_color += (1.0 - dvr_color.a) * color
                
        # Post-step background check
        if not bg_blended and t_background > t_total and t_background <= t_total + t_min:
            dvr_color += (1.0 - dvr_color.a) * bg_color
            bg_blended = True
            
        # Update state
        fragment_input.position = fragment_input.position + ray_dir_data * t_min
        t_total += t_min
        current_face_id = tetra_mesh.get_neighbor_face_id(current_tetra_id, vface)
        current_tetra_id = tetra_mesh.get_neighbor_tetra_id(current_tetra_id, vface)
        steps += 1

    # 3. Finalization
    if background.use_background and t_background > t_total:
        dvr_color += (1.0 - dvr_color.a) * bg_color
        
    if t_first_hit == 1.0e8:
        depth = 1.0
    else:
        pos_hit = fragment_input.camPosData + ray_dir_data * t_first_hit
        depth = normalized_device_depth(pos_hit, camera.world_to_clip * tetra_mesh.data_to_world)
        
    bg_depth_screen = 1.0e8
    if background.available:
        bg_depth_screen = texture(background.depth, fragment_input.screen_coords).r
        
    gl_frag_depth = min(depth, bg_depth_screen)
    frag_data0 = dvr_color

# Helper functions
def compute_face_intersections(tetra, ray_dir, pos):
    # Compute face normals (outward pointing)
    face_normals = []
    for i in range(4):
        j, k, l = (i+1)%4, (i+2)%4, (i+3)%4
        v1 = tetra.v[j] - tetra.v[i]
        v2 = tetra.v[k] - tetra.v[i]
        n = normalize(cross(v1, v2))
        # Ensure normal points outward (dot with opposite vertex)
        if dot(n, tetra.v[(i+2)%4] - tetra.v[i]) < 0:
            n = -n
        face_normals.append(n)
    
    vt_dist = [0.0] * 4
    vt_dir = [0.0] * 4
    for i in range(4):
        vt_dir[i] = dot(ray_dir, face_normals[i])
        vt_dist[i] = dot(tetra.v[(i+1)%4] - pos, face_normals[i]) / vt_dir[i]
    return type('VT', (), {'dist': vt_dist, 'dir': vt_dir})()

def find_min_positive(distances):
    min_val = 1.0e8
    min_idx = -1
    for i in range(4):
        if distances[i] < min_val:
            min_val = distances[i]
            min_idx = i
    return min_val, min_idx

def barycentric_interpolate(tetra, point):
    v0, v1, v2, v3 = tetra.v[0], tetra.v[1], tetra.v[2], tetra.v[3]
    vol = dot(cross(v1-v0, v2-v0), v3-v0)
    if abs(vol) < 1e-8: return 0.0
    vol_inv = 1.0 / vol
    w0 = dot(cross(v1-point, v2-point), v3-point) * vol_inv
    w1 = dot(cross(v2-point, v3-point), v0-point) * vol_inv
    w2 = dot(cross(v3-point, v0-point), v1-point) * vol_inv
    w3 = dot(cross(v0-point, v1-point), v2-point) * vol_inv
    # Assuming scalar values at vertices are stored in tetra.scalars
    return w0*tetra.scalars[0] + w1*tetra.scalars[1] + w2*tetra.scalars[2] + w3*tetra.scalars[3]

def normalize_scalar(s):
    # Apply tfScalarScaling if available, else return as-is
    return s

def get_tetra_gradient(tetra):
    # Simplified gradient computation from face normals and jacobian inverse
    # In source: return -normalize(tetra.fA * tetra.jacobyDetInv * tetra.s)
    # We approximate with average face normal direction for implementation
    return normalize(sum(tetra.face_normals, vec3(0.0)))

def sample_tf(s, tf_texture):
    return texture(tf_texture, vec2(s, 0.5))

def apply_lighting(lighting, color, gradient, ray_dir, world_pos):
    # Standard diffuse/specular shading placeholder
    return color

def convert_screen_to_data_depth(screen_pos, camera, tetra_mesh):
    pos_data = tetra_mesh.geometry.world_to_data * camera.clip_to_world * vec4(screen_pos * 2.0 - 1.0, 1.0)
    pos_data /= pos_data.w
    return length(pos_data.xyz - camera.position)

def normalized_device_depth(pos_data, data_to_clip):
    mvp_transpose = transpose(data_to_clip)
    pos = vec4(pos_data, 1.0)
    depth = dot(mvp_transpose[2], pos)
    depth_w = dot(mvp_transpose[3], pos)
    return ((depth / depth_w) + 1.0) * 0.5
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of tetrahedra intersected by the ray, bounded by `maxSteps` (default 20) and fixed subdivision count (100 steps per tetrahedron) [S1, unofficial].
*   **Memory Complexity:** Depends on the size of the tetrahedral mesh and the neighbor lookup table, stored in Shader Storage Buffer Objects (SSBOs) [S1, unofficial].
*   **Strengths:** Directly handles unstructured simplicial data without voxelization and is GPU-accelerated using GLSL [S1, unofficial].
*   **Limitations:** Fixed number of steps may lead to under-sampling in complex geometries or over-sampling in simple ones, and no hierarchical acceleration structure (like BVH) is used, relying on direct face traversal [S1, unofficial].

## Background
This method was introduced as part of the `misc/TetraMesh` module in the IVIWO (Inviwo) framework, specifically in a pull request by `martinfalk` in October/November 2023 [S1, unofficial]. It provides a GPU-based volume rendering solution for tetrahedral meshes using OpenGL 4.3 Shader Storage Buffer Objects [S1, unofficial].

## Sources
[S1] misc/tetramesh/src/processors/tetrameshvolumeraycaster.cpp, https://github.com/inviwo/modules/pull/205/files/8b19cf90e95aa00a81056e77ae5b8e933acfd141..ad79a42f4439431a0ce07b287057643ccaf69e56, fetched 2026-11-05 (unofficial)

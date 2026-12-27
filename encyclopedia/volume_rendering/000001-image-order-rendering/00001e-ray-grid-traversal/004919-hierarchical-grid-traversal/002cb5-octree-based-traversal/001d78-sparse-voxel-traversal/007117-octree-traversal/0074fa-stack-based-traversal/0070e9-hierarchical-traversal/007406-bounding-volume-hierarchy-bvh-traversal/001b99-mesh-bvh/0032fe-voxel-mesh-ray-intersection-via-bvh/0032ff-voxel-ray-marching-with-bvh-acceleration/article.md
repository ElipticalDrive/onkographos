# Voxel Ray Marching with BVH Acceleration

Also called: VoxelMeshQuery, VoxelRayRender

## Overview
A compute shader-based ray tracing technique for voxel data that uses a Bounding Volume Hierarchy (BVH) to accelerate ray-mesh intersection tests for lighting and ambient occlusion calculations [S1, unofficial]. It operates on a per-pixel basis using position and normal textures as input buffers, enabling efficient shadow and occlusion queries against sparse voxel meshes within a deferred shading pipeline [S1, unofficial].

## How it works
The method processes each pixel in a compute shader, loading world position and surface normal from input textures to generate lighting and ambient occlusion (AO) output textures [S1, unofficial]. It delegates ray-voxel intersection to a software-implemented BVH traversal function (`voxelMeshQuery`) [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `position_texture`: `texture_2d<f32>` storing world position at screen coordinates [S1, unofficial].
*   `normal_texture`: `texture_2d<f32>` storing surface normals [S1, unofficial].
*   `scene_props`: Contains `sunPosition` [S1, unofficial].
*   `camera`: Contains `right`, `up`, `forward` vectors and `tanHalfFov` [S1, unofficial].
*   `voxel_bvh`: `array<AABB>` representing the hierarchy nodes [S1, unofficial].
*   `voxel_indice`: `array<vec2u>` mapping BVH nodes to mesh indices [S1, unofficial].
*   `voxel_meshes`: `array<VoxelMesh>` containing mesh data [S1, unofficial].
*   `vertices`: `array<VoxelMeshVertex>` [S1, unofficial].
*   `indices`: `array<u32>` [S1, unofficial].

**Outputs:**
*   `light_texture`: `texture_storage_2d<rgba32float, write>` for sun lighting [S1, unofficial].
*   `ao_texture`: `texture_storage_2d<rgba16float, write>` for ambient occlusion [S1, unofficial].

### Data Structures
**VoxelMeshVertex** [S1, unofficial]:
*   `position`: `vec3f`
*   `normal`: `vec3f`
*   `textureIndex`: `vec3f`
*   `uv`: `vec2f`
*   `colors`: `vec3f`
*   `voxelData`: `f32`
*   `_padding`: `vec4f`

**AABB** (implied from BVH usage) [S1, unofficial]:
*   `min`: `vec3f` defining the lower bounds
*   `max`: `vec3f` defining the upper bounds

### Steps
1.  **Initialization**: Calculate screen coordinates from the global invocation ID multiplied by 2 [S1, unofficial].
2.  **Position Check**: Load the world position from `position_texture` using the screen coordinates [S1, unofficial]. If the position's alpha component is $\le 0$, store $1.0$ in the light and AO textures and return [S1, unofficial].
3.  **Normal Extraction**: Extract the world position and normal from the textures [S1, unofficial]. Convert the normal from the $[0, 1]$ range to the $[-1, 1]$ range using the formula below. Set `hitPosition` to the position's RGB components [S1, unofficial].
4.  **Sun Lighting Calculation**:
    *   Offset `hitPosition` along the normal by epsilon ($\epsilon = 0.01$) to get `newHitPosition` [S1, unofficial].
    *   Calculate the sun direction vector from `newHitPosition` to `scene_props.sunPosition` [S1, unofficial].
    *   Construct an orthonormal basis for the sun direction [S1, unofficial].
    *   Call `voxelMeshQuery` with `newHitPosition`, the sun direction, and a max distance of 300.0 [S1, unofficial].
    *   If an intersection is found, set the light value to dark gray $(0.25, 0.25, 0.25)$ [S1, unofficial]. If an error occurs, set the light value to red $(1, 0, 0)$ [S1, unofficial].
5.  **Ambient Occlusion Calculation**:
    *   Build an orthonormal basis from the surface normal using `buildOrthonormalBasis` [S1, unofficial].
    *   Initialize a `hit` counter to 0 [S1, unofficial].
    *   Loop 4 times (for the sample count):
        *   Generate random numbers using `getTwoRandomNumbers` with a seed based on fragment coordinates and time [S1, unofficial].
        *   Sample a hemisphere direction using `cosineWeightedHemisphereSample` [S1, unofficial].
        *   Transform the local sample to world space using `hemisphereToWorld` [S1, unofficial].
        *   Construct an orthonormal basis for the sample direction [S1, unofficial].
        *   Call `voxelMeshQuery` with `hitPosition`, the sample direction, and a max distance of 0.99 [S1, unofficial].
        *   If an intersection is found, increment the `hit` counter [S1, unofficial].
    *   Calculate the occlusion factor using the formula below and apply it to the AO color channels [S1, unofficial].

### Formulas
*   Normal conversion: $\mathbf{n} = 2 \cdot \mathbf{c}_{\text{normal}} - \mathbf{1}$, where $\mathbf{c}_{\text{normal}}$ is the color value from `normal_texture` [S1, unofficial].
*   Occlusion factor: $f_{\text{occlusion}} = 1.0 - \frac{\text{hit}}{4}$ [S1, unofficial].
*   Ray direction construction in camera space: $\mathbf{d} = \text{normalize}(\text{screenCoord}.x \cdot (-\mathbf{c}_{\text{right}}) \cdot \tan(\text{halfFov}) \cdot \mathbf{c}_{\text{settings}}.y + \text{screenCoord}.y \cdot \mathbf{c}_{\text{up}} \cdot \tan(\text{halfFov}) + \mathbf{c}_{\text{forward}})$ [S1, unofficial].

### Parameters
*   Sun ray max distance: 300.0 [S1, unofficial].
*   AO ray max distance: 0.99 [S1, unofficial].
*   Epsilon offset for shadow/occlusion ray origin: 0.01 [S1, unofficial].
*   AO sample count: 4 [S1, unofficial].

### Edge Cases and Pitfalls
*   **Shadow Acne/Bleeding**: The ray origin for sun and AO queries is offset from the surface position along the normal by a small epsilon ($0.01$) to prevent self-intersection [S1, unofficial].
*   **Basis Construction Singularity**: The `buildOrthonormalBasis` function selects the 'up' vector based on the Z component of the normal to avoid cross product degeneracy when the normal is parallel to the default up vector [S1, unofficial].
*   **Empty Pixels**: If the position texture alpha is $\le 0$, the shader returns immediately with full brightness to avoid processing empty space [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l)

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def build_orthonormal_basis(N):
    """Constructs a basis (T, B, N) avoiding singularity when N is parallel to up."""
    up = (0.0, 1.0, 0.0) if abs(N[2]) < 0.999 else (0.0, 0.0, 1.0)
    T = normalize(cross(up, N))
    B = normalize(cross(N, T))
    return (T, B, N)

def cosine_weighted_hemisphere_sample(u, v):
    """Generates a direction on the upper hemisphere weighted by cosine."""
    phi = 2.0 * math.pi * u
    r = math.sqrt(v)
    return (r * math.cos(phi), r * math.sin(phi), math.sqrt(1.0 - v))

def hemisphere_to_world(local_dir, basis):
    """Transforms a local hemisphere direction to world space using a basis."""
    T, B, N = basis
    return (
        local_dir[0]*T[0] + local_dir[1]*B[0] + local_dir[2]*N[0],
        local_dir[0]*T[1] + local_dir[1]*B[1] + local_dir[2]*N[1],
        local_dir[0]*T[2] + local_dir[1]*B[2] + local_dir[2]*N[2]
    )

def get_two_random_numbers(seed_x, seed_y, time_val):
    """Standard hash-based random generation [G]."""
    h = seed_x * 374761393 + seed_y * 668265263 + time_val * 1274126177
    h = (h ^ (h >> 13)) & 0xFFFFFFFF
    u = ((h ^ (h >> 16)) & 0xFFFFFFFF) / 4294967295.0
    h = (h ^ (h >> 13)) & 0xFFFFFFFF
    v = ((h ^ (h >> 16)) & 0xFFFFFFFF) / 4294967295.0
    return u, v

def bvh_ray_intersect(origin, direction, max_t, bvh_nodes, node_indices, meshes, vertices, indices):
    """Standard BVH traversal and ray-triangle intersection [G]."""
    stack = [0]
    hit_t = float('inf')
    while stack:
        node_idx = stack.pop()
        if node_idx == -1:
            continue
        aabb = bvh_nodes[node_idx]
        tmin, tmax = -float('inf'), float('inf')
        for i in range(3):
            if direction[i] == 0.0:
                if origin[i] < aabb.min[i] or origin[i] > aabb.max[i]:
                    return False, hit_t
            else:
                t1 = (aabb.min[i] - origin[i]) / direction[i]
                t2 = (aabb.max[i] - origin[i]) / direction[i]
                tmin = max(tmin, min(t1, t2))
                tmax = min(tmax, max(t1, t2))
        if tmax < 0.0 or tmin > tmax or tmin > max_t:
            continue
        if tmin < hit_t:
            leaf = node_indices[node_idx]
            if leaf != -1:
                # Mesh traversal details not given in sources [S1, unofficial]
                mesh = meshes[leaf]
                v_start = mesh.vertex_start
                i_start = mesh.index_start
                for idx in range(i_start, i_start + mesh.index_count, 3):
                    i0 = indices[idx]
                    i1 = indices[idx+1]
                    i2 = indices[idx+2]
                    p0 = vertices[v_start+i0].position
                    p1 = vertices[v_start+i1].position
                    p2 = vertices[v_start+i2].position
                    E1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
                    E2 = (p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2])
                    H = cross(direction, E2)
                    A = cross(E1, H)
                    det = A[0]*direction[0] + A[1]*direction[1] + A[2]*direction[2]
                    if det > -1e-8:
                        inv_det = 1.0 / det
                        T_vec = (origin[0]-p0[0], origin[1]-p0[1], origin[2]-p0[2])
                        u = T_vec[0]*A[0]*inv_det
                        if u >= 0.0 and u <= 1.0:
                            V = cross(T_vec, E1)
                            v_val = V[0]*H[0]*inv_det
                            if v_val >= 0.0 and u + v_val <= 1.0:
                                t = E2[0]*V[0]*inv_det
                                if t > 0.001 and t < hit_t:
                                    hit_t = t
                                    return True, hit_t
            stack.append(node_indices[node_idx*2])
            stack.append(node_indices[node_idx*2+1])
    return False, hit_t

def voxel_ray_marching_with_bvh_acceleration(global_invocation_id,
                                             position_texture,
                                             normal_texture,
                                             light_texture,
                                             ao_texture,
                                             scene_props,
                                             camera,
                                             voxel_bvh,
                                             voxel_indice,
                                             voxel_meshes,
                                             vertices,
                                             indices,
                                             time_val):
    screen_coord = (global_invocation_id[0] * 2, global_invocation_id[1] * 2)
    pos_color = position_texture[screen_coord]
    if pos_color[3] <= 0.0:
        light_texture[screen_coord] = (1.0, 1.0, 1.0, 1.0)
        ao_texture[screen_coord] = (1.0, 1.0, 1.0, 1.0)
        return

    hit_position = (pos_color[0], pos_color[1], pos_color[2])
    normal_color = normal_texture[screen_coord]
    normal = (2.0 * normal_color[0] - 1.0, 2.0 * normal_color[1] - 1.0, 2.0 * normal_color[2] - 1.0)

    new_hit_position = (hit_position[0] + normal[0] * 0.01,
                        hit_position[1] + normal[1] * 0.01,
                        hit_position[2] + normal[2] * 0.01)

    sun_direction = normalize((scene_props.sun_position[0] - new_hit_position[0],
                               scene_props.sun_position[1] - new_hit_position[1],
                               scene_props.sun_position[2] - new_hit_position[2]))
    sun_basis = build_orthonormal_basis(sun_direction)
    sun_hit, _ = bvh_ray_intersect(new_hit_position, sun_direction, 300.0,
                                   voxel_bvh, voxel_indice, voxel_meshes, vertices, indices)
    light_color = (0.25, 0.25, 0.25, 1.0) if sun_hit else (1.0, 0.0, 0.0, 1.0)
    light_texture[screen_coord] = light_color

    surf_basis = build_orthonormal_basis(normal)
    hit_count = 0
    for _ in range(4):
        u, v = get_two_random_numbers(screen_coord[0], screen_coord[1], time_val)
        local_sample = cosine_weighted_hemisphere_sample(u, v)
        world_sample = hemisphere_to_world(local_sample, surf_basis)
        sample_basis = build_orthonormal_basis(world_sample)
        ao_hit, _ = bvh_ray_intersect(hit_position, world_sample, 0.99,
                                      voxel_bvh, voxel_indice, voxel_meshes, vertices, indices)
        if ao_hit:
            hit_count += 1

    occlusion_factor = 1.0 - (hit_count / 4.0)
    ao_texture[screen_coord] = (occlusion_factor, occlusion_factor, occlusion_factor, 1.0)
```

## Subtopics

### [Sparse Voxel Set (SVS)](9654-sparse-voxel-set-svs.md)
Uses BVH but offloads traversal to DXR hardware. Choose when hardware ray tracing is available and custom shader overhead is undesirable.

### [GPU-based Ray Shooting for Volumetric Mapping](18280-gpu-based-ray-shooting-for-volumetric-mapping.md)
Uses BVH for occupancy queries in PVM via DXR. Choose for volumetric mapping tasks requiring free/occupied voxel determination.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Requires storage for the BVH nodes (`voxel_bvh`), indices (`voxel_indice`), meshes (`voxel_meshes`), and vertices (`vertices`) [S1, unofficial].
*   **Performance**: Not given in the sources.
*   **Strengths**: Not given in the sources.
*   **Limitations**: Not given in the sources.
*   **When to use**: Not given in the sources.
*   **When not to use**: Not given in the sources.

## Background
This method is a compute shader-based ray tracing technique for voxel data, designed for real-time rendering to calculate lighting and ambient occlusion in a deferred context [S1, unofficial].

## Sources
[S1] Divine-Star-Software/DivineVoxelEngine, https://github.com/Divine-Star-Software/DivineVoxelEngine, fetched 2026-10-26 (unofficial)

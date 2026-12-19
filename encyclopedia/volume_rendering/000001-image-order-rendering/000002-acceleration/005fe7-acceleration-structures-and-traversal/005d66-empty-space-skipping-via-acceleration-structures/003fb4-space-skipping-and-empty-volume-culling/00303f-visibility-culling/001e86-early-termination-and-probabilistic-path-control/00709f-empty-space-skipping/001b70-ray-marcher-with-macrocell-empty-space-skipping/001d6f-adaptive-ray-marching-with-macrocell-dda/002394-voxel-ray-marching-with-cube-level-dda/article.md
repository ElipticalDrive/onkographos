# Voxel Ray Marching with Cube-Level DDA

Also called: 2-Level DDA Voxel Rendering, DDA voxel traversal, Two-level DDA

## Overview
Voxel Ray Marching with Cube-Level DDA is a GPU-based fragment shader technique for rendering voxel volumes by casting rays through a hierarchical grid of voxel cubes and individual voxels [S1, unofficial]. It uses a two-level Digital Differential Analyzer (DDA) to skip empty space efficiently: the outer level traverses 16×16×16 macro-cubes to find occupied regions, and the inner level traverses individual voxels within those cubes to find the first opaque surface for shading [S1, unofficial]. This method is distinct from its parent [Adaptive Ray Marching with Macrocell DDA](1500-adaptive-ray-marching-with-macrocell-dda.md) by using a fixed hierarchical grid structure with explicit DDA state management rather than opacity-based adaptive step sizing, and from its siblings by relying on a strict two-level traversal loop with fixed step limits [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input Geometry:** A simple box mesh with 8 vertices and 12 faces, rendered with front-face culling (`cull_front`) to allow viewing from inside or outside [S1, unofficial].
*   **Input Data:** Voxel grid data accessed via samplers (`get_cube`, `get_voxel`) [S1, unofficial].
*   **Vertex Shader Outputs:** `MODELVIEW_MATRIX`, `NORMALS` (view space basis), `MODEL_SIZE_REC` (reciprocal of model dimensions), `BACK` (back face vertex position), `RAY` (ray direction in model space) [S1, unofficial].
*   **Fragment Shader Outputs:** Depth (`DEPTH`), Light Vertex (`LIGHT_VERTEX`), PBR properties (`NORMAL_MAP`, `NORMAL_MAP_DEPTH`, `ROUGHNESS`, `SPECULAR`, `METALLIC`, `AO`) [S1, unofficial].

**Data Structures:**
*   **DDA State (`DDA`):** A structure holding the current integer grid position (`position`), ray direction reciprocal (`ray_rec`), and step sizes. The exact field layout is not detailed, but the API exposes `dda_init`, `dda_step`, and `dda_voxel_face_hit` operations [S1, unofficial].
*   **Voxel Cube Size:** Fixed at 16×16×16 voxels per cube [S1, unofficial].

**Parameters:**
*   **Max Steps:** 49 steps for the outer cube loop and 49 steps for the inner voxel loop [S1, unofficial].
*   **Model Size Reciprocal:** `MODEL_SIZE_REC = 1.0 / vec3(model_size)` [S1, unofficial].

**Algorithm Steps:**

1.  **Vertex Shader Setup:**
    *   Calculate `MODEL_SIZE_REC = 1.0 / vec3(model_size)` [S1, unofficial].
    *   Set `BACK` to the current vertex position [S1, unofficial].
    *   Calculate `RAY` in model space: `RAY = normalize(VERTEX - (inverse(MODEL_MATRIX) * vec4(CAMERA_POSITION_WORLD, 1.0)).xyz)` [S1, unofficial].
    *   Transform `VERTEX` to view space: `VERTEX = MODELVIEW_MATRIX * vec4(VERTEX, 1.0)` [S1, unofficial].

2.  **Fragment Shader Initialization:**
    *   Calculate `ray_rec = 1.0 / ray` [S1, unofficial].
    *   Calculate front face intersection: `front = to_front_face(BACK, ray, ray_rec)` [S1, unofficial].
    *   Initialize outer DDA structure: `dda_init(ddc, model_size, front, ray, ray_rec)` [S1, unofficial].
    *   Initialize flags: `found = false`, `no_more_cubes = false` [S1, unofficial].

3.  **Outer Loop (Cube Traversal):**
    *   Loop `csteps` from 0 to 48 [S1, unofficial].
    *   Check if current cube contains opaque voxels: `if (get_cube(ddc.position, layer, has_opaque) && has_opaque)` [S1, unofficial].
    *   If the cube is empty or has no opaque voxels:
        *   Step outer DDA: `no_more_cubes = dda_step(ddc)` [S1, unofficial].
        *   Calculate cube exit point: `exit = dda_voxel_face_hit(ddc, MODEL_SIZE_REC)` [S1, unofficial].
        *   Transform exit to view space: `exit_vertex = calc_vertex(exit, PROJECTION_MATRIX, _MODELVIEW_MATRIX, depth)` [S1, unofficial].
        *   If `exit_vertex.z >= 0.0` (behind view plane), skip inner loop and continue to next cube [S1, unofficial].
    *   If the cube has opaque voxels:
        *   Initialize inner DDA structure: `dda_init_inner(ddv, ddc, model_size, MODEL_SIZE_REC, ray, ray_rec, origin)` [S1, unofficial].
        *   **Inner Loop (Voxel Traversal):**
            *   Loop `vsteps` from 0 to 48 [S1, unofficial].
            *   Retrieve voxel data: `if (get_voxel(ddv.position, layer, tpos, voxel, color, opaque))` [S1, unofficial].
            *   If voxel is opaque:
                *   Calculate hit point: `hit = origin + dda_voxel_face_hit(ddv, vec3(1.0 / 16.0)) * MODEL_SIZE_REC` [S1, unofficial].
                *   Transform hit to view space: `light_vertex = calc_vertex(hit, PROJECTION_MATRIX, _MODELVIEW_MATRIX, depth)` [S1, unofficial].
                *   If `light_vertex.z < 0.0` (in front of screen):
                    *   Set `DEPTH = depth`, `LIGHT_VERTEX = light_vertex` [S1, unofficial].
                    *   Compute normals: `dda_voxel_face_normals(ddv, NORMALS, NORMAL, TANGENT, BINORMAL)` [S1, unofficial].
                    *   Compute UVs: `dda_voxel_face_uv(ddv, model_size, hit, face)` [S1, unofficial].
                    *   Fetch material: `get_opaque_material(tpos, voxel, color, face, uv, ALBEDO, EMISSION, normal_map, rsma)` [S1, unofficial].
                    *   Set `found = true` and `break` inner loop [S1, unofficial].
            *   If voxel is not opaque or not found:
                *   Step inner DDA: `if (dda_step(ddv)) break` [S1, unofficial].
        *   If `found` is true, break outer loop [S1, unofficial].
    *   If `no_more_cubes` is true, break outer loop [S1, unofficial].

4.  **Finalization:**
    *   If `!found`, `discard` fragment [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard DDA helpers [G]
def normalize(v):
    return [x / math.sqrt(sum(x*x for x in v)) for x in v]

def to_front_face(back, ray, ray_rec):
    # Compute ray entry point on bounding box [G]
    t = min(max(ray_rec[i] * (back[i] - ray[i]) for i in range(3)))
    return [back[i] - ray[i] for i in range(3)]

def dda_init(pos, size, front, ray, ray_rec):
    # Initialize DDA state at front face [G]
    return {'pos': [math.floor(front[i] / size[i]) for i in range(3)], 'ray_rec': ray_rec}

def dda_step(dda):
    # Advance to next voxel/cube along ray [G]
    for i in range(3):
        dda['pos'][i] += 1 if dda['ray_rec'][i] > 0 else -1
    return False # Simplified boundary check

def dda_init_inner(ddv, ddc, model_size, model_size_rec, ray, ray_rec, origin):
    # Compute inner DDA state and ray origin at cube entry [G]
    origin = [ddc['pos'][i] * model_size[i] for i in range(3)]
    return {'pos': ddc['pos'].copy(), 'ray_rec': ray_rec}

def dda_voxel_face_hit(dda, step):
    # Distance to next voxel/cube face along ray [G]
    return [step[i] * dda['ray_rec'][i] for i in range(3)]

def calc_vertex(point, proj_mat, view_mat, depth):
    # Transform model point to view space [G]
    return {'z': point[2], 'depth': depth}

def get_cube(pos, layer, has_opaque):
    # Check if cube at pos contains opaque voxels [S1, unofficial]
    return True, True

def get_voxel(pos, layer, tpos, voxel, color, opaque):
    # Retrieve voxel data [S1, unofficial]
    return True, True, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], True

def dda_voxel_face_normals(dda, normals, normal, tangent, binormal):
    pass

def dda_voxel_face_uv(dda, model_size, hit, face):
    return [0.0, 0.0, 0.0], 0

def get_opaque_material(tpos, voxel, color, face, uv, albedo, emission, normal_map, rsma):
    return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]

class FragmentDiscard(Exception):
    pass

def vertex_shader(VERTEX, MODELVIEW_MATRIX, MODEL_MATRIX, CAMERA_POSITION_WORLD, model_size):
    MODEL_SIZE_REC = [1.0 / model_size[i] for i in range(3)]
    BACK = VERTEX
    camera_pos_model = inverse(MODEL_MATRIX) * vec4(CAMERA_POSITION_WORLD, 1.0)
    RAY = normalize(VERTEX - camera_pos_model.xyz)
    VERTEX = MODELVIEW_MATRIX * vec4(VERTEX, 1.0)
    return MODEL_SIZE_REC, BACK, RAY

def fragment_shader(BACK, RAY, MODELVIEW_MATRIX, PROJECTION_MATRIX, model_size, MODEL_SIZE_REC, get_cube, get_voxel, dda_init, dda_step, dda_init_inner, dda_voxel_face_hit, calc_vertex, dda_voxel_face_normals, dda_voxel_face_uv, get_opaque_material):
    ray = RAY
    ray_rec = [1.0 / ray[i] for i in range(3)]
    front = to_front_face(BACK, ray, ray_rec)
    ddc = dda_init(model_size, front, ray, ray_rec)
    found = False
    no_more_cubes = False

    for csteps in range(49):
        layer = 0
        has_opaque = False
        if get_cube(ddc['pos'], layer, has_opaque) and has_opaque:
            origin = [0.0, 0.0, 0.0]
            ddv = dda_init_inner(ddc, model_size, MODEL_SIZE_REC, ray, ray_rec, origin)
            for vsteps in range(49):
                tpos, voxel, color, opaque = [0.0, 0.0, 0.0], 0, [0.0, 0.0, 0.0], False
                if get_voxel(ddv['pos'], layer, tpos, voxel, color, opaque):
                    if opaque:
                        hit = origin + dda_voxel_face_hit(ddv, [1.0/16.0, 1.0/16.0, 1.0/16.0]) * MODEL_SIZE_REC
                        light_vertex = calc_vertex(hit, PROJECTION_MATRIX, MODELVIEW_MATRIX, 0.0)
                        if light_vertex['z'] < 0.0:
                            DEPTH = light_vertex['depth']
                            LIGHT_VERTEX = light_vertex
                            dda_voxel_face_normals(ddv, NORMALS, NORMAL, TANGENT, BINORMAL)
                            uv, face = dda_voxel_face_uv(ddv, model_size, hit, 0)
                            ALBEDO, EMISSION, normal_map, rsma = get_opaque_material(tpos, voxel, color, face, uv, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
                            found = True
                            break
                if dda_step(ddv):
                    break
            if found:
                break
        else:
            no_more_cubes = dda_step(ddc)
            exit = dda_voxel_face_hit(ddc, MODEL_SIZE_REC)
            exit_vertex = calc_vertex(exit, PROJECTION_MATRIX, MODELVIEW_MATRIX, 0.0)
            if exit_vertex['z'] >= 0.0:
                continue
            if no_more_cubes:
                break

    if not found:
        raise FragmentDiscard
```

## Subtopics

### [MultiDDA](3123-multidda.md)
MultiDDA traces rays through a hierarchical voxel structure using nested DDA passes to find the nearest intersection. It performs incremental DDA traversal over a 2-level hierarchical grid where the top grid contains bricks, and each brick contains an 8³ voxel sub-grid. The method uses a coarse 'brick' grid (8×8×8 voxels per brick) to skip empty space faster than naive DDA by first traversing the brick grid, and only traversing individual voxels within occupied bricks.

### [Efficient Voxel Marking for Hierarchical Volumetric Fusion](12765-efficient-voxel-marking-for-hierarchical-volumetric-fusion.md)
This method marks hierarchical macro-cells as either empty or intersected by a noisy depth surface, enabling efficient culling in volumetric fusion pipelines. Unlike gathering-type approaches that project geometry to screen space and suffer from high thread divergence, this method is input-driven (scattering type), assigning one GPU thread per depth image pixel to traverse the macro-voxel grid, thereby automatically ignoring invisible cells and minimizing divergence.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of cubes and voxels traversed along the ray, bounded by fixed maximum steps (49 cubes, 49 voxels) [S1, unofficial].
*   **Memory Complexity:** Low, as it operates on a simple box mesh and uses GPU samplers for voxel data [S1, unofficial].
*   **Performance:** Designed for good performance on GPU via fragment shaders, allowing runtime changes to voxels at low cost [S1, unofficial].
*   **Strengths:** Efficient empty space skipping via two-level DDA; flexible material sampling; supports viewing from inside or outside due to front-face culling [S1, unofficial].
*   **Limitations:** Fixed step limits may cause artifacts if the volume is larger than expected; transparency handling relies on screen texture sampling which can be limited by color filtering issues [S1, unofficial].
*   **When to Use:** Real-time voxel rendering where performance is critical and the volume structure is known to be sparse or hierarchical [S1, unofficial].
*   **When Not to Use:** When high-precision continuous volume rendering is required without discrete voxel artifacts, or when the volume size exceeds the fixed step limits significantly [S1, unofficial].

## Background
The method is based on an efficient 2-level DDA algorithm implemented 100% on the GPU as a fragment shader, as part of the Godot Voxel addon for Godot 4.3+ [S1, unofficial]. It was developed by Viktor Ferenczi and is documented in the addon's source code and GitHub repository [S1, unofficial]. The approach allows for good performance and opens up the possibility of making runtime changes to voxels at a relatively low cost [S1, unofficial].

## Sources
[S1] viktor-ferenczi/godot-voxel, https://github.com/viktor-ferenczi/godot-voxel, fetched 2026-10-24 (unofficial)

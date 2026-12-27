# Voxel Water Refraction and Transmission

Also called: Phase 1-3 Water March, See-through water marcher

## Overview
A three-phase rendering technique for water: Phase 1 marches from the camera to the first non-air/water/bubble cell to find the entry point; Phase 2 calculates surface reflection and refracts the ray into the water; Phase 3 marches the refracted ray through the water volume to find the exit point or background, applying Beer-Lambert attenuation [S1, unofficial]. It sets itself apart from standard volume rendering by explicitly handling the air-water interface refraction and separating surface reflection from volumetric transmission [S1, unofficial].

## How it works
**Inputs:** Camera position, view direction, voxel grid description (extent, cell size, bounds), sky cube map, material IDs per voxel, and water parameters (IOR, extinction coefficients, deep water color, sun direction/color/shininess) [S1, unofficial].
**Outputs:** Final pixel color [S1, unofficial].

**Data Structures:**
*   `DdaState`: State for the Restartable DDA traversal, including current voxel index, current distance along ray (`t_cur`), traversal axis, and ray direction [S1, unofficial].
*   `GridDims`: Bounding box (`bmin`, `bmax`) and cell dimensions [S1, unofficial].

**Steps:**

1.  **Ray Initialization:** Compute ray origin and direction from NDC coordinates. For perspective projection, origin is camera position; for orthographic, it is backed up beyond the grid AABB [S1, unofficial].
2.  **Phase 1: Entry Point:** Use the Restartable DDA to march from the camera origin along the view direction until a non-air/water/bubble voxel is found or the grid is exited. Record the entry point and the axis of entry [S1, unofficial].
3.  **Phase 2: Surface Interaction:**
    *   Calculate surface normal `n_entry` based on the entry axis and direction [S1, unofficial].
    *   Calculate view vector `V` from entry point to camera [S1, unofficial].
    *   Calculate Fresnel reflectance $F = 0.02 + 0.98 \cdot (1.0 - \max(\mathbf{n}_{entry} \cdot \mathbf{V}, 0.0))^5$ [S1, unofficial].
    *   Calculate reflection ray $\mathbf{R} = \text{reflect}(-\mathbf{V}, \mathbf{n}_{entry})$ [S1, unofficial].
    *   Sample sky cube for reflection color, adding sun specular if applicable [S1, unofficial].
    *   Calculate refracted ray $\mathbf{rdir} = \text{refract}(\mathbf{dir}, \mathbf{n}_{entry}, 1.0 / \text{water\_ior})$ [S1, unofficial].
    *   Guard against degenerate refraction (e.g., total internal reflection or zero vector) by falling back to original direction if necessary [S1, unofficial].
    *   Re-initialize DDA state `W` with the entry point (offset slightly along `rdir` to avoid self-intersection) and `rdir` [S1, unofficial].
4.  **Phase 3: Volumetric Transmission:**
    *   Initialize `water_dist = 0.0`, `end_mat = MAT_AIR`, `end_axis = 1`, `exited_up = false` [S1, unofficial].
    *   Loop while DDA is walking and steps < `max_steps`:
        *   Increment step count [S1, unofficial].
        *   Read material `m` at current voxel index [S1, unofficial].
        *   If `m` is not air, water, or bubble, set `end_mat = m`, `end_axis = W.axis`, and break [S1, unofficial].
        *   Record `t_enter = W.t_cur` [S1, unofficial].
        *   Step DDA [S1, unofficial].
        *   If `m` is `MAT_WATER`, add `W.t_cur - t_enter` to `water_dist` [S1, unofficial].
        *   If DDA step fails (ray exited grid), set `exited_up = rdir.y > 0.0` and break [S1, unofficial].
5.  **Special Material Handling:** If `end_mat` is `MAT_FISH`, `MAT_FIRE`, or `MAT_LAVA`, render the material opaque and unattenuated, ignoring the water path and surface reflection [S1, unofficial].
6.  **Background Determination:**
    *   If `end_mat` is not air, background `bg` is the terrain color at the exit point [S1, unofficial].
    *   Else if `exited_up` is true, `bg` is the sky cube sample along `rdir` [S1, unofficial].
    *   Else, `bg` is the `deep_water_color` (void) [S1, unofficial].
7.  **Attenuation and Compositing:**
    *   Calculate Beer-Lambert transmission $T = \exp(-\text{depth\_fog\_density} \cdot \text{water\_dist} \cdot \text{extinction\_rgb})$ [S1, unofficial].
    *   Calculate refracted color $\text{refr} = \text{bg} \cdot T + \text{deep\_water\_color} \cdot (1.0 - T)$ [S1, unofficial].
    *   Final color $\text{color} = \text{mix}(\text{refr}, \text{reflection}, F)$ [S1, unofficial].
    *   Apply ACES tonemapping [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_water_refraction(camera_pos, view_dir, sky_cube, grid, water_params):
    # Standard vector operations
    def normalize(v):
        s = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
        return (v[0]/s, v[1]/s, v[2]/s)
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def reflect(I, N): return (I[0]-2*dot(I,N)*N[0], I[1]-2*dot(I,N)*N[1], I[2]-2*dot(I,N)*N[2])
    def refract(I, N, eta):
        cos_theta = dot(N, I)
        r2 = 1.0 - eta**2 * (1.0 - cos_theta**2)
        if r2 < 0.0: return None
        return (eta*I[0] - (eta*cos_theta + math.sqrt(r2))*N[0],
                eta*I[1] - (eta*cos_theta + math.sqrt(r2))*N[1],
                eta*I[2] - (eta*cos_theta + math.sqrt(r2))*N[2])
    def mix_vec(a, b, t): return (a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), a[2]+t*(b[2]-a[2]))
    def max_val(a, b): return a if a > b else b

    # Phase 1: Find entry point using DDA
    W = dda_init(camera_pos, view_dir, grid) # [G] DDA initialization from parent article
    walking = True
    steps = 0
    entry_world = None
    entry_axis = 0
    while walking and steps < water_params.max_steps:
        steps += 1
        m = read_material(grid, W.idx) # [G] Read voxel material ID
        if m != MAT_AIR and m != MAT_WATER and m != MAT_BUBBLE:
            entry_world = (camera_pos[0] + view_dir[0]*W.t_cur,
                           camera_pos[1] + view_dir[1]*W.t_cur,
                           camera_pos[2] + view_dir[2]*W.t_cur)
            entry_axis = W.axis
            break
        t_enter = W.t_cur
        walking = dda_step(W, grid) # [G] Advance DDA state
        if not walking:
            break

    if entry_world is None:
        return aces_tonemap(sky_cube_sample(view_dir)) # [G] Sky sample

    # Phase 2: Surface interaction
    if entry_axis == 0: n_entry = (1.0 if view_dir[0] > 0 else -1.0, 0.0, 0.0)
    elif entry_axis == 1: n_entry = (0.0, 1.0 if view_dir[1] > 0 else -1.0, 0.0)
    else: n_entry = (0.0, 0.0, 1.0 if view_dir[2] > 0 else -1.0)

    V = normalize((camera_pos[0]-entry_world[0], camera_pos[1]-entry_world[1], camera_pos[2]-entry_world[2]))
    nv = max_val(dot(n_entry, V), 0.0)
    F = 0.02 + 0.98 * (1.0 - nv)**5

    R = reflect((-V[0], -V[1], -V[2]), n_entry)
    reflection = sky_cube_sample(R) + water_params.sun_color * max_val(dot(R, water_params.sun), 0.0)**water_params.sun_shininess

    rdir = refract(view_dir, n_entry, 1.0 / water_params.water_ior)
    if rdir is None: rdir = view_dir
    rdir = normalize(rdir)

    # Re-initialize DDA for Phase 3
    offset = (rdir[0]*1e-4, rdir[1]*1e-4, rdir[2]*1e-4)
    start_pos = (entry_world[0]+offset[0], entry_world[1]+offset[1], entry_world[2]+offset[2])
    W = dda_init(start_pos, rdir, grid)
    walking = True
    steps = 0
    water_dist = 0.0
    end_mat = MAT_AIR
    end_axis = 1
    exited_up = False

    # Phase 3: Volumetric transmission
    while walking and steps < water_params.max_steps:
        steps += 1
        m = read_material(grid, W.idx)
        if m != MAT_AIR and m != MAT_WATER and m != MAT_BUBBLE:
            end_mat = m
            end_axis = W.axis
            break
        t_enter = W.t_cur
        walking = dda_step(W, grid)
        if m == MAT_WATER:
            water_dist += W.t_cur - t_enter
        if not walking:
            exited_up = rdir[1] > 0.0
            break

    # Special materials
    if end_mat == MAT_FISH:
        return aces_tonemap(terrain_color(end_mat, face_normal(end_axis, W.d), water_params.sun, water_params))
    if end_mat == MAT_FIRE:
        return aces_tonemap(water_params.palette[MAT_FIRE] * 3.0)
    if end_mat == MAT_LAVA:
        return aces_tonemap(water_params.palette[MAT_LAVA] * 1.25)

    # Background
    if end_mat != MAT_AIR:
        bg = terrain_color(end_mat, face_normal(end_axis, W.d), water_params.sun, water_params)
    elif exited_up:
        bg = sky_cube_sample(rdir)
    else:
        bg = water_params.deep_water_color

    # Beer-Lambert
    T = (math.exp(-water_params.depth_fog_density * water_dist * water_params.extinction_rgb[0]),
         math.exp(-water_params.depth_fog_density * water_dist * water_params.extinction_rgb[1]),
         math.exp(-water_params.depth_fog_density * water_dist * water_params.extinction_rgb[2]))
    refr = (bg[0]*T[0] + water_params.deep_water_color[0]*(1.0-T[0]),
            bg[1]*T[1] + water_params.deep_water_color[1]*(1.0-T[1]),
            bg[2]*T[2] + water_params.deep_water_color[2]*(1.0-T[2]))

    color = mix_vec(refr, reflection, F)
    return aces_tonemap(color)
```

**Parameters:**
*   `water_ior`: Index of Refraction for water [S1, unofficial].
*   `depth_fog_density`: Density factor for Beer-Lambert absorption [S1, unofficial].
*   `extinction_rgb`: RGB extinction coefficients for water absorption [S1, unofficial].
*   `deep_water_color`: Color of the void/background when exiting the bottom of the water [S1, unofficial].
*   `max_steps`: Maximum number of DDA steps to prevent infinite loops [S1, unofficial].

**Edge Cases:**
*   **Degenerate Refraction:** If `refract` returns a zero vector (e.g., total internal reflection or grazing incidence issues), fall back to the original view direction [S1, unofficial].
*   **Self-Intersection:** Offset the entry point slightly along the refracted direction (`1e-4`) to prevent the DDA from immediately re-hitting the entry voxel [S1, unofficial].
*   **Opaque Materials:** Fish, Fire, and Lava are rendered opaque and unattenuated, bypassing the water transmission logic [S1, unofficial].

## Subtopics

### Volumetric Water and Transparency Rendering
A screen-space approach where water is rendered to a static area, then ray-marched in screen space for volumetric waves [S2, unofficial]. Transparent objects are rendered to a separate layer, which is blurred to simulate scattering (murky water/frosted glass) [S2, unofficial]. Results are combined in a final pass with fake effects like rising bubbles and faked caustics [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels traversed in Phase 1 and Phase 3 [S1, unofficial]. Phase 2 is constant time [G].
*   **Memory Complexity:** Low, requiring only the voxel grid and sky cube [G].
*   **Strengths:** Physically plausible refraction and attenuation; handles complex voxel materials correctly (opaque objects visible through water) [S1, unofficial].
*   **Limitations:** Requires a voxel grid; performance depends on water depth and grid resolution [S1, unofficial].
*   **When to use:** When rendering voxel-based worlds with water volumes and surface interactions [S1, unofficial].
*   **When not to use:** When screen-space effects are sufficient and voxel data is unavailable [S2, unofficial].

## Background
Originated in the "Vox-Ocean" project, an unofficial voxel game engine [S1, unofficial]. The technique was developed to provide realistic water rendering in a voxel environment, combining DDA traversal with Fresnel and Beer-Lambert laws [S1, unofficial].

## Sources
[S1] wlim33/vox-ocean, https://github.com/wlim33/vox-ocean, fetched 2026-10-27 (unofficial)
[S2] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)

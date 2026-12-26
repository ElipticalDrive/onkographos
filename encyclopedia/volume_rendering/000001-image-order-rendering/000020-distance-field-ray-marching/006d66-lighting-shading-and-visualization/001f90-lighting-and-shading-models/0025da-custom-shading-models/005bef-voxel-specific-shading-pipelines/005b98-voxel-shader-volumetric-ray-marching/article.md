# Voxel Shader Volumetric Ray Marching

Also called: Phoenix Volumetric Rendering, V-Ray Volume Grid Shading

## Overview
Voxel Shader Volumetric Ray Marching is a shading method for Fire/Smoke simulations and meshes that reads voxel grid data from a Phoenix Simulator or V-Ray Volume Grid [S1]. It solves the problem of shading volumetrics, which standard Maya materials cannot handle because they lack surfaces, by using specific rollouts for Fire, Smoke Color, and Smoke Opacity [S1]. It sets itself apart from its siblings by providing a dedicated pipeline for Phoenix FD simulations with specific controls for velocity textures, render cutters, and displacement types tailored to fluid dynamics [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Voxel grid data (Temperature, Smoke, Speed, Fuel, Velocity, etc.), camera position, light positions, and shader parameters (Step %, Surface Channel, etc.) [S1].
*   **Outputs:** Shaded pixel color, alpha, and optional render elements (Normals, Velocity, Z-Depth, Material ID) [S1].

**Data Structures:**
*   **Voxel Grid:** A 3D array of cells. Each cell contains scalar or vector fields (e.g., Temperature, Smoke density, Velocity vector) [S1].
*   **Velocity Texture:** A custom 3D texture where colors represent velocity direction per cell. Y/Z components are flipped (Blue/Green channels) [S1].

**Numbered Steps:**

1.  **Ray Initialization:** For each pixel, cast a primary ray from the camera into the scene [G]. Determine if the ray intersects the Simulator's bounding box [G]. If not, discard. If yes, calculate the entry point [G].
2.  **Ray Marching (Camera Rays):** March along the ray using a step size defined by `Step %` (`rendstep`), which is a percentage of the cell size [S1].
    *   Formula: $step\_size = \text{cell\_size} \times \frac{\text{rendstep}}{100}$ [S1].
    *   If `rendstep` > 100, cells are skipped, causing artifacts [S1].
    *   If `rendstep` < 90, details smaller than a voxel (e.g., from texture maps) are captured, but render time increases [S1].
    *   At each step, sample the voxel grid. The sampling method depends on `Sampler Type`:
        *   **Box:** No blending, voxels as cubes. Fastest [S1].
        *   **Linear:** Linear blending between neighbors. 20-30% faster than Spherical. May unveil grid structure [S1].
        *   **Spherical:** Weight-based sampling. Smoothest. Advantage over Linear decreases with resolution [S1].
3.  **Surface Definition (Optional):** If rendering as geometry or for displacement, determine the surface using the `Surface Channel` (`sarg`) [S1].
    *   Options: Texture, Liquid/Temperature (0-1 for Liquid, 600-2000 for Fire/Smoke), Smoke (0-1 for Fire/Smoke), Speed, Fuel, Viscosity [S1].
    *   Calculate the surface normal $\mathbf{n}$ using the gradient of the Surface channel [G].
    *   Apply `Isosurface Level` (`rendSurfLevel_x/t/s/v/f`) as a threshold [S1]. Cells below this value are ignored. Default is 0.5 [S1].
    *   Apply `Invert Volume` (`rendInvertNorm`) to swap inside/outside definition if enabled [S1].
4.  **Displacement (Optional):** If displacement is enabled, shift the sampling point or surface geometry based on `Displacement Type` (`rendDispltSurf`) and `Displacement Amount` (`rendDispl`) [S1]:
    *   **Gradient Driven:** Shift along the gradient of the Surface channel. Each point has a different direction. Suitable for smoke/fire. Faster [S1].
    *   **Surface Driven:** Shift along the normal of the point's projection on the isosurface. Same direction for points above/below surface. Better for solid look. Slower [S1].
    *   **Vector:** Shift by a colored vector map. Complex surfaces [S1].
    *   **Advection:** Shift by a 0.0-based vector map. No grainy structures. Can use Phoenix Grid Texture Velocity channel [S1].
5.  **Lighting and Shading:**
    *   **Fire Emission:** Calculate emissive color based on `Fire Emission` (`emSource`) settings. Default is Temperature. Options: Disabled, Temperature, Smoke, Speed, Fuel, Texture, RGB [S1].
    *   **Modulation:** If `Modulate` (`emModulate`) is enabled, multiply emission by a texture map [S1].
    *   **Smoke Color:** Calculate diffuse color based on `Smoke Color` (`difSource`) settings. Default is Constant Color. Options: Disabled, Temperature, Smoke, Speed, Texture, Constant Color, RGB, Fuel [S1].
    *   **Scattering:** Apply light scattering based on `Scattering` (`difScattering`) setting:
        *   **Ray-traced (GI only):** Physically accurate. Requires V-Ray GI. Slowest [S1].
        *   **Disabled:** No scattering. Use a multiplier to correct brightness [G].
6.  **Opacity and Compositing:**
    *   **Fire Opacity:** Determine fire opacity based on `Fire Opacity Mode` (`emIgnoreAlpha`):
        *   **Use Smoke Opacity:** Fire uses smoke opacity. Invisible where no smoke [S1].
        *   **Fully Visible:** Full opacity, no alpha. Additive blending for compositing. Visible without smoke. Not suitable for fire+smoke mix [S1].
        *   **Use Own Opacity:** Custom opacity via diagram/texture [S1].
    *   **Border Fade:** Apply transparency near grid boundaries based on `Border Fade` (`borderFade`) distance in Scene Units to prevent sharp edges [S1].
7.  **Motion Blur:**
    *   **Ray-traced (Default):** Standard motion blur [S1].
    *   **Grid-based:** Requires pre-pass, more memory, more visible streaks for fast fluids. Only affects Volumetric/Volumetric Geometry/Volumetric Heat Haze modes [S1].
    *   **Velocity Texture:** If `Velocity Texture` (`rendVelTexture`) is set, use it to stretch simulator contents along the direction vector. Overrides Velocity grid channel. Y/Z components flipped [S1].
    *   **Multiplier:** Apply `Motion Blur Multiplier` (`mbmult`) to strength. Can be negative [S1].
8.  **Render Cutter:** If `Use Render Cutter` (`rendUseGizmo`) is enabled, restrict rendering to inside the selected geometric object's volume. `Invert Cutter` (`rendInvGizmo`) restricts to outside. Does not work with Render as Geometry [S1].
9.  **Render as Geometry (V-Ray Only):** If `Render as Geometry` (`geommode`) is enabled, produce result using procedural geometry (multiple transparent layers). Enables Deep Images and Render Elements (Normals, Velocity, Multi Matte). Slows down rendering [S1].
10. **Output:** Accumulate color and alpha. Generate render elements (Material ID, Z-Depth) if enabled [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_shader_volumetric_ray_marching(ray_origin, ray_direction, grid, params):
    # 1. Ray-Box Intersection [G]
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if abs(ray_direction[i]) < 1e-8:
            if ray_origin[i] < grid.min_coord[i] or ray_origin[i] > grid.max_coord[i]:
                return vec4(0.0, 0.0, 0.0, 0.0)
        else:
            t1 = (grid.min_coord[i] - ray_origin[i]) / ray_direction[i]
            t2 = (grid.max_coord[i] - ray_origin[i]) / ray_direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < 0 or t_min > t_max:
        return vec4(0.0, 0.0, 0.0, 0.0)

    # 2. Setup Marching
    step_size = grid.cell_size * (params.rendstep / 100.0)
    if step_size <= 0:
        step_size = grid.cell_size * 0.9  # [G] Fallback to recommended 90%

    t = t_min
    accumulated_color = vec3(0.0)
    accumulated_alpha = 0.0

    # 3. Marching Loop
    while t <= t_max:
        pos = ray_origin + ray_direction * t

        # Border Fade check [S1]
        dist_x = min(pos.x - grid.min_coord.x, grid.max_coord.x - pos.x)
        dist_y = min(pos.y - grid.min_coord.y, grid.max_coord.y - pos.y)
        dist_z = min(pos.z - grid.min_coord.z, grid.max_coord.z - pos.z)
        dist_to_boundary = min(dist_x, min(dist_y, dist_z))

        fade_factor = 1.0
        if dist_to_boundary < params.border_fade:
            fade_factor = dist_to_boundary / params.border_fade

        # Sample Voxel Grid [G]
        voxel_val = sample_grid(grid, pos, params.sampler_type)

        if voxel_val <= 0.0:
            t += step_size
            continue

        # Displacement shift [S1]
        disp_shift = vec3(0.0)
        if params.displacement_enabled:
            if params.displacement_type == "gradient":
                grad = compute_gradient(grid.surface_channel, pos)
                disp_shift = grad * params.displ_amount
            elif params.displacement_type == "surface":
                normal = compute_gradient(grid.surface_channel, pos)
                disp_shift = normal * params.displ_amount
            pos += disp_shift

        # Compute Sample Color & Alpha [S1]
        # Sources do not specify exact channel sampling implementation [G]
        fire_em = grid.channels[params.em_source].sample(pos)
        if params.em_modulate:
            fire_em *= grid.textures[params.em_texture].sample(pos)
        smoke_diff = grid.channels[params.dif_source].sample(pos)
        if params.dif_modulate:
            smoke_diff *= grid.textures[params.dif_texture].sample(pos)
        fire_opa = grid.channels["fire_opacity"].sample(pos) * fade_factor
        smoke_opa = grid.channels["smoke_opacity"].sample(pos) * fade_factor

        sample_alpha = 1.0 - (1.0 - fire_opa) * (1.0 - smoke_opa)
        sample_color = fire_em + smoke_diff

        # Heat Haze [S1]
        if params.rend_heat_haze > 0.0:
            haze_grad = compute_gradient(grid.surface_channel, pos)
            ray_direction = normalize(ray_direction + haze_grad * params.rend_heat_haze)

        # Accumulate [G]
        accumulated_color += sample_color * sample_alpha * (1.0 - accumulated_alpha)
        accumulated_alpha += sample_alpha * (1.0 - accumulated_alpha)

        t += step_size

    return vec4(accumulated_color, accumulated_alpha)

def sample_grid(grid, pos, sampler_type):
    # Compute grid coordinates
    gx = (pos.x - grid.min_coord.x) / grid.cell_size
    gy = (pos.y - grid.min_coord.y) / grid.cell_size
    gz = (pos.z - grid.min_coord.z) / grid.cell_size
    ix, iy, iz = int(gx), int(gy), int(gz)
    fx, fy, fz = gx - ix, gy - iy, gz - iz

    if sampler_type == "box":
        return grid.data[ix, iy, iz]  # [G] Direct cell access
    else:
        # Trilinear interpolation for linear/spherical [G]
        c000 = grid.data[ix, iy, iz]
        c100 = grid.data[ix+1, iy, iz]
        c010 = grid.data[ix, iy+1, iz]
        c110 = grid.data[ix+1, iy+1, iz]
        c001 = grid.data[ix, iy, iz+1]
        c101 = grid.data[ix+1, iy, iz+1]
        c011 = grid.data[ix, iy+1, iz+1]
        c111 = grid.data[ix+1, iy+1, iz+1]
        c00 = c000 * (1-fx) + c100 * fx
        c10 = c010 * (1-fx) + c110 * fx
        c01 = c001 * (1-fx) + c101 * fx
        c11 = c011 * (1-fx) + c111 * fx
        c0 = c00 * (1-fy) + c10 * fy
        c1 = c01 * (1-fy) + c11 * fy
        return c0 * (1-fz) + c1 * fz

def compute_gradient(channel, pos):
    dx = grid.cell_size
    gx = (channel(pos + vec3(dx, 0, 0)) - channel(pos - vec3(dx, 0, 0))) / (2 * dx)
    gy = (channel(pos + vec3(0, dx, 0)) - channel(pos - vec3(0, dx, 0))) / (2 * dx)
    gz = (channel(pos + vec3(0, 0, dx)) - channel(pos - vec3(0, 0, dx))) / (2 * dx)
    return vec3(gx, gy, gz)
```

**Parameters with Typical Values:**
*   `Step %` (`rendstep`): >=90% [S1].
*   `Shadow Step %` (`rendshadstep`): Typically higher than Step % [S1].
*   `Isosurface Level`: 0.5 [S1].
*   `Heat Haze`: 1.0 for normal heat haze [S1].
*   `Motion Blur Multiplier` (`mbmult`): Can be negative [S1].

**Edge Cases and Pitfalls:**
*   **Step % > 100:** Causes artifacts due to skipped cells [S1].
*   **Step % < 90:** Increases render time but captures small details [S1].
*   **Render Cutter and Render as Geometry:** Do not work together [S1].
*   **Grid-based Motion Blur:** Only affects Volumetric/Volumetric Geometry/Volumetric Heat Haze modes, not Mesh/Ocean/Cap/Isosurface [S1].
*   **Velocity Texture:** Y/Z components are flipped (Blue/Green channels) [S1].
*   **Fire Opacity Mode "Fully Visible":** Not suitable for fire+smoke mix [S1].
*   **Scattering "Ray-traced":** Requires V-Ray with Global Illumination enabled [S1].

## Subtopics

### Smoke Color Mapping
Smoke Color Mapping determines the diffuse color of the smoke volume [S1]. It can be based on various cache channels (Temperature, Smoke, Speed, Fuel) or a texture map [S1]. If GI is enabled, external light is needed for the diffuse color to be visible [S1]. The `Based on` parameter specifies the source channel, and `Scattering` controls light scattering inside the volume [S1]. `Modulate` multiplies the color by a texture map if `Based on` is not Texture [S1]. `Constant Color` provides a uniform color for the entire volume [S1]. `RGB` uses the RGB channel directly [S1]. `Disabled` prevents smoke color rendering [S1].

## Operating characteristics
*   **Time Complexity:** Depends on `Step %` and `Shadow Step %`. Lower step sizes increase render time. Grid-based motion blur requires a pre-pass, increasing time and memory usage [S1].
*   **Memory Complexity:** Grid-based motion blur uses more memory. Render as Geometry slows down rendering and may use more memory for procedural geometry [S1].
*   **Measured Performance:** Box sampler is fastest. Linear is 20-30% faster than Spherical. Spherical is smoothest but slower [S1].
*   **Strengths:** Dedicated pipeline for Phoenix FD simulations. Specific controls for velocity, displacement, and opacity. Supports render elements like Normals and Velocity when using Render as Geometry [S1].
*   **Limitations:** Standard Maya materials cannot be used for volumetrics. Render as Geometry slows down rendering. Grid-based motion blur is limited to specific modes [S1].
*   **When to Use:** For Phoenix FD Fire/Smoke simulations. When specific volumetric shading controls are needed. When render elements like Normals or Velocity are required for volumetrics [S1].
*   **When Not to Use:** For simple mesh shading. When render speed is critical and volumetric details are not important. When using modes not supported by Grid-based motion blur [S1].

## Background
The Voxel Shader is part of the Phoenix FD plugin for Maya, developed by Chaos Group. It is designed to work with Phoenix Simulator data. The method is documented in the Chaos documentation for Phoenix for Maya [S1].

## Sources
[S1] Voxel Shader - Phoenix for Maya, https://documentation.chaos.com/space/PHX4MAYA/125768009, fetched 2026-10-29

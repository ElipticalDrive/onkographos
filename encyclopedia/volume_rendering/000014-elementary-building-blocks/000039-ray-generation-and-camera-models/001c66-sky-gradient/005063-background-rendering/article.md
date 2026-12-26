# Background Rendering

Also called: Software Sky Rendering

## Overview
Background Rendering renders the environment behind a volume by treating the background as a distant spherical shell or grid [S4, S5, unofficial]. It solves the problem of compositing a sky or distant environment onto rays that have transmitted through the volume, ensuring that the background color is correctly modulated by the volume's transmittance [S4, unofficial]. It differs from [Sky Gradient](1262-sky-gradient.md) by using a sampled 3D/2D texture representation (equirectangular) and inverse-radius sampling to handle infinite distance, rather than simple analytical interpolation [S4, S5, unofficial]. It differs from [SkyboxRendering](2619-skyboxrendering.md) by using a volumetric accumulation approach on concentric spheres rather than a simple geometric intersection with a cube or sphere [S5, unofficial].

## How it works
**Inputs:**
*   `ray.origin`: Ray origin $(x, y, z)$.
*   `ray.dir`: Ray direction $(x, y, z)$, normalized.
*   `grid.background_reso`: Resolution of the equirectangular background texture (width/height) [S2, S5, unofficial].
*   `grid.background_nlayers`: Number of depth layers in the background spherical grid [S2, S4, S5, unofficial].
*   `grid.background_data`: 3D texture/grid storing background color and density. Layout: 4 channels (RGB + Density) or 3 channels (RGB) depending on implementation. Dimensions: $(2 \cdot \text{background\_reso}, \text{background\_reso}, \text{background\_nlayers})$ [S2, S4, S5, unofficial].
*   `opt.step_size`: Step size parameter for determining sampling density [S2, S4, S5, unofficial].
*   `opt.background_brightness`: Constant brightness added to the final background color [S2, S4, S5, unofficial].
*   `opt.stop_thresh`: Threshold for early ray termination (e.g., $10^{-5}$) [S2, S4, S5, unofficial].
*   `log_transmit`: Logarithm of the accumulated transmittance from the volume rendering pass [S2, S4, S5, unofficial].
*   `ray.world_step`: Physical step size for the current ray [S2, S4, S5, unofficial].

**Outputs:**
*   `out`: Output color buffer (RGB) [S2, S4, S5, unofficial].

**Data Structures:**
*   `ray`: Struct containing `origin` (vec3), `dir` (vec3), `pos` (vec3, current sample position), `l` (vec3, integer grid indices), `world_step` (float, physical step size) [S2, S4, S5, unofficial].
*   `grid`: Struct containing `background_reso` (int), `background_nlayers` (int), `background_data` (tensor/array) [S2, S4, S5, unofficial].

**Steps:**

1.  **Initialize Bounds:**
    Calculate the minimum sampling radius `inner_radius` to ensure sampling starts outside the camera origin [S4, unofficial].
    $$ \text{inner\_radius} = \max(\| \text{ray.origin} \| + 10^{-3}, 1.0) $$
    [S2, S5, unofficial]

2.  **Calculate Sampling Steps:**
    Determine the number of sampling steps `n_steps` based on the grid depth and step size [S5, unofficial].
    $$ \text{n\_steps} = \lfloor \frac{\text{grid.background\_nlayers}}{\text{opt.step\_size}} \rfloor + 2 $$
    [S4, S5, unofficial]

3.  **Iterate Samples (Inverse Radius Spacing):**
    Loop $i$ from $0$ to $\text{n\_steps} - 1$ [S4, S5, unofficial].
    
    a. **Calculate Radius:**
    Compute the radius $r$ for the current concentric sphere [S5, unofficial]. This spacing is denser near the origin and sparser at infinity [S4, unofficial].
    $$ r = \frac{\text{n\_steps}}{\text{n\_steps} - i - 0.5} $$
    [S4, S5, unofficial]

    b. **Check Intersection:**
    If $r < \text{inner\_radius}$, continue to next iteration [S5, unofficial].
    [S2, S4, S5, unofficial]
    
    c. **Intersect Ray with Sphere:**
    Intersect the ray with the sphere of radius $r$ [S4, unofficial]. Let $t$ be the intersection distance. If no intersection, continue.
    [S4, S5, unofficial]
    
    d. **Compute Sample Position:**
    $$ \text{ray.pos} = \text{ray.origin} + t \cdot \text{ray.dir} $$
    [S4, S5, unofficial]
    
    e. **Compute Inverse Radius:**
    $$ \text{invr\_mid} = \frac{1}{\| \text{ray.pos} \|} $$
    [S2, S4, S5, unofficial]
    
    f. **Convert to Grid Coordinates:**
    Convert the normalized position to equirectangular coordinates [S5, unofficial].
    $$ \text{ray.pos}_{\text{norm}} = \text{ray.pos} \cdot \text{invr\_mid} $$
    [S2, S5, unofficial]
    
    Calculate integer lattice indices `ray.l` and fractional offsets `ray.pos` for trilinear interpolation [S2, unofficial].
    $$ \text{ray.l}[0] = \lfloor \text{ray.pos}_{\text{norm}}[0] \cdot \text{grid.background\_reso} \cdot 2 \rfloor $$
    $$ \text{ray.l}[1] = \lfloor \text{ray.pos}_{\text{norm}}[1] \cdot \text{grid.background\_reso} \rfloor $$
    $$ \text{ray.l}[2] = \lfloor (1.0 - \text{invr\_mid}) \cdot \text{grid.background\_nlayers} - 0.5 \rfloor $$
    [S2, S4, S5, unofficial]
    
    Clamp indices to valid bounds:
    $$ \text{ray.l}[0] \in [0, 2 \cdot \text{grid.background\_reso} - 1] $$
    $$ \text{ray.l}[1] \in [0, \text{grid.background\_reso} - 1] $$
    $$ \text{ray.l}[2] \in [0, \text{grid.background\_nlayers} - 1] $$
    [S2, S4, S5, unofficial]
    
    Compute fractional part:
    $$ \text{ray.pos}[j] = \text{ray.pos}_{\text{norm}}[j] \cdot \text{scale}_j - \text{ray.l}[j] $$
    [S4, S5, unofficial]

    g. **Sample Density and Color:**
    Trilinearly interpolate density $\sigma$ and color $C$ from `grid.background_data` using `ray.l` and `ray.pos` [S4, unofficial].
    $$ \sigma = \text{trilerp}(\text{grid.background\_data}, \text{ray.l}, \text{ray.pos}, \text{channel}=\text{density}) $$
    $$ C_i = \text{trilerp}(\text{grid.background\_data}, \text{ray.l}, \text{ray.pos}, \text{channel}=i) \cdot C_0 + 0.5 $$
    Where $C_0$ is the SH DC factor (typically 1 or derived from spherical harmonics) [S4, unofficial]. The addition of 0.5 and clamping suggests a specific encoding (e.g., normalized to [-0.5, 0.5] or similar) [S5, unofficial].
    [S2, S4, S5, unofficial]
    
    h. **Compute Attenuation:**
    If $\sigma > 0$:
    $$ \text{pcnt} = (\text{invr\_last} - \text{invr\_mid}) \cdot \text{ray.world\_step} \cdot \sigma $$
    [S4, S5, unofficial]
    
    Calculate weight:
    $$ \text{weight} = e^{\text{log\_transmit}} \cdot (1 - e^{-\text{pcnt}}) $$
    [S4, S5, unofficial]
    
    Update log transmittance:
    $$ \text{log\_transmit} \leftarrow \text{log\_transmit} - \text{pcnt} $$
    [S4, S5, unofficial]
    
    Accumulate color:
    $$ \text{outv}[i] \leftarrow \text{outv}[i] + \text{weight} \cdot \max(C_i, 0) $$
    [S2, S4, S5, unofficial]
    
    Update `invr_last`:
    $$ \text{invr\_last} = \text{invr\_mid} $$
    [S2, S4, S5, unofficial]

    i. **Early Termination:**
    If $e^{\text{log\_transmit}} < \text{opt.stop\_thresh}$, break loop [S5, unofficial].
    [S2, S4, S5, unofficial]

4.  **Final Composition:**
    Add the residual transmittance multiplied by the background brightness [S4, unofficial].
    $$ \text{out}[i] = \text{outv}[i] + e^{\text{log\_transmit}} \cdot \text{opt.background\_brightness} $$
    [S2, S4, S5, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_background(ray_origin, ray_dir, grid, opt, log_transmit, ray_world_step):
    # 1. Initialize bounds
    inner_radius = max(vector_norm(ray_origin) + 1e-3, 1.0)
    
    # 2. Calculate steps
    n_steps = int(grid.background_nlayers / opt.step_size) + 2
    
    # Initialize output and tracking variables
    outv = [0.0, 0.0, 0.0]
    invr_last = 1.0 / inner_radius
    
    # 3. Iterate samples
    for i in range(n_steps):
        # a. Calculate radius
        r = n_steps / (n_steps - i - 0.5)
        
        # b. Check intersection
        if r < inner_radius:
            continue
            
        # c. Intersect ray with sphere of radius r
        # Solve |origin + t * dir|^2 = r^2 => t^2 + 2*t*(origin.dir) + |origin|^2 - r^2 = 0
        a = 1.0
        b = 2.0 * dot(ray_origin, ray_dir)
        c = dot(ray_origin, ray_origin) - r * r
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0:
            continue
            
        sqrt_disc = sqrt(discriminant)
        t = (-b + sqrt_disc) / (2 * a) # Fixed: use + for forward intersection
        
        if t < 0:
            continue
            
        # d. Compute sample position
        ray_pos = [ray_origin[0] + t * ray_dir[0], ray_origin[1] + t * ray_dir[1], ray_origin[2] + t * ray_dir[2]]
        
        # e. Compute inverse radius
        invr_mid = 1.0 / vector_norm(ray_pos)
        
        # f. Convert to grid coordinates
        ray_pos_norm = [ray_pos[0] * invr_mid, ray_pos[1] * invr_mid, ray_pos[2] * invr_mid]
        
        # Calculate integer indices
        l_x = floor(ray_pos_norm[0] * grid.background_reso * 2)
        l_y = floor(ray_pos_norm[1] * grid.background_reso)
        l_z = floor((1.0 - invr_mid) * grid.background_nlayers - 0.5)
        
        # Clamp indices
        l_x = clamp(l_x, 0, grid.background_reso * 2 - 1)
        l_y = clamp(l_y, 0, grid.background_reso - 1)
        l_z = clamp(l_z, 0, grid.background_nlayers - 1)
        
        # Compute fractional offsets
        frac_x = ray_pos_norm[0] * grid.background_reso * 2 - l_x
        frac_y = ray_pos_norm[1] * grid.background_reso - l_y
        frac_z = (1.0 - invr_mid) * grid.background_nlayers - 0.5 - l_z
        
        # g. Sample density and color
        sigma = trilinear_interpolate(grid.background_data, l_x, l_y, l_z, frac_x, frac_y, frac_z, channel=3) # Channel 3 is density
        
        if sigma > 0:
            # h. Compute attenuation
            pcnt = (invr_last - invr_mid) * ray_world_step * sigma
            
            weight = exp(log_transmit) * (1.0 - exp(-pcnt))
            
            # Accumulate color
            for c in range(3):
                color_val = trilinear_interpolate(grid.background_data, l_x, l_y, l_z, frac_x, frac_y, frac_z, channel=c)
                # Apply SH DC factor C0 (assumed 1.0 if not specified, code adds 0.5 bias)
                color_val = color_val * 1.0 + 0.5
                outv[c] += weight * max(color_val, 0.0)
            
            # Update log transmittance
            log_transmit -= pcnt
            
            # Update invr_last
            invr_last = invr_mid
            
            # i. Early termination
            if exp(log_transmit) < opt.stop_thresh:
                break
                
    # 4. Final composition
    residual = exp(log_transmit) * opt.background_brightness
    out = [outv[0] + residual, outv[1] + residual, outv[2] + residual]
    
    return out

def vector_norm(v):
    return sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def clamp(x, min_val, max_val):
    return max(min_val, min(max_val, x))

def floor(x):
    return int(x) if x >= 0 else int(x) - (1 if x != int(x) else 0)

def trilinear_interpolate(grid, x, y, z, fx, fy, fz, channel):
    # Standard trilinear interpolation assuming grid is accessed as grid[z][y][x][channel]
    x1, y1, z1 = x, y, z
    x2, y2, z2 = min(x + 1, grid.width - 1), min(y + 1, grid.height - 1), min(z + 1, grid.depth - 1)
    v000 = grid[z1][y1][x1][channel]
    v100 = grid[z1][y1][x2][channel]
    v010 = grid[z1][y2][x1][channel]
    v110 = grid[z1][y2][x2][channel]
    v001 = grid[z2][y1][x1][channel]
    v101 = grid[z2][y1][x2][channel]
    v011 = grid[z2][y2][x1][channel]
    v111 = grid[z2][y2][x2][channel]
    c00 = v000 + fx * (v100 - v000)
    c01 = v010 + fx * (v110 - v010)
    c10 = v001 + fx * (v101 - v001)
    c11 = v011 + fx * (v111 - v011)
    c0 = c00 + fy * (c01 - c00)
    c1 = c10 + fy * (c11 - c10)
    return c0 + fz * (c1 - c0)
```

## Subtopics

### [Background Rendering Kernel (Forward)](14913-background-rendering-kernel-forward.md)
A CUDA kernel that renders the background color for rays that have transmitted through the volume. It composites the background environment onto the accumulated volume color for rays that have not been fully occluded.

### [Skybox Rendering with Procedural Shading](16291-skybox-rendering-with-procedural-shading.md)
A procedural sky rendered on a back-face culled sphere using a custom shader material, combining horizon/zenith gradients, ground reflection, tiling noise clouds, and a sun disk with glow. It differs from kernel-based forward rendering by computing the background color per-fragment via analytical functions and noise sampling rather than precomputing or accumulating contributions in a separate pass.

### [Background Color Resolution](18468-background-color-resolution.md)
Provides a known, distinguishable background color to enable the recovery of volume density and transparency along a ray. It solves the ambiguity inherent in black or monochrome backgrounds where high light intensity with low density is indistinguishable from low light intensity with high density.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of sampling steps (`n_steps`). $N$ scales with `background_nlayers` and inversely with `step_size` [S4, S5, unofficial].
*   **Memory Complexity:** $O(\text{background\_reso}^2 \cdot \text{background\_nlayers})$ for the background grid storage [S2, S4, S5, unofficial].
*   **Performance:** Efficient for distant backgrounds as it avoids intersecting with complex geometry. The inverse-radius sampling ensures constant angular resolution, which is efficient for sky rendering [S5, unofficial].
*   **Strengths:** Handles infinite distance naturally; integrates seamlessly with volumetric transmittance; supports complex environment maps via equirectangular projection [S4, S5, unofficial].
*   **Limitations:** Requires pre-computed or learned background grid; sampling density is fixed by `n_steps` and may not adapt to local scene complexity; numerical stability issues if `log_transmit` is very small (handled by early exit at -25) [S4, S5, unofficial].
*   **When to use:** When a detailed environment map is needed behind a volume, or when the background requires volumetric accumulation on concentric spheres [S4, S5, unofficial].
*   **When not to use:** For simple sky gradients where analytical functions suffice ([Sky Gradient](1262-sky-gradient.md)), or when the background is static and can be rendered in a separate pass without volumetric interaction [S6, unofficial].

## Background
Background rendering in volume rendering often involves compositing a sky or environment map behind the volume [S4, unofficial]. Early software techniques included scrolling bitmaps for 4 DOF engines, textured planes, and fish-eye sky textures [S6, unofficial]. Modern neural volume rendering methods, such as those in Plenoxels and Svox2, use learned 3D grids or equirectangular textures to represent the background [S2, S4, S5, unofficial]. The concentric sphere intersector with inverse-radius sampling is a specific technique to sample these backgrounds efficiently, ensuring constant angular resolution [S4, S5, unofficial].

## Sources
[S1] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S2] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S3] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
[S4] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S5] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
[S6] Realtime Voxel Landscape Engines - Part 5 - Quality Improvement, https://www.flipcode.com/archives/Realtime_Voxel_Landscape_Engines-Part_5_Quality_Improvement.shtml, fetched 2026-10-30 (unofficial)

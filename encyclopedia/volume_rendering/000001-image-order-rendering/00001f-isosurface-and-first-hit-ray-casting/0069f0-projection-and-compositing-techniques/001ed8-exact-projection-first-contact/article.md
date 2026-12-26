# Exact Projection First Contact

Also called: FHC, First Hit, First-Hit Compositing, FirstHitShader

## Overview
Exact Projection First Contact is a volume rendering technique that terminates ray marching at the first voxel whose value exceeds a specified density threshold, rendering only the visible surface intersection [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]. Unlike standard volume rendering which composites all samples along the ray, this method isolates specific anatomical or material structures by discarding all data behind the first hit [S4, unofficial]. It distinguishes itself from siblings like [Average Intensity Projection with IsoSurface Detection](1337-average-intensity-projection-with-isosurface-detection.md) by providing a hard occlusion boundary rather than an intensity-weighted average, and from [Isosurface Depth Sorting and Compositing](18568-isosurface-depth-sorting-and-compositing.md) by avoiding the computational overhead of sorting multiple surfaces [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture (scalar field), a camera position, a view ray direction, a rendering threshold (`u_renderthreshold`), and optional lighting parameters [S2, unofficial][S4, unofficial].
*   **Output:** A fragment color and alpha value representing the first visible surface [S2, unofficial][S4, unofficial].

**Data Structures:**
*   **Volume Texture:** A 3D texture (e.g., `THREE.Data3DTexture` or GLSL `sampler3D`) storing scalar density values. Typically uses `RedFormat` and `FloatType` for precision [S1, unofficial].
*   **Ray Parameters:** Origin (`startPos`), direction (`rayDir`), and intersection distances with the volume bounding box (`t_hit.x` for entry, `t_hit.y` for exit) [S4, unofficial].

**Algorithm Steps:**

1.  **Ray-Volume Intersection:**
    Compute the entry ($t_{entry}$) and exit ($t_{exit}$) distances of the ray intersecting the unit cube $[0,1]^3$ using the slab method [S4, unofficial].
    *   If $t_{entry} > t_{exit}$, the ray misses the volume; discard the fragment [S4, unofficial].
    *   Clamp $t_{entry}$ to be at least $0.0$ to ensure the start point is in front of the camera [S4, unofficial].
    *   Initialize the previous point $P_{prev}$ to $Origin + t_{entry} \cdot RayDir$ and sample the volume value $V_{prev}$ at $P_{prev}$ [S4, unofficial].

2.  **Ray Marching Loop:**
    Iterate from $t = t_{entry}$ to $t = t_{exit}$ with a step size $dt$ [S4, unofficial].
    *   **Step Size Calculation:** Compute $dt$ based on the inverse of the volume dimensions and the absolute ray direction components to ensure consistent voxel traversal [S2, unofficial][S4, unofficial].
        $$ dt = \min \left( \frac{\Delta x}{|r_x|}, \frac{\Delta y}{|r_y|}, \frac{\Delta z}{|r_z|} \right) $$
        Where $\Delta$ represents the distance to the next voxel boundary in each dimension [S2, unofficial].
    *   **Advance:** Update $P_{curr} = P_{prev} + dt \cdot RayDir$ [S4, unofficial].
    *   **Sample:** Sample the volume at $P_{curr}$ to get $V_{curr}$ [S4, unofficial].

3.  **First Hit Detection:**
    *   Check if $V_{curr} \ge u\_renderthreshold$ [S4, unofficial].
    *   If true, perform **Linear Interpolation** to find the exact surface point between $P_{prev}$ and $P_{curr}$:
        $$ \alpha_{interp} = \frac{u\_renderthreshold - V_{prev}}{V_{curr} - V_{prev}} $$
        $$ P_{surface} = mix(P_{prev}, P_{curr}, \alpha_{interp}) $$
        $$ V_{surface} = mix(V_{prev}, V_{curr}, \alpha_{interp}) $$
    *   Break the loop immediately upon finding the first hit [S4, unofficial].
    *   If false, update $P_{prev} = P_{curr}$ and $V_{prev} = V_{curr}$, and continue to the next iteration [S4, unofficial].

4.  **Shading and Lighting:**
    *   If a hit was found, calculate the surface normal $N$ at $P_{surface}$ using the gradient of the volume data [S3, unofficial][S4, unofficial].
    *   Compute lighting using a model such as Blinn-Phong or PBR, using $N$, the light direction, and $V_{surface}$ [S1, unofficial][S4, unofficial].
    *   If no hit was found (ray passed through all voxels below threshold), output black or transparent [S2, unofficial].

5.  **Output:**
    *   Apply optional ambient occlusion and shadow factors [S2, unofficial].
    *   Output the final color: $FragColor = vec4(shadedColor \cdot occlusion \cdot shadow, 1.0)$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def exact_projection_first_contact(ray_origin, ray_dir, volume_texture, threshold, t_near, t_far, color_map):
    """
    Renders the first voxel along the ray that exceeds the threshold.
    """
    # 1. Ray-Volume Intersection (Slab Method)
    # Calculate t_hit.x (entry) and t_hit.y (exit) for unit cube [0,1]^3
    t_entry, t_exit = compute_slab_intersection(ray_origin, ray_dir)
    
    # Discard if no intersection
    if t_entry > t_exit:
        return vec4(0.0, 0.0, 0.0, 0.0)
    
    # Clamp entry to ensure it is in front of camera
    t_current = max(t_entry, 0.0)
    
    # Initialize previous sample
    point_prev = ray_origin + t_current * ray_dir
    value_prev = sample_volume(volume_texture, point_prev)
    
    # Safety counter
    max_iterations = 2000
    iterations = 0
    
    # 2. Ray Marching
    while t_current < t_exit and iterations < max_iterations:
        # Calculate step size dt
        dt = compute_step_size(ray_dir, volume_dimensions)
        
        # Advance
        t_current += dt
        point_curr = ray_origin + t_current * ray_dir
        
        # Sample
        value_curr = sample_volume(volume_texture, point_curr)
        
        # 3. First Hit Detection
        if value_curr >= threshold:
            # Linear interpolation for exact surface
            alpha_interp = (threshold - value_prev) / (value_curr - value_prev)
            surface_point = mix(point_prev, point_curr, alpha_interp)
            surface_value = mix(value_prev, value_curr, alpha_interp)
            
            # 4. Shading
            normal = calculate_gradient_normal(volume_texture, surface_point)
            base_color = lookup_color(color_map, surface_value)
            shaded_color = calculate_lighting(normal, -ray_dir, surface_point, base_color)
            
            # Optional: Occlusion and Shadow
            occlusion = calculate_ambient_occlusion(surface_point)
            shadow = calculate_shadow(surface_point)
            
            final_color = shaded_color * occlusion * shadow
            return vec4(final_color, 1.0)
        
        # Update previous for next iteration
        value_prev = value_curr
        point_prev = point_curr
        iterations += 1
        
    # No hit found
    return vec4(0.0, 0.0, 0.0, 0.0)

# Helper definitions (standard operations)
def compute_slab_intersection(origin, dir):
    # Standard slab method for unit cube [0,1]^3
    t_min = (0.0 - origin) / dir
    t_max = (1.0 - origin) / dir
    entry = max(min(t_min.x, t_max.x), min(t_min.y, t_max.y), min(t_min.z, t_max.z))
    exit_ = min(max(t_min.x, t_max.x), max(t_min.y, t_max.y), max(t_min.z, t_max.z))
    return entry, exit_

def sample_volume(tex, point):
    # Trilinear interpolation from 3D texture
    return tex.trilinear_sample(point)

def compute_step_size(dir, dims):
    # Step size based on inverse volume dimensions and absolute ray direction
    dt_vec = vec3(1.0 / (abs(dir.x) * dims.x), 1.0 / (abs(dir.y) * dims.y), 1.0 / (abs(dir.z) * dims.z))
    return min(dt_vec.x, min(dt_vec.y, dt_vec.z))

def calculate_gradient_normal(tex, point):
    # Central differences for normal estimation
    eps = 1.0 / dims
    dx = tex.trilinear_sample(point + vec3(eps.x, 0, 0)) - tex.trilinear_sample(point - vec3(eps.x, 0, 0))
    dy = tex.trilinear_sample(point + vec3(0, eps.y, 0)) - tex.trilinear_sample(point - vec3(0, eps.y, 0))
    dz = tex.trilinear_sample(point + vec3(0, 0, eps.z)) - tex.trilinear_sample(point - vec3(0, 0, eps.z))
    return normalize(vec3(dx, dy, dz))

def lookup_color(map_tex, value):
    # 1D texture lookup for color mapping
    return map_tex.trilinear_sample(vec3(value, 0.5, 0.5))

def calculate_lighting(normal, light_dir, point, base_color):
    # Blinn-Phong shading model
    diffuse = max(dot(normal, light_dir), 0.0) * base_color
    specular = pow(max(dot(reflect(-light_dir, normal), normalize(camera_pos - point)), 0.0), 32.0)
    return diffuse + specular

def calculate_ambient_occlusion(point):
    # Standard AO approximation [G]
    return 0.8

def calculate_shadow(point):
    # Standard shadow approximation [G]
    return 1.0
```

**Parameters:**
*   `u_renderthreshold`: The density threshold value. Sampling continues until a voxel value exceeds this value [S4, unofficial].
*   `steps`: Number of ray marching steps. Default 200 in constructor, overridden to 500 in some implementations [S1, unofficial].
*   `MAX_LAYERS`: Maximum number of iso-surface layers supported, set to 3 [S1, unofficial].
*   `iso_values`: Array of iso-values for each layer. Initialized to `[0.5, -1, -1]`. `-1` indicates an inactive layer [S1, unofficial].
*   `opacities`: Array of opacity/intensity values for each layer. Initialized to `[1.0, -1, -1]`. `-1` indicates an inactive layer [S1, unofficial].
*   `render_mode`: Integer flag; value `0` selects First-Hit Compositing [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Ray Direction Normalization:** The ray direction interpolated from the vertex shader may not be normalized. It must be explicitly normalized before use to ensure correct step sizes and lighting calculations [S4, unofficial].
*   **Precision:** Linear interpolation is used to mitigate the "staircase" artifacts inherent in voxel-based ray marching [S4, unofficial].
*   **No Hit:** If the ray passes through the entire volume without exceeding the threshold, the fragment should be discarded or rendered as black/transparent [S2, unofficial].

## Subtopics

### Average Intensity Projection with IsoSurface Detection
Renders the average intensity of voxels within a density range, detecting iso-surfaces for shading. Choose when you need to see internal structure density rather than just the surface boundary [1337-average-intensity-projection-with-isosurface-detection.md].

### Isosurface Depth Sorting and Compositing
Renders multiple iso-surfaces by sorting them by depth and compositing them. Choose when you need to visualize multiple distinct layers simultaneously, accepting higher computational cost [18568-isosurface-depth-sorting-and-compositing.md].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of steps along the ray until the first hit or exit [S2, unofficial][S4, unofficial]. In dense volumes with low thresholds, $N$ is small. In sparse volumes with high thresholds, $N$ approaches the full ray length [S2, unofficial][S4, unofficial].
*   **Memory Complexity:** $O(1)$ per fragment, excluding the storage of the volume texture itself [S4, unofficial].
*   **Strengths:**
    *   High performance for surface visualization as it avoids compositing the entire ray [S1, unofficial].
    *   Exact surface location via interpolation reduces aliasing artifacts [S4, unofficial].
    *   Simple implementation suitable for real-time applications [S1, unofficial].
*   **Limitations:**
    *   Cannot see through the surface; internal structures are occluded [S4, unofficial].
    *   Sensitive to threshold selection; incorrect thresholds may hide or expose unwanted structures [S1, unofficial].
    *   May produce "holes" if the threshold is too high for certain regions [S4, unofficial].
*   **When to Use:** Ideal for visualizing specific anatomical structures (e.g., bones in CT scans) or material boundaries where occlusion is desired [S1, unofficial].
*   **When Not to Use:** When internal density distribution or transparency is required [S4, unofficial].

## Background
Exact Projection First Contact originated as a technique for efficient volume visualization in medical imaging, particularly for MRI and CT scans [S1, unofficial]. It was implemented in various open-source projects such as `volume_vis` (niklasgruener) and `Vis1_Direct_Volume_Rendering_2022W` (Masdaofdisasda) to provide real-time, interactive exploration of volumetric data [S1, unofficial][S4, unofficial]. The method leverages the slab method for ray-box intersection and linear interpolation for surface refinement, drawing from standard computer graphics lecture materials on direct volume rendering [S4, unofficial].

## Sources
[S1] niklasgruener/volume_vis, https://github.com/niklasgruener/volume_vis, fetched 2026-10-26 (unofficial)
[S2] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S3] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S4] Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, https://github.com/Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, fetched 2026-10-26 (unofficial)

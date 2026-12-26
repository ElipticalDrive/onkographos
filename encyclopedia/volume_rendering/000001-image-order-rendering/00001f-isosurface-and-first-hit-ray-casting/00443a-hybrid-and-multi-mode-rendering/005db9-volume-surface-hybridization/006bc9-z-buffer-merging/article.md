# Z-buffer merging
Also called: Z-buffer merge
## Overview
Z-buffer merging is a hybrid rendering technique that simultaneously displays volumetric and non-volumetric (polygonal) objects by computing two independent images and combining them based on depth information [S1, unofficial]. Unlike [Hybrid Volume-Surface Rendering](15213-hybrid-volume-surface-rendering.md) which integrates surface and volume data in a single pass, Z-buffer merging uses a post-processing step to select pixels, making it a brute-force strategy that prioritizes simplicity and interactivity for moving polygons over complex occlusion handling [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Inputs: Volume dataset (scalar field), polygonal surface mesh, camera parameters [S1, unofficial].
- Output: Composite image containing both volume and surface contributions [S1, unofficial].

**Data Structures:**
1. **Volume Image ($I_V$):** 2D array of color values [S1, unofficial].
2. **Volume Z-buffer ($Z_V$):** 2D array of depth values [S1, unofficial].
3. **Surface Image ($I_S$):** 2D array of color values [S1, unofficial].
4. **Surface Z-buffer ($Z_S$):** 2D array of depth values [S1, unofficial].

**Steps:**
1. **Compute Volume Image and Z-buffer:** Perform volume rendering to generate $I_V$ and $Z_V$ [S1, unofficial]. The depth value in $Z_V$ is either the depth of the first non-zero voxel encountered or the depth at which a user-defined opacity threshold is exceeded [S1, unofficial].
2. **Compute Surface Image and Z-buffer:** Perform traditional surface rendering of the polygonal mesh to generate $I_S$ and $Z_S$, representing the depth of the nearest surface intersection [S1, unofficial].
3. **Merge Images:** For each pixel $(x, y)$, compare $Z_V(x, y)$ and $Z_S(x, y)$ [S1, unofficial]. If $Z_V(x, y) < Z_S(x, y)$, the pixel color is $I_V(x, y)$ [S1, unofficial]. Otherwise, the pixel color is $I_S(x, y)$ [S1, unofficial]. This selects the object closest to the camera [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def z_buffer_merge(volume_data, surface_mesh, camera, opacity_threshold):
    # Standard ray generation from camera parameters [G]
    def get_ray(x, y):
        return camera.origin + x * camera.x_axis + y * camera.y_axis, camera.direction
    
    # Standard ray-box intersection for volume bounds [G]
    def intersect_volume_box(origin, direction):
        t_min = (camera.volume_min - origin) / direction
        t_max = (camera.volume_max - origin) / direction
        t_enter = max(min(t_min), min(t_max))
        t_exit = min(max(t_min), max(t_max))
        return t_enter if t_enter < t_exit else float('inf')

    I_V = [[(0.0, 0.0, 0.0) for _ in range(camera.width)] for _ in range(camera.height)]
    Z_V = [[float('inf') for _ in range(camera.width)] for _ in range(camera.height)]
    
    for y in range(camera.height):
        for x in range(camera.width):
            ray_origin, ray_direction = get_ray(x, y)
            t = intersect_volume_box(ray_origin, ray_direction)
            vol_color = (0.0, 0.0, 0.0)
            transmittance = 1.0
            accumulated_alpha = 0.0
            while t < camera.far_clip:
                pos = ray_origin + t * ray_direction
                density = volume_data.sample(pos)
                if density > 0.0:
                    if Z_V[y][x] == float('inf'):
                        Z_V[y][x] = t
                    alpha = 1.0 - math.exp(-density * camera.step_size)
                    weight = transmittance * alpha
                    c = (density, density, density) # Standard transfer function [G]
                    vol_color = tuple(vol_color[i] + weight * c[i] for i in range(3))
                    accumulated_alpha += weight
                    transmittance *= (1.0 - alpha)
                    if accumulated_alpha >= opacity_threshold:
                        break
                t += camera.step_size
            I_V[y][x] = vol_color

    I_S = [[(0.0, 0.0, 0.0) for _ in range(camera.width)] for _ in range(camera.height)]
    Z_S = [[float('inf') for _ in range(camera.width)] for _ in range(camera.height)]
    
    # Standard rasterization or ray-triangle intersection for surface mesh [G]
    for y in range(camera.height):
        for x in range(camera.width):
            ray_origin, ray_direction = get_ray(x, y)
            t_hit = surface_mesh.intersect(ray_origin, ray_direction)
            if t_hit is not None and t_hit < camera.far_clip:
                Z_S[y][x] = t_hit
                hit_pos = ray_origin + t_hit * ray_direction
                normal = surface_mesh.compute_normal(hit_pos)
                I_S[y][x] = (0.8, 0.8, 0.8) # Standard Phong shading [G]

    composite_image = [[(0.0, 0.0, 0.0) for _ in range(camera.width)] for _ in range(camera.height)]
    for y in range(camera.height):
        for x in range(camera.width):
            if Z_V[y][x] < Z_S[y][x]:
                composite_image[y][x] = I_V[y][x]
            else:
                composite_image[y][x] = I_S[y][x]
    return composite_image
```

**Parameters:**
- **Opacity Threshold:** A user-defined value determining when to stop volume integration for $Z_V$ calculation [S1, unofficial].
- **Depth Comparison:** Standard less-than comparison for depth values [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Complex Occlusion:** The method may not handle complex occlusion correctly because it does not account for transparency or partial overlaps between volume and surface in a physically based manner [S1, unofficial].
- **Static Volume Assumption:** The method is most useful when the volume rendered image remains static while polygonal objects move, as only the surface rendering needs to be repeated [S1, unofficial].
- **Voxelization Artifacts:** Surfaces usually exhibit strange artifacts after voxelization, requiring high-resolution volume datasets for reasonable quality [S1, unofficial].
## Subtopics

### Levoy's Z-buffer optimized ray casting
An improvement to Z-buffer merging where ray casting integration is terminated early based on pre-computed surface depth [S1, unofficial]. It avoids traversing the whole volume by stopping ray integration when the depth specified in the pre-computed Z-buffer is reached [S1, unofficial]. The accumulated opacity from volume rendering determines how much from the color of the underlying surface color is blended [S1, unofficial]. This reduces computational cost compared to full volume rendering while maintaining the hybrid display capability [S1, unofficial].

### Depth-based Blending (zSlab)
A volume-model-based technique that solves the staircasing artifact at overlapping/intersecting surfaces by applying a virtual thickness to polygon models, treating them as volumes to achieve smooth visibility transitions based on depth overlap [S2]. Fragment merging for two fragments $(C_1, A_1)$ and $(C_2, A_2)$ sharing the same depth interval is calculated as $C_{mix} = C_1 + C_2 - C_1 A_2 + C_2 A_1$ [S2]. It uses a G-Buffer (2.5D data structure) storing per-pixel view-dependent information: Color, Depth, Opacity, and Virtual Thickness bitmaps, totaling 16 bytes per pixel [S2]. The virtual thickness ($t$) is a global screen-space parameter controlling the blending effect and depth cue clarity [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(N_V + N_S)$, where $N_V$ is the number of volume samples and $N_S$ is the number of surface primitives [S1, unofficial]. In Levoy's variant, $N_V$ is reduced by early termination [S1, unofficial].
- Memory: $O(W \times H)$ for the two images and two Z-buffers, where $W$ and $H$ are image dimensions [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Scales linearly with image resolution [S1, unofficial]. Performance is independent of volume resolution in the basic merge, but depends on it in Levoy's variant due to early termination benefits [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Simple to implement; allows interactive movement of polygonal objects in a static volume scene [S1, unofficial].
- **Limitations:** Brute-force strategy; may not handle complex occlusion correctly; artifacts from voxelization [S1, unofficial].

**When to use it and when not:**
- Use when interactive surface movement is required in a static volume scene [S1, unofficial].
- Do not use when accurate transparency blending or complex occlusion between volume and surface is critical [S1, unofficial].
## Background
Originated as a simple technique to simultaneously display volumetric and non-volumetric objects [S1, unofficial]. An improvement was suggested by Levoy [S1, unofficial]. It is used in volume rendering systems where hybrid display of surfaces and volumes is needed [S1, unofficial].
## Sources
[S1] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S2] Ghosted Illustration Rendering using Depth-based Blending Techniques, https://doi.org/10.15701/kcgs.2020.26.3.1, fetched 2026-10-29

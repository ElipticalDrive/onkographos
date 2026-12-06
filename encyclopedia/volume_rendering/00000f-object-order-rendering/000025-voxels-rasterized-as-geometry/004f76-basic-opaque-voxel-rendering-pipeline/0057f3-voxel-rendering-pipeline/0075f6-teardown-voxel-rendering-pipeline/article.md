# Teardown Voxel Rendering Pipeline

Also called: Multi-Volume Voxel Engine, Voxel Ray Marching with Bounding Box Rasterization

## Overview
The Teardown Voxel Rendering Pipeline is a custom rendering architecture that avoids a single massive axis-aligned volume by organizing scene geometry into thousands of smaller, internally axis-aligned voxel volumes [S1, unofficial]. This structure enables real-time environmental destruction and volumetric rendering without relying on traditional polygon-based meshes, except for specific surface types like water and power lines [S1, unofficial]. It differs from traditional destruction games by making destruction the central mechanic, leveraging voxels' ease of use for destructive physics [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scene geometry partitioned into thousands of discrete voxel volumes. Each volume contains its own axis-aligned grid, bounding box, and indexed material palette. A separate occlusion-only voxel structure is maintained for ray marching [S1, unofficial].
*   **Output:** A rendered frame composed of volumetric data, with reflections computed via Screen Space Reflections (SSR) [S1, unofficial].

**Data Structures:**
1.  **Discrete Voxel Volumes:** The scene is partitioned into thousands of individual volumes, each internally axis-aligned [S1, unofficial].
2.  **Occlusion-Only Structure:** A separate voxel data structure containing only 3D occlusion information for ray tracing, deliberately excluding color data to optimize access [S1, unofficial].
3.  **Indexed Material Palettes:** Each object/volume maintains its own palette for material lookup after hit detection [S1, unofficial].

**Steps:**
1.  **Partitioning:** Organize all destructible geometry into thousands of smaller voxel volumes, ensuring each volume remains axis-aligned internally [S1, unofficial].
2.  **Collision Detection:** Perform collision detection using voxel-vs-voxel checks executed on the CPU [S1, unofficial].
3.  **Bounding Box Rasterization:** For primary rays, rasterize a bounding box for each individual object or volume [S1, unofficial].
4.  **Ray Marching:** Raymarch the visual grid of the object within a fragment shader to determine the exact hit voxel [S1, unofficial].
5.  **Material Lookup:** After hit detection, perform material lookup using indexed palettes specific to each object [S1, unofficial].
6.  **Reflections:** Compute reflection color using Screen Space Reflections (SSR) rather than full path tracing to maintain performance [S1, unofficial].
7.  **Rendering:** Execute all rendering on the GPU using purely volumetric data, excluding triangles except for water surfaces and power lines [S1, unofficial].

**Formulas:**
Ray generation: $R(t) = O + t \cdot D$, where $O$ is the camera origin, $D$ is the normalized direction vector, and $t > 0$ is the distance [G].
Marching step: $P_{next} = P_{curr} + \Delta t \cdot D$, where $\Delta t$ is the voxel grid step size [G].

**Parameters:**
*   **Minimum Recommended GPU:** NVIDIA GeForce 1070 (tested successfully on older 970 models) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Ray marching within fragment shaders requires careful step size management to avoid missing thin voxels or artifacts [G].
*   **Boundaries:** The separation between discrete volumes must be handled to avoid gaps or overlaps in the visual grid [G].
*   **Degenerate Input:** Empty volumes should be skipped during rasterization to save performance [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(scene_volumes, camera, framebuffer):
    # 1. CPU-side Collision Detection
    for volume in scene_volumes:
        if volume.is_active:
            for other in scene_volumes:
                if other is volume or not other.is_active:
                    continue
                if (volume.aabb.min.x <= other.aabb.max.x and volume.aabb.max.x >= other.aabb.min.x and
                    volume.aabb.min.y <= other.aabb.max.y and volume.aabb.max.y >= other.aabb.min.y and
                    volume.aabb.min.z <= other.aabb.max.z and volume.aabb.max.z >= other.aabb.min.z):
                    # CPU-side voxel vs voxel collision check
                    pass

    # 2. GPU-side Rendering
    for volume in scene_volumes:
        if not volume.is_visible:
            continue

        # 3. Rasterize Bounding Box
        screen_min, screen_max = project_aabb_to_screen(volume.aabb, camera.projection, camera.view)
        for y in range(screen_min.y, screen_max.y + 1):
            for x in range(screen_min.x, screen_max.x + 1):
                # 4. Generate Ray
                ray_origin, ray_dir = unproject_pixel(x, y, camera)
                
                # 5. Ray March Visual Grid
                hit = march_grid(volume.visual_grid, ray_origin, ray_dir)
                
                if hit is not None:
                    # 6. Material Lookup
                    material_id = volume.palette[hit.index]
                    base_color = lookup_palette(material_id)
                    
                    # 7. Reflections (SSR)
                    reflected_color = trace_ssr(ray_origin, hit.position, ray_dir, framebuffer)
                    
                    # 8. Blend & Write
                    final_color = composite(base_color, reflected_color)
                    framebuffer.store(x, y, final_color)

    # 9. Special Cases: Non-Voxel Geometry
    rasterize_triangles(water_surfaces, camera, framebuffer)
    rasterize_triangles(power_lines, camera, framebuffer)

def project_aabb_to_screen(aabb, proj, view):
    # Project 8 AABB corners to clip space, transform to screen coordinates
    pass

def unproject_pixel(x, y, camera):
    # Convert screen coordinates to view-space ray origin and direction
    pass

def march_grid(grid, origin, direction):
    # Step through 3D grid along direction until occupancy hit or exit
    pass

def lookup_palette(index):
    # Return color from indexed material palette
    pass

def trace_ssr(origin, hit_pos, direction, fb):
    # Trace reflected ray in screen space buffer for reflection color
    pass

def composite(base, reflected):
    # Blend base and reflected colors
    pass

def rasterize_triangles(mesh, camera, fb):
    # Standard triangle rasterization for non-voxel geometry
    pass
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels in the active volumes, but heavily dependent on the number of discrete volumes and their bounding box rasterization cost [G].
*   **Memory Complexity:** Proportional to the total number of voxels across all discrete volumes plus the occlusion-only structure [G].
*   **Measured Performance:** Runs on NVIDIA GeForce 1070 and older 970 models [S1, unofficial].
*   **Strengths:** Enables real-time environmental destruction; avoids the memory overhead of a single massive volume; leverages GPU for rendering and CPU for collision [S1, unofficial].
*   **Limitations:** Requires careful management of thousands of discrete volumes; SSR is used instead of full path tracing, which may limit reflection fidelity [S1, unofficial].
*   **When to Use:** When real-time destruction is a core mechanic and performance on mid-range hardware is required [S1, unofficial].
*   **When Not to Use:** When global illumination or full path tracing is required, or when the scene is static and does not require voxel-based destruction [G].

## Subtopics

### WorldRenderer Multi-Pass Pipeline
A multi-pass approach for voxel shading, differing by using multiple rendering passes rather than a single ray-marched pass per volume. Choose when complex lighting interactions between volumes are required. [WorldRenderer Multi-Pass Pipeline](17202-worldrenderer-multi-pass-pipeline.md)

### Two-Pass Voxel Shading Pipeline
A two-pass method for voxel shading, differing by splitting the process into two distinct stages. Choose when performance optimization through pass separation is needed. [Two-Pass Voxel Shading Pipeline](18311-two-pass-voxel-shading-pipeline.md)

## Background
The Teardown Voxel Rendering Pipeline was developed by Jonatan Gustafsson for the game *Teardown*, released in Early Access in 2020 [S1, unofficial]. Gustafsson, known for destruction-based games like *Smash Hit*, found voxel technology easier to use for destructive physics than polygons [S1, unofficial]. Early prototypes faced challenges with players solving objectives by destroying paths, leading to the final game design [S1, unofficial]. The engine was designed to run on lower-end devices, using SSR for reflections to maintain performance [S1, unofficial].

## Sources
[S1] How beautiful voxels laid the way for Teardown's heist-y ..., https://www.gamedeveloper.com/design/how-beautiful-voxels-laid-the-way-for-i-teardown-s-i-heist-y-framework, fetched 2026-10-29 (unofficial)

# Voxel Raycasting with DDA and Vertical Stripe Rendering

Also called: 3D Raycasting, Vox5

## Overview
Voxel Raycasting with DDA and Vertical Stripe Rendering is a real-time rendering technique for 3D voxel grids that uses a 2D Digital Differential Analyzer (DDA) to cast rays per screen column, determining the first occupied voxel [S1, unofficial]. It renders the voxel as a vertical stripe (line) rather than a full textured quad, handling depth via a per-column depth buffer to support multiple voxels per column (stacking) [S1, unofficial]. Unlike standard raycasting which draws a full vertical line for a wall, this method draws vertical stripes for each depth layer within the voxel, allowing for internal structure visibility and stacking via the depth buffer [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid `worldMap` of dimensions `mapWidth` $\times$ `mapHeight` $\times$ `mapDepth`, where each voxel stores a `ColorRGB` (3 components) [S1, unofficial]. Camera state includes position `(posX, posY, posZ)`, direction `(dirX, dirY)`, camera plane `(planeX, planeY)`, and vertical pitch offset `pitch` [S1, unofficial].
*   **Output:** A 2D screen image of height `h` (e.g., 384 pixels) and width `w` (e.g., 384 pixels), rendered with vertical stripes representing voxel slices [S1, unofficial].

**Data Structures:**
*   `worldMap[mapWidth][mapHeight][mapDepth]`: 3D array of `ColorRGB` [S1, unofficial]. Dimensions are constants: `mapWidth=96`, `mapHeight=96`, `mapDepth=12` [S1, unofficial].
*   `depth[2][h]`: Two integer depth buffers of size `h` (e.g., 384), initialized to 100000 [S1, unofficial]. `depth[0]` is the primary buffer; `depth[1]` is the secondary buffer used for edge rendering and occlusion testing within the column [S1, unofficial].
*   Camera parameters: `posX, posY, posZ` (double), `dirX, dirY` (double), `planeX, planeY` (double), `pitch` (int, e.g., 200) [S1, unofficial].

**Formulas:**
*   **Delta Distances:** `deltaDistX = abs(1.0 / rayDirX)`, `deltaDistY = abs(1.0 / rayDirY)` [S1, unofficial].
*   **Side Distances:** If `rayDirX < 0`: `stepX = -1`, `sideDistX = (rayPosX - mapX) * deltaDistX`; else `stepX = 1`, `sideDistX = (mapX + 1.0 - rayPosX) * deltaDistX`. Same logic for Y using `rayDirY`, `stepY`, `sideDistY` [S1, unofficial].
*   **Perpendicular Wall Distance (Fisheye Correction):** If `side == 0`: `perpWallDist = (mapX - rayPosX + (1 - stepX) / 2) / rayDirX`. If `side == 1`: `perpWallDist = (mapY - rayPosY + (1 - stepY) / 2) / rayDirY` [S1, unofficial]. This corrects for the fisheye effect by projecting the oblique distance onto the camera direction [S1, unofficial].
*   **Line Height:** `lineHeight = int(h / perpWallDist)` [S1, unofficial]. The source notes that dividing by 2 for square voxels causes a crash, so it is omitted, resulting in vertically stretched voxels [S1, unofficial].
*   **Draw Coordinates:** `drawStart = int((lineHeight) * (b - posZ) + pitch)`, `drawEnd = int(lineHeight + (lineHeight) * (b - posZ) + pitch)`, where `b` is the depth layer index [S1, unofficial].

**Algorithm Steps:**
1.  **Initialize Camera:** Set `posX, posY, posZ, dirX, dirY, planeX, planeY, pitch` [S1, unofficial]. The FOV is controlled by `planeY = 0.66` [S1, unofficial].
2.  **Initialize Depth Buffers:** Set `depth[0][i] = 100000` and `depth[1][i] = 100000` for all `i` in `[0, h-1]` [S1, unofficial].
3.  **Loop over Screen Columns (X):** For each screen column `x` from `0` to `w-1`:
    a.  **Calculate Ray Direction:** `cameraX = 2.0 * x / w - 1.0`, `rayDirX = dirX + planeX * cameraX`, `rayDirY = dirY + planeY * cameraX` [S1, unofficial].
    b.  **Determine Map Start:** `mapX = int(posX)`, `mapY = int(posY)` [S1, unofficial].
    c.  **Calculate Delta and Side Distances:** Compute `deltaDistX, deltaDistY, stepX, stepY, sideDistX, sideDistY` using the formulas above [S1, unofficial].
    d.  **DDA Traversal Loop:** Initialize `hit = 0`, `count = 0` [S1, unofficial]. While `mapX < 0 || mapY < 0 || (count < 384 && hit < 900)`: If `sideDistX < sideDistY`, add `deltaDistX` to `sideDistX`, increment `mapX` by `stepX`, set `side = 0`. Else, add `deltaDistY` to `sideDistY`, increment `mapY` by `stepY`, set `side = 1`. Clamp `mapX` to `[0, mapWidth-1]` and `mapY` to `[0, mapHeight-1]`. Increment `hit` [S1, unofficial].
    e.  **Calculate Projection Parameters:** If a hit occurred: Calculate `perpWallDist` using the current `mapX, mapY, side` [S1, unofficial]. Calculate `lineHeight = int(h / perpWallDist)` [S1, unofficial]. Prepare Edge State: Copy current `mapX, mapY, side, sideDistX, sideDistY` to temporary variables `tmapX, tmapY, tside, tsideDistX, tsideDistY` [S1, unofficial]. Advance One Step for Edge: Perform one DDA step using the temporary variables to find the adjacent voxel for edge rendering [S1, unofficial]. Calculate `tperpWallDist` and `tlineHeight` for the adjacent voxel [S1, unofficial].
    f.  **Render Vertical Stripes (Depth Layers):** For `b` from `0` to `mapDepth - 1`: Calculate `drawStart = int((lineHeight) * (b - posZ) + pitch)`, `drawEnd = int(lineHeight + (lineHeight) * (b - posZ) + pitch)` [S1, unofficial]. Clamp `drawStart` and `drawEnd` to `[0, h-1]` [S1, unofficial]. Get Color: `color = worldMap[mapX][mapY][b]` [S1, unofficial]. Apply Shading: If `side == 1`, `color = color / 2` [S1, unofficial]. Render if Visible: If `color != RGB_Black`, call `verLineTriDepth(x, drawStart, drawEnd, color, depth[0], 384, &count, 0, depth[1])` [S1, unofficial]. This function draws the vertical line segment, updating `depth[0]` and `depth[1]` to handle occlusion [S1, unofficial].
    g.  **Render Edge (Horizontal Fill):** If a hit occurred: For `b` from `0` to `mapDepth - 1`: `tdrawStart = int((tlineHeight) * (b - posZ) + pitch)`, `tdrawEnd = int(tlineHeight + (tlineHeight) * (b - posZ) + pitch)` [S1, unofficial]. Clamp `tdrawStart` and `tdrawEnd` to `[0, h-1]` [S1, unofficial]. `tcolor = worldMap[mapX][mapY][b]` [S1, unofficial]. Apply Shading: `tcolor = tcolor / 3` [S1, unofficial]. Call `verLineTriDepth` with `drawStart` or `tdrawStart` depending on `b < posZ`, and `depth[1]` as the primary buffer [S1, unofficial].
    h.  **Swap Depth Buffers:** `memcpy(depth[0], depth[1], 384 * sizeof(int))` at the end of the DDA loop iteration (per voxel hit), preparing `depth[1]` for the next ray or pass [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_voxel_column(x, w, h, map_width, map_height, map_depth, world_map, camera, depth):
    # Camera setup
    camera_x = 2.0 * x / w - 1.0
    ray_dir_x = camera.dir_x + camera.plane_x * camera_x
    ray_dir_y = camera.dir_y + camera.plane_y * camera_x
    
    # Map start
    map_x = int(camera.pos_x)
    map_y = int(camera.pos_y)
    
    # Delta and Side Distances
    delta_dist_x = abs(1.0 / ray_dir_x)
    delta_dist_y = abs(1.0 / ray_dir_y)
    
    if ray_dir_x < 0:
        step_x = -1
        side_dist_x = (camera.pos_x - map_x) * delta_dist_x
    else:
        step_x = 1
        side_dist_x = (map_x + 1.0 - camera.pos_x) * delta_dist_x
        
    if ray_dir_y < 0:
        step_y = -1
        side_dist_y = (camera.pos_y - map_y) * delta_dist_y
    else:
        step_y = 1
        side_dist_y = (map_y + 1.0 - camera.pos_y) * delta_dist_y
        
    hit = 0
    count = 0
    side = 0
    
    # DDA Loop
    while (map_x < 0 or map_y < 0 or (count < 384 and hit < 900)):
        if side_dist_x < side_dist_y:
            side_dist_x += delta_dist_x
            map_x += step_x
            side = 0
        else:
            side_dist_y += delta_dist_y
            map_y += step_y
            side = 1
            
        # Clamp map coordinates
        map_x = max(0, min(map_width - 1, map_x))
        map_y = max(0, min(map_height - 1, map_y))
        
        hit += 1
        
        # Check for hit (simplified condition based on evidence)
        if world_map[map_x][map_y][0] is not None:
            hit = 1
            
    if hit:
        # Calculate Perpendicular Distance
        if side == 0:
            perp_wall_dist = (map_x - camera.pos_x + (1 - step_x) / 2.0) / ray_dir_x
        else:
            perp_wall_dist = (map_y - camera.pos_y + (1 - step_y) / 2.0) / ray_dir_x
            
        line_height = int(h / perp_wall_dist)
        
        # Prepare Edge State
        t_map_x, t_map_y, t_side = map_x, map_y, side
        t_side_dist_x, t_side_dist_y = side_dist_x, side_dist_y
        
        # Advance one step for edge
        if t_side_dist_x < t_side_dist_y:
            t_side_dist_x += delta_dist_x
            t_map_x += step_x
            t_side = 0
        else:
            t_side_dist_y += delta_dist_y
            t_map_y += step_y
            t_side = 1
            
        # Calculate Edge Projection
        if t_side == 0:
            t_perp_wall_dist = (t_map_x - camera.pos_x + (1 - step_x) / 2.0) / ray_dir_x
        else:
            t_perp_wall_dist = (t_map_y - camera.pos_y + (1 - step_y) / 2.0) / ray_dir_x
            
        t_line_height = int(h / t_perp_wall_dist)
        
        # Render Depth Layers
        for b in range(map_depth):
            draw_start = int((line_height * (b - camera.pos_z)) + camera.pitch)
            draw_end = int(line_height + (line_height * (b - camera.pos_z)) + camera.pitch)
            
            draw_start = max(0, min(h - 1, draw_start))
            draw_end = max(0, min(h - 1, draw_end))
            
            color = world_map[map_x][map_y][b]
            if side == 1:
                color = color / 2.0
                
            if color is not None:
                draw_vertical_line(x, draw_start, draw_end, color, depth[0], depth[1])
                
        # Render Edge
        for b in range(map_depth):
            t_draw_start = int((t_line_height * (b - camera.pos_z)) + camera.pitch)
            t_draw_end = int(t_line_height + (t_line_height * (b - camera.pos_z)) + camera.pitch)
            
            t_draw_start = max(0, min(h - 1, t_draw_start))
            t_draw_end = max(0, min(h - 1, t_draw_end))
            
            t_color = world_map[t_map_x][t_map_y][b]
            if t_color is not None:
                t_color = t_color / 3.0
                
            if t_color is not None:
                start = draw_start if b < camera.pos_z else t_draw_start
                draw_vertical_line(x, start, t_draw_end, t_color, depth[1], depth[1])
                
        # Swap Depth Buffers
        depth[0] = depth[1].copy()

def draw_vertical_line(x, start_y, end_y, color, depth_buf0, depth_buf1):
    for y in range(start_y, end_y + 1):
        if y < depth_buf0[x]:
            depth_buf0[x] = y
            # Write color to screen buffer at (x, y)
        if y < depth_buf1[x]:
            depth_buf1[x] = y
            # Write color to screen buffer at (x, y)
```

## Subtopics

### [Dual-Layer DDA Raycasting](2212-dual-layer-dda-raycasting.md)
Traverses a 3D voxel grid using DDA to simultaneously detect occupied cells in two distinct vertical layers per screen column, enabling correct depth ordering for both planes without sequential ray casts.

### [Classic (Column Voxel Space)](5024-classic-column-voxel-space.md)
A real-time terrain visualization technique that redraws the camera frustum every frame by marching world-vertical columns from the camera to the horizon, using a height-map-based column march instead of a dual-layer DDA approach.

### [Screen-Space Ray Casting with Layer Traversal](5221-screen-space-ray-casting-with-layer-traversal.md)
Performs ray casting in screen space by marching pixel by pixel along the projected ray direction to intersect voxel columns and find entry/exit points for volume rendering, handling multiple surface layers within a column.

### [Voxel Polygon Rendering](6747-voxel-polygon-rendering.md)
A hybrid rendering technique that fills the screen with vertical bars representing heights from a voxel map, projecting a 2D area of the map onto the screen as a flat landscape, using an s-buffer to handle floating bars and prevent overdraw.

### [VDI Rendering by Raycasting](22900-vdi-rendering-by-raycasting.md)
Renders Volumetric Depth Images (VDIs) by casting rays from a new viewpoint into the Normalized Device Coordinate (NDC) space of the original view, using Amanatides-Woo voxel traversal to step through the grid.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of screen columns and the average number of voxels traversed per column. The DDA traversal is efficient, stepping only through occupied or relevant voxels [S1, unofficial].
*   **Memory Complexity:** $O(W \times H)$ for the depth buffers, where $W$ and $H$ are screen dimensions. The voxel grid is $O(M_W \times M_H \times M_D)$ [S1, unofficial].
*   **Performance:** Real-time performance is achieved by avoiding full 3D ray marching and using 2D DDA for column-based traversal. The use of integer arithmetic for DDA steps and simple shading contributes to speed [S1, unofficial].
*   **Strengths:** Efficient rendering of 3D voxel grids in real-time; supports internal structure visibility through depth layering; handles occlusion within columns using dual depth buffers [S1, unofficial].
*   **Limitations:** Vertically stretched voxels due to the omission of aspect ratio correction (dividing `lineHeight` by 2) [S1, unofficial]; limited to column-based rendering, which may not handle complex 3D geometry as well as full ray marching [S1, unofficial].
*   **When to Use:** Real-time 3D voxel visualization where performance is critical and internal structure visibility is desired [S1, unofficial].
*   **When Not to Use:** When accurate voxel aspect ratios are required or when complex 3D geometry with multiple refractions is needed [S1, unofficial].

## Background
This method is described in the unofficial source [S1, unofficial], which provides a C++ implementation for real-time voxel rendering. It builds on the Amanatides-Woo Voxel Traversal algorithm [Parent] by adapting it for screen-space column rendering with vertical stripes. The technique is part of the "Vox5" family of rendering methods [S1, unofficial].

## Sources
[S1] JCLemme/voxnine, https://github.com/JCLemme/voxnine, fetched 2026-10-28 (unofficial)

# Sparse Voxel Octree Raycasting with Image Warping

Also called: Sparse Voxel Octree Raycasting with Image Warping exploiting Frame-to-Frame Coherence

## Overview
This method accelerates Sparse Voxel Octree (SVO) raycasting by exploiting temporal coherence between consecutive frames to speed up rendering [S1, unofficial]. Instead of raycasting every pixel, it reprojects pixel coordinates from the previous frame to the current frame using the differential view matrix, raycasting only the "holes" (pixels that moved or were occluded) and empty regions [S1, unofficial]. It sets itself apart from standard SVO raycasting [Sparse Voxel Octree Raycasting](21492-sparse-voxel-octree-raycasting.md) by significantly reducing the number of raycasts per frame [S1, unofficial].

## How it works
**Inputs:** Previous frame's coordinate buffer, current view/projection matrices, SVO data structure [S1, unofficial].
**Outputs:** Current frame's color buffer [S1, unofficial].

**Data Structures:**
1. **Coordinate Buffer:** Stores the 3D world coordinates $(x, y, z)$ for each pixel of the previous frame [S1, unofficial].
2. **Index Buffer:** Stores indices of empty 2x2 pixel blocks identified for raycasting [S1, unofficial].
3. **Triple Buffer System:** Two image caches (copy buffers) and one write buffer [S1, unofficial]. This handles cases where a pixel overwritten in one frame becomes visible in the next [S1, unofficial].

**Steps:**
1. **Reprojection:** For each pixel in the current frame, retrieve its $(x, y, z)$ from the coordinate buffer of the previous frame [S1, unofficial]. Reproject these coordinates into the current screen space using the differential view matrix [S1, unofficial]. If the reprojection is valid and the pixel is not occluded, reuse the previous color [S1, unofficial].
2. **Hole Gathering:** Identify pixels that could not be reused (holes) [S1, unofficial]. The method gathers empty 2x2 pixel blocks on the screen and stores their indices in the index buffer for raycasting [S1, unofficial]. Raycasting single pixels is considered inefficient; thus, blocks are used [S1, unofficial].
3. **Hole Filling:** Raycast the holes identified in the index buffer [S1, unofficial].
4. **Image Filtering:** Close small holes remaining after the hole-filling pass with a simple image filter to reduce visual artifacts [S1, unofficial].
5. **Tile-Based Refresh:** To ensure the cache is fully refreshed and prevent stale data accumulation, the screen is updated in tiles of 8x4 pixels [S1, unofficial]. An entire tile is raycasted and overwrites the cache [S1, unofficial]. With this tile size, the entire cache is refreshed after 32 frames [S1, unofficial].
6. **Buffer Management:** Before hole filling starts, project the two cache buffers to the main image buffer to handle visibility changes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame_svo_warping(prev_coord_buffer, prev_color_buffer, current_view_matrix, current_proj_matrix, svo_tree, width, height):
    # Initialize current color buffer
    current_color_buffer = [[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    
    # Triple buffer management: Project two cache buffers to main buffer
    main_image_buffer = [row[:] for row in prev_color_buffer]
    
    # Step 1: Reprojection
    index_buffer = []
    for y in range(height):
        for x in range(width):
            prev_coord = prev_coord_buffer[y][x]
            new_screen_pos = reproject(prev_coord, current_view_matrix, current_proj_matrix)
            if is_valid_reprojection(new_screen_pos, x, y, main_image_buffer):
                current_color_buffer[y][x] = prev_color_buffer[y][x]
            else:
                index_buffer.append((x, y))
    
    # Step 2: Gather empty 2x2 pixel blocks
    block_index_buffer = gather_2x2_blocks(index_buffer)
    
    # Step 3: Raycast holes
    for (bx, by) in block_index_buffer:
        for dy in range(2):
            for dx in range(2):
                x, y = bx + dx, by + dy
                if 0 <= x < width and 0 <= y < height:
                    ray = compute_ray(x, y)
                    # [Comment] Source does not specify SVO traversal algorithm; implement standard hierarchical traversal
                    color = raycast_svo_standard(svo_tree, ray)
                    current_color_buffer[y][x] = color
    
    # Step 4: Image filtering for small remaining holes
    # [Comment] Source mentions a simple image filter but does not specify it; implement standard hole-filling filter
    current_color_buffer = apply_simple_filter(current_color_buffer)
    
    # Step 5: Tile-based refresh
    tile_width, tile_height = 8, 4
    for ty in range(0, height, tile_height):
        for tx in range(0, width, tile_width):
            for y in range(ty, ty + tile_height):
                for x in range(tx, tx + tile_width):
                    if 0 <= x < width and 0 <= y < height:
                        ray = compute_ray(x, y)
                        color = raycast_svo_standard(svo_tree, ray)
                        current_color_buffer[y][x] = color
    
    # Update coordinate buffer for next frame
    new_coord_buffer = compute_coordinates(current_color_buffer, current_view_matrix, current_proj_matrix)
    return current_color_buffer, new_coord_buffer

def reproject(coord, view_matrix, proj_matrix):
    # Transform 3D coordinate to clip space
    clip_pos = proj_matrix @ view_matrix @ coord
    # Convert to NDC
    ndc_pos = clip_pos / clip_pos.w
    # Convert to screen space
    screen_x = (ndc_pos.x + 1.0) * 0.5 * width
    screen_y = (1.0 - ndc_pos.y) * 0.5 * height
    return (screen_x, screen_y)

def is_valid_reprojection(screen_pos, x, y, main_image_buffer):
    # Check if screen_pos is within bounds and close to (x, y)
    if abs(screen_pos[0] - x) > 1.0 or abs(screen_pos[1] - y) > 1.0:
        return False
    # [G] Standard depth comparison to check occlusion
    if main_image_buffer[y][x][2] < screen_pos[1]:
        return False
    return True

def gather_2x2_blocks(holes):
    blocks = []
    for x, y in holes:
        if 0 <= x < width - 1 and 0 <= y < height - 1:
            blocks.append((x, y))
    return blocks

def compute_ray(x, y):
    ndc_x = (2.0 * x / width) - 1.0
    ndc_y = 1.0 - (2.0 * y / height)
    return Ray(origin=(0,0,0), direction=(ndc_x, ndc_y, 1.0))

def compute_coordinates(color_buffer, view_matrix, proj_matrix):
    coord_buffer = [[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            depth = color_buffer[y][x][2]
            ndc_z = 2.0 * depth - 1.0
            # [G] Standard unprojection from NDC to world space
            coord = unproject_ndc((2.0*x/width-1.0, 1.0-2.0*y/height, ndc_z), view_matrix, proj_matrix)
            coord_buffer[y][x] = coord
    return coord_buffer
```

**Parameters:**
- Tile size: 8x4 pixels [S1, unofficial].
- Cache refresh interval: 32 frames [S1, unofficial].
- Block size for hole gathering: 2x2 pixels [S1, unofficial].

**Edge Cases and Pitfalls:**
- During fast motions, silhouettes of geometry close to the camera lose precision [S1, unofficial].
- Geometry in the background moves less smoothly than full per-frame raytracing [S1, unofficial].
- The method is only suitable for primary rays and pixel properties that remain constant over multiple frames, such as static ambient lighting [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Reduced by a factor of up to 5x compared to standard SVO raycasting, depending on scene motion [S1, unofficial].
- **Memory Complexity:** Requires additional memory for coordinate buffers and triple buffering [S1, unofficial].
- **Measured Performance:** Tested at 1920x1024 resolution, achieving 30-50 fps [S1, unofficial].
- **Strengths:** Significant speedup in static or slowly moving scenes [S1, unofficial].
- **Limitations:** Visual artifacts during fast motion, unsuitable for dynamic lighting or secondary rays [S1, unofficial].

## Background
This method was developed as part of the HVOX engine, leveraging the Sparse Voxel Octree data structure for efficient volume rendering [S1, unofficial]. It addresses the computational cost of raycasting by reusing information from previous frames [S1, unofficial].

## Sources
[S1] sp4cerat/Sparse-Voxel-Octree-Raycasting, https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting, fetched 2026-10-24 (unofficial)

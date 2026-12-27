# Wolfenstein 3D Raycasting

Also called: Wolfenstein 3D Algorithm, Wolfenstein-style rendering, Wolfenstein-style Raycasting, Wolfenstein 3D style raycasting, 2.5D Raycasting, DDA Ray Casting, Digital Differential Analyzer Raycasting, Raycasting with Fisheye Correction

## Overview
Wolfenstein 3D Raycasting is a 2.5D rendering technique that projects a 3D perspective view from a flat 2D grid map by casting one ray per screen column from the player's position, marching it until it hits a wall, and drawing a textured vertical slice scaled inversely to the perpendicular distance to that wall [S1, S2, S3, S4, S5, S6, S7, unofficial][S8]. It solves the problem of rendering pseudo-3D first-person corridors on hardware without GPUs, z-buffers, or polygon support by using a Digital Differential Analyzer (DDA) to step through the grid efficiently [S1, S4, S5, unofficial]. Unlike [Amanatides-Woo Voxel Traversal](3132-amanatides-woo-voxel-traversal.md), which handles 3D sparse voxel grids, this method is restricted to a 2D grid with a camera confined to the grid plane, and it differs from [Voxel Raycasting with DDA and Vertical Stripe Rendering](2206-voxel-raycasting-with-dda-and-vertical-stripe-rendering.md) by rendering full-height textured wall strips rather than just vertical stripes, and from [Siddon's Algorithm](2590-siddon-s-algorithm.md) by its specific application to integer grid maps with texture mapping and sprite support [S1, S3, S5, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `map`: A 2D grid or 1D array representing the world. Cells contain integers where `0` is empty space and values `> 0` represent walls of different types/colors [S1, S5, S7, unofficial].
*   `player`: An object containing:
    *   `x`, `y`: Continuous 2D coordinates of the player's position [S1, S5, unofficial].
    *   `dirX`, `dirY`: A normalized 2D vector representing the player's view direction [S1, S5, unofficial].
    *   `planeX`, `planeY`: A 2D vector perpendicular to the view direction, determining the field of view (FOV) [S1, S5, unofficial].
*   `screen_width`, `screen_height`: Output resolution dimensions [S2, S5, unofficial].
*   `textures`: A collection of texture data (e.g., `Uint32Array` or image buffers) indexed by wall type ID [S1, S2, unofficial].
*   `sprites`: A list of objects representing non-wall entities (enemies, items), each with `x`, `y`, and texture data [S1, unofficial][S8].

**Outputs:**
*   `framebuffer`: A 2D array or buffer of pixels representing the rendered scene [S1, S5, unofficial].
*   `zbuffer`: A 1D array of size `screen_width` storing the perpendicular distance to the nearest wall for each column, used for sprite occlusion culling [S1, S2, unofficial].

### Data Structures
*   **Map Grid**: Stored as a 1D `Uint8Array` of size `MAP_W * MAP_H` or a 2D array. Indexing is `map[y * MAP_W + x]` or `map[y][x]` [S1, S5, S7, unofficial].
*   **Player State**:
    *   `pos`: `{x: float, y: float}` [S1, S5, unofficial].
    *   `dir`: `{x: float, y: float}` (normalized) [S1, S5, unofficial].
    *   `plane`: `{x: float, y: float}` (perpendicular to `dir`) [S1, S5, unofficial].
*   **Z-Buffer**: `zbuffer` array of floats, size `screen_width`, initialized to infinity or filled during wall rendering [S1, S2, unofficial].
*   **Textures**: Pre-generated or loaded bitmaps. Typically square, e.g., `TEX_SIZE = 64` [S1, S2, unofficial].

### Steps

1.  **Initialize Camera Vectors**:
    *   Ensure `dir` is normalized.
    *   Ensure `plane` is perpendicular to `dir` and scaled to set the FOV. A common value is `planeY = 0.66` with `planeX = 0`, resulting in a horizontal FOV of approximately $2 \arctan(0.66) \approx 66.8^\circ$ [S1, S5, unofficial].
    *   Rotate `dir` and `plane` based on player rotation angle $\theta$:
        $$dirX_{new} = dirX \cos(\theta) - dirY \sin(\theta)$$
        $$dirY_{new} = dirX \sin(\theta) + dirY \cos(\theta)$$
        (Same for `planeX`, `planeY`) [S5, unofficial].

2.  **Iterate Over Screen Columns**:
    For each column $x$ from $0$ to `screen_width` - 1:
    
    a. **Calculate Ray Direction**:
    Compute the camera coordinate $cameraX$ mapping the column to the range $[-1, 1]$:
    $$cameraX = \frac{2x}{screen\_width} - 1$$
    Calculate the ray direction vector $\vec{r}$:
    $$rayDirX = dirX + planeX \cdot cameraX$$
    $$rayDirY = dirY + planeY \cdot cameraX$$
    [S1, S4, S5, unofficial].

    b. **Initialize DDA State**:
    Determine the current map cell:
    $$mapX = \lfloor player.x \rfloor$$
    $$mapY = \lfloor player.y \rfloor$$
    [S1, S4, S5, unofficial].

    Calculate the distance to cross one grid cell in each axis:
    $$deltaDistX = |1 / rayDirX| \quad (\text{or } \infty \text{ if } rayDirX = 0)$$
    $$deltaDistY = |1 / rayDirY| \quad (\text{or } \infty \text{ if } rayDirY = 0)$$
    [S1, S3, S4, S5, unofficial].

    Determine step direction and initial distance to the first grid boundary:
    If $rayDirX < 0$:
    $$stepX = -1$$
    $$sideDistX = (player.x - mapX) \cdot deltaDistX$$
    Else:
    $$stepX = 1$$
    $$sideDistX = (mapX + 1 - player.x) \cdot deltaDistX$$
    [S1, S4, S5, unofficial].

    If $rayDirY < 0$:
    $$stepY = -1$$
    $$sideDistY = (player.y - mapY) \cdot deltaDistY$$
    Else:
    $$stepY = 1$$
    $$sideDistY = (mapY + 1 - player.y) \cdot deltaDistY$$
    [S1, S4, S5, unofficial].

    c. **DDA Traversal Loop**:
    Initialize `hit = false`, `side = 0`.
    While `!hit`:
    1.  Compare `sideDistX` and `sideDistY`.
    2.  If `sideDistX < sideDistY`:
        *   Add `deltaDistX` to `sideDistX`.
        *   Increment `mapX` by `stepX`.
        *   Set `side = 0` (hit vertical grid line) [S1, S5, unofficial].
    3.  Else:
        *   Add `deltaDistY` to `sideDistY`.
        *   Increment `mapY` by `stepY`.
        *   Set `side = 1` (hit horizontal grid line) [S1, S5, unofficial].
    4.  Check if `map[mapY][mapX]` represents a wall (value $> 0$) or is out of bounds [S3, S5, unofficial].
    5.  If wall or out of bounds, set `hit = true` [S3, unofficial].

    d. **Calculate Perpendicular Distance**:
    Compute the distance perpendicular to the camera plane to correct for fisheye distortion:
    If `side == 0`:
    $$perpWallDist = sideDistX - deltaDistX$$
    Else:
    $$perpWallDist = sideDistY - deltaDistY$$
    [S1, S7, unofficial].
    *Note: Some sources use a formula involving map coordinates and ray direction, e.g., $(mapX - player.x + (1 - stepX)/2) / rayDirX$, which is mathematically equivalent to the DDA state subtraction [S4, S5, unofficial]. The DDA subtraction is preferred for consistency with the traversal state [S1, S7, unofficial].*

    e. **Calculate Wall Height and Draw Range**:
    Calculate the height of the wall strip in pixels:
    $$lineHeight = \frac{screen\_height}{perpWallDist}$$
    [S1, S5, unofficial].
    Calculate the vertical draw range, clamped to the screen:
    $$drawStart = \max(0, \lfloor \frac{screen\_height - lineHeight}{2} \rfloor)$$
    $$drawEnd = \min(screen\_height - 1, \lfloor \frac{screen\_height + lineHeight}{2} \rfloor)$$
    [S1, S5, unofficial].

    f. **Store Z-Buffer**:
    Set `zbuffer[x] = perpWallDist` for sprite occlusion [S1, S2, unofficial].

    g. **Texture Coordinate Calculation**:
    Calculate the fractional position where the ray hit the wall face:
    If `side == 0` (hit vertical line, varying coordinate is Y):
    $$wallX = player.y + perpWallDist \cdot rayDirY$$
    Else (hit horizontal line, varying coordinate is X):
    $$wallX = player.x + perpWallDist \cdot rayDirX$$
    Normalize to $[0, 1)$:
    $$wallX = wallX - \lfloor wallX \rfloor$$
    [S1, S3, S5, unofficial].

    h. **Texture Mirroring**:
    To prevent textures from appearing backward on two faces, mirror `wallX` if:
    $$(side == 0 \text{ and } rayDirX > 0) \text{ or } (side == 1 \text{ and } rayDirY < 0)$$
    If mirrored:
    $$wallX = 1 - wallX$$
    [S1, unofficial].

    i. **Render Wall Strip**:
    For each pixel row $y$ from `drawStart` to `drawEnd`:
    1.  Calculate vertical texture coordinate:
        $$texY = \lfloor (y - drawStart) \cdot \frac{TEX\_SIZE}{lineHeight} \rfloor$$
    2.  Calculate horizontal texture coordinate:
        $$texX = \lfloor wallX \cdot TEX\_SIZE \rfloor$$
    3.  Sample texture color $C$ from `textures[map[mapY][mapX]]` at $(texX, texY)$ [S1, S2, unofficial].
    4.  Apply shading:
        *   If `side == 1`, darken the color (e.g., multiply by 0.5 or prepend 'dark') to distinguish faces [S1, S3, S5, unofficial].
        *   Apply distance fog/brightness: $brightness = \max(30, 255 - \min(perpWallDist / 2, 255))$ [S2, unofficial].
    5.  Write shaded color to `framebuffer[y][x]` [S1, S5, unofficial].

3.  **Render Sprites**:
    a. **Sort Sprites**:
    Sort sprites by squared Euclidean distance to the player, far to near:
    $$dist^2 = (sprite.x - player.x)^2 + (sprite.y - player.y)^2$$
    [S1, unofficial].

    b. **Transform and Clip**:
    For each sprite:
    1.  Calculate vector from player to sprite:
        $$dx = sprite.x - player.x$$
        $$dy = sprite.y - player.y$$
    2.  Transform to camera space using the inverse of the matrix formed by `dir` and `plane`:
        $$invDet = \frac{1}{planeX \cdot dirY - dirX \cdot planeY}$$
        $$transformX = invDet \cdot (dirY \cdot dx - dirX \cdot dy)$$
        $$transformY = invDet \cdot (-planeY \cdot dx + planeX \cdot dy)$$
        [S1, unofficial].
    3.  If $transformY \le 0.05$, skip (behind camera) [S1, unofficial].
    4.  Calculate screen X position:
        $$screenX = \lfloor \frac{screen\_width}{2} \cdot (1 + \frac{transformX}{transformY}) \rfloor$$
    5.  Calculate sprite height on screen:
        $$spriteHeight = \lfloor \frac{screen\_height}{transformY} \rfloor$$
    6.  Calculate draw range:
        $$drawStartY = \max(0, \lfloor \frac{-spriteHeight}{2} + \frac{screen\_height}{2} \rfloor)$$
        $$drawEndY = \min(screen\_height - 1, \lfloor \frac{spriteHeight}{2} + \frac{screen\_height}{2} \rfloor)$$
        $$drawStartX = \max(0, \lfloor \frac{-spriteHeight}{2} + \frac{screen\_width}{2} \rfloor)$$
        $$drawEndX = \min(screen\_width - 1, \lfloor \frac{spriteHeight}{2} + \frac{screen\_width}{2} \rfloor)$$
    7.  For each column $x$ from `drawStartX` to `drawEndX`:
        *   If $transformY \ge zbuffer[x]$, skip (occluded by wall) [S1, unofficial].
        *   Calculate texture coordinates and sample sprite texture [S1, unofficial].
        *   If texel alpha $> 128$, write to framebuffer [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def wolfenstein_raycast(map, player, screen_width, screen_height, textures, sprites):
    """
    Renders a frame using Wolfenstein 3D raycasting.
    
    Args:
        map: 2D array or 1D array of integers (0=empty, >0=wall).
        player: Dict with 'x', 'y', 'dirX', 'dirY', 'planeX', 'planeY'.
        screen_width: int.
        screen_height: int.
        textures: Dict mapping wall ID to texture data (e.g., Uint32Array).
        sprites: List of dicts with 'x', 'y', 'texture', 'alive'.
        
    Returns:
        framebuffer: 2D array of pixels.
        zbuffer: 1D array of perpendicular distances.
    """
    framebuffer = [[0 for _ in range(screen_width)] for _ in range(screen_height)]
    zbuffer = [float('inf')] * screen_width
    
    # 1. Sort sprites by distance (far to near)
    sorted_sprites = sorted(
        [s for s in sprites if s.get('alive', True)],
        key=lambda s: (s['x'] - player['x'])**2 + (s['y'] - player['y'])**2,
        reverse=True
    )
    
    # 2. Cast rays for each column
    for x in range(screen_width):
        # Calculate ray direction
        camera_x = (2 * x) / screen_width - 1
        ray_dir_x = player['dirX'] + player['planeX'] * camera_x
        ray_dir_y = player['dirY'] + player['planeY'] * camera_x
        
        # Initialize DDA
        map_x = math.floor(player['x'])
        map_y = math.floor(player['y'])
        
        delta_dist_x = abs(1.0 / ray_dir_x) if ray_dir_x != 0 else float('inf')
        delta_dist_y = abs(1.0 / ray_dir_y) if ray_dir_y != 0 else float('inf')
        
        if ray_dir_x < 0:
            step_x = -1
            side_dist_x = (player['x'] - map_x) * delta_dist_x
        else:
            step_x = 1
            side_dist_x = (map_x + 1 - player['x']) * delta_dist_x
            
        if ray_dir_y < 0:
            step_y = -1
            side_dist_y = (player['y'] - map_y) * delta_dist_y
        else:
            step_y = 1
            side_dist_y = (map_y + 1 - player['y']) * delta_dist_y
            
        hit = False
        side = 0
        
        # DDA Loop
        # Guard against infinite loops in case of map errors
        for _ in range(100):
            if side_dist_x < side_dist_y:
                side_dist_x += delta_dist_x
                map_x += step_x
                side = 0
            else:
                side_dist_y += delta_dist_y
                map_y += step_y
                side = 1
                
            # Check bounds and wall
            if map_x < 0 or map_x >= len(map[0]) or map_y < 0 or map_y >= len(map):
                hit = True
                break
            if map[map_y][map_x] > 0:
                hit = True
                break
                
        if not hit:
            continue
            
        # Calculate perpendicular distance
        if side == 0:
            perp_wall_dist = side_dist_x - delta_dist_x
        else:
            perp_wall_dist = side_dist_y - delta_dist_y
            
        # Store in z-buffer
        zbuffer[x] = perp_wall_dist
        
        # Calculate wall height and draw range
        line_height = int(screen_height / perp_wall_dist)
        draw_start = max(0, (screen_height - line_height) // 2)
        draw_end = min(screen_height - 1, (screen_height + line_height) // 2)
        
        # Calculate texture coordinate
        wall_x = player['y'] + perp_wall_dist * ray_dir_y if side == 0 else player['x'] + perp_wall_dist * ray_dir_x
        wall_x -= math.floor(wall_x)
        
        # Texture mirroring
        if (side == 0 and ray_dir_x > 0) or (side == 1 and ray_dir_y < 0):
            wall_x = 1.0 - wall_x
            
        # Get wall type and texture
        wall_type = map[map_y][map_x]
        texture = textures.get(wall_type, textures.get(1)) # Default to texture 1
        tex_size = texture['width'] # Assume texture has width/height attributes
        
        # Render vertical strip
        step_tex = tex_size / line_height
        tex_pos = (draw_start - (screen_height - line_height) / 2) * step_tex
        
        for y in range(draw_start, draw_end + 1):
            tex_y = int(tex_pos) & (tex_size - 1) # Assuming power of 2 size for masking
            tex_x = int(wall_x * tex_size) & (tex_size - 1)
            
            # Sample color
            color = texture['data'][tex_y * tex_size + tex_x]
            
            # Shading
            if side == 1:
                color = shade_color(color, 0.5) # Darken side 1
            
            # Distance fog
            brightness = max(30, 255 - min(perp_wall_dist / 2, 255))
            color = apply_brightness(color, brightness / 255.0)
            
            framebuffer[y][x] = color
            
            tex_pos += step_tex
            
    # 3. Render sprites
    for sprite in sorted_sprites:
        dx = sprite['x'] - player['x']
        dy = sprite['y'] - player['y']
        
        inv_det = 1.0 / (player['planeX'] * player['dirY'] - player['dirX'] * player['planeY'])
        transform_x = inv_det * (player['dirY'] * dx - player['dirX'] * dy)
        transform_y = inv_det * (-player['planeY'] * dx + player['planeX'] * dy)
        
        if transform_y <= 0.05:
            continue
            
        screen_x = int((screen_width / 2) * (1 + transform_x / transform_y))
        sprite_height = int(abs(screen_height / transform_y))
        
        draw_start_y = max(0, (-sprite_height // 2) + (screen_height // 2))
        draw_end_y = min(screen_height - 1, (sprite_height // 2) + (screen_height // 2))
        draw_start_x = max(0, (-sprite_height // 2) + (screen_width // 2))
        draw_end_x = min(screen_width - 1, (sprite_height // 2) + (screen_width // 2))
        
        sprite_texture = sprite['texture']
        tex_size = sprite_texture['width']
        
        for x in range(draw_start_x, draw_end_x + 1):
            if transform_y >= zbuffer[x]:
                continue
                
            # Calculate texture coordinates
            tex_x = int((x - (screen_x - sprite_height // 2)) * tex_size / sprite_height) & (tex_size - 1)
            for y in range(draw_start_y, draw_end_y + 1):
                tex_y = int((y - (screen_height - sprite_height // 2)) * tex_size / sprite_height) & (tex_size - 1)
                
                color = sprite_texture['data'][tex_y * tex_size + tex_x]
                alpha = (color >> 24) & 0xFF
                
                if alpha >= 128:
                    framebuffer[y][x] = color
                    
    return framebuffer, zbuffer

def shade_color(color, factor):
    r = (color >> 16) & 0xFF
    g = (color >> 8) & 0xFF
    b = color & 0xFF
    r = int(r * factor)
    g = int(g * factor)
    b = int(b * factor)
    return (255 << 24) | (r << 16) | (g << 8) | b

def apply_brightness(color, factor):
    r = (color >> 16) & 0xFF
    g = (color >> 8) & 0xFF
    b = color & 0xFF
    r = int(r * factor)
    g = int(g * factor)
    b = int(b * factor)
    return (255 << 24) | (r << 16) | (g << 8) | b
```

### Parameters
*   `FOV`: Determined by the length of the plane vector. A common value is `planeY = 0.66`, resulting in a horizontal FOV of $\approx 66.8^\circ$ [S1, S5, unofficial].
*   `TEX_SIZE`: Texture resolution, typically 64x64 pixels [S1, S2, unofficial].

### Edge Cases and Pitfalls
*   **Fisheye Distortion**: Using the raw ray distance instead of the perpendicular distance causes walls to appear curved [S3, S4, S5, S7, unofficial]. The DDA state subtraction (`sideDist - deltaDist`) provides the correct perpendicular distance [S1, S7, unofficial].
*   **Division by Zero**: If `rayDirX` or `rayDirY` is 0, `deltaDist` becomes infinity. The code must handle this by setting `deltaDist` to a large value (e.g., `1e30`) to prevent the ray from crossing that axis [S3, S5, unofficial].
*   **Boundary Checks**: The DDA loop must check for out-of-bounds map coordinates to prevent crashes [S3, S5, unofficial].
*   **Sliding Doors**: Special wall types (e.g., 'D') require checking if the ray passes through the open gap. This involves advancing the ray to the center of the door cell and comparing the hit position to the door's openness [S1, unofficial].
*   **Sprite Clipping**: Sprites with `transformY <= 0.05` are behind the camera and should be skipped [S1, unofficial].
*   **Texture Seams**: Small gaps between textures can be mitigated by darkening edges or using seamless texture generation [S7, unofficial].

## Operating characteristics

*   **Time Complexity**: $O(W \cdot N)$, where $W$ is the screen width (number of columns) and $N$ is the average number of grid cells traversed per ray before hitting a wall. In a dense grid, $N$ is small, making it very fast [S1, S4, unofficial].
*   **Memory Complexity**: $O(W + H \cdot W)$ for the framebuffer and z-buffer, plus $O(M)$ for the map and textures, where $M$ is the map size [S1, S2, unofficial].
*   **Performance**: On modern hardware, this method is extremely fast, capable of rendering hundreds of frames per second even at high resolutions. On constrained hardware (e.g., ESP8266), optimizations like rendering every 2nd column and stretching can double FPS with negligible visual loss [S7, unofficial].
*   **Strengths**: Simple to implement, fast, works well for grid-based maps, supports texture mapping and sprites [S1, S4, S5, unofficial].
*   **Limitations**: Cannot render sloped floors or ceilings, restricted to horizontal movement, limited to grid-based geometry, fisheye distortion if not corrected [S3, S4, unofficial][S8].
*   **When to Use**: Ideal for retro-style first-person games, educational purposes, or constrained hardware [S1, S5, S6, unofficial].
*   **When Not to Use**: For scenes with arbitrary geometry, sloped surfaces, or complex lighting [S8].

## Background

Wolfenstein 3D Raycasting was introduced by id Software in 1992 with the release of Wolfenstein 3D [S1, unofficial][S8]. It was designed to render pseudo-3D first-person corridors on 286/386-class hardware without GPUs, z-buffers, or polygon support [S1, unofficial]. The technique uses a 2D grid map and casts one ray per screen column, marching it until it hits a wall, then drawing a textured vertical slice scaled by the perpendicular distance [S1, S2, S3, S4, S5, S6, S7, unofficial][S8]. It was widely used in early first-person shooters like Wolfenstein 3D and Catacomb 3D [S5, unofficial]. The method is a specific application of the Digital Differential Analyzer (DDA) algorithm for grid traversal [S1, S3, S5, unofficial].

## Sources

[S1] A minimal Wolfenstein 3D raycasting engine, https://4rknova.com/blog/2026/07/06/wolfenstein-3d-raycasting, fetched 2026-10-24 (unofficial)
[S2] roymasad/3draycaster, https://github.com/roymasad/3draycaster, fetched 2026-10-24 (unofficial)
[S3] mithraskuipers/InteractiveLearning-Raycasting, https://github.com/mithraskuipers/InteractiveLearning-Raycasting, fetched 2026-10-24 (unofficial)
[S4] Developing a 3D Raycasting Engine from Scratch: Vector Math and ..., https://dev.to/ebendttl/developing-a-3d-raycasting-engine-from-scratch-vector-math-and-rendering-3n28, fetched 2026-10-25 (unofficial)
[S5] Raycasting Prototype with DDA - GitHub, https://github.com/GPMLAD/raycasting, fetched 2026-10-25 (unofficial)
[S6] FIRST RAY CASTING USING DDA, https://github.com/elhiba/cub3d/pull/8, fetched 2026-10-25 (unofficial)
[S7] Как Я Заставил Esp8266 Рисовать 3d, Стрелять И Летать: Полный ..., https://habr.com/ru/articles/1097380/, fetched 2026-10-26 (unofficial)
[S8] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26

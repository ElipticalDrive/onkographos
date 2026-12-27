# 2D Raycaster (Depth Map Projection)

Also called: Raycasting from 2D Height Maps, Vertical Strip Raycasting

## Overview
This method renders a 3D scene by projecting vertical strips from a 2D depth map onto a 2D screen, simulating a parallel projection view [S1, unofficial]. It solves the problem of rendering height-field-like environments without explicit 3D geometry, relying instead on pre-computed depth and color textures [S1, unofficial]. It differs from standard raycasting by using a depth map lookup per ray step rather than ray-marching through a voxel grid, and from perspective projection by maintaining parallel ray directions [G].

## How it works
### Inputs and Outputs
- **Inputs**:
  - `depthMaps`: Array of 2D images where the Red channel encodes depth as a normalized float [S1, unofficial].
  - `colorMaps`: Array of 2D images providing surface color [S1, unofficial].
  - `player`: Position $(x, y)$, height, viewing angle $\phi$, and horizon offset [S1, unofficial].
  - `screenWidth`, `screenHeight`: Output resolution [S1, unofficial].
  - `mapWidth`, `mapHeight`: Dimensions of the map textures [S1, unofficial].
  - `renderDist`: Maximum ray length [S1, unofficial].
  - `scale_height`: Scaling factor for depth-to-screen conversion [S1, unofficial].
- **Outputs**:
  - `pixels`: A flat array of size `screenHeight * screenWidth * 4` (RGBA, interleaved) [S1, unofficial].

### Data Structures
- **ybuffer**: Array of size `screenWidth` initialized to `screenHeight` [S1, unofficial]. Tracks the lowest (highest y-value) drawn pixel for each column to handle occlusion [S1, unofficial].
- **Line Struct**: Contains `xs, ys, xd, yd` (float32) and `col` (color) [S1, unofficial]. Used for internal line drawing logic.
- **pixels**: `[]byte` of size `screenHeight * screenWidth * 4` [S1, unofficial].

### Parameters
- `screenWidth`: 800 [S1, unofficial].
- `screenHeight`: 800 [S1, unofficial].
- `mapWidth`: 1024 [S1, unofficial].
- `mapHeight`: 1024 [S1, unofficial].
- `renderDist`: 500 (default), adjustable 1–1000 [S1, unofficial].
- `scale_height`: 240.0 [S1, unofficial].
- `dz`: Initial step 1.0, increments by 0.005 per loop iteration [S1, unofficial].

### Algorithm Steps
1. Initialize `ybuffer` array of size `screenWidth` with value `screenHeight` [S1, unofficial].
2. Compute `psin = sin(phi)` and `pcos = cos(phi)` [S1, unofficial].
3. Initialize `dz = 1.0` [S1, unofficial].
4. Loop `z` from 1.0 to `renderDist` with step `dz`:
   a. Compute ray endpoints at distance `z`:
      $$pl_x = -pcos \cdot z - psin \cdot z$$
      $$pl_y = psin \cdot z - pcos \cdot z$$
      $$pr_x = pcos \cdot z - psin \cdot z$$
      $$pr_y = -psin \cdot z - pcos \cdot z$$ [S1, unofficial].
   b. Compute step increments per pixel:
      $$dx = \frac{pr_x - pl_x}{screenWidth}$$
      $$dy = \frac{pr_y - pl_y}{screenHeight}$$ [S1, unofficial].
   c. Add player coordinates to ray start:
      $$pl_x += player.x$$
      $$pl_y += player.y$$ [S1, unofficial].
   d. Loop `i` from 0 to `screenWidth - 1`:
      i. Compute map coordinates with wrapping (assuming power-of-2 dimensions):
         $$ix = \lfloor pl_x \rfloor \ \& \ (mapHeight - 1)$$
         $$iy = \lfloor pl_y \rfloor \ \& \ (mapWidth - 1)$$ [S1, unofficial].
      ii. Fetch depth from depth map (Red channel only):
          $$depth = \frac{255 \cdot R}{65535}$$
          where $R$ is the Red channel value of the pixel at `(ix, iy)` [S1, unofficial].
      iii. Compute screen height:
           $$heightOnScreen = horizon + \frac{height - depth}{z} \cdot scale\_height$$ [S1, unofficial].
      iv. Fetch color from color map at `(ix, iy)` [S1, unofficial].
      v. Draw vertical line from `ybuffer[i]` to `heightOnScreen` with the fetched color [S1, unofficial].
      vi. Update `ybuffer[i] = min(ybuffer[i], heightOnScreen)` [S1, unofficial].
      vii. Advance ray:
           $$pl_x += dx$$
           $$pl_y += dy$$ [S1, unofficial].
   e. Increment `dz` by 0.005 [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_2d_raycaster(player, depth_maps, color_maps, map_id, screen_width, screen_height, map_height, render_dist, scale_height):
    pixels = [0] * (screen_height * screen_width * 4)
    ybuffer = [screen_height] * screen_width
    
    psin, pcos = math.sin(player.phi), math.cos(player.phi)
    dz = 1.0
    z = 1.0
    
    while z <= render_dist:
        plx = -pcos * z - psin * z
        ply = psin * z - pcos * z
        prx = pcos * z - psin * z
        pry = -psin * z - pcos * z
        
        dx = (prx - plx) / screen_width
        dy = (pry - ply) / screen_height
        
        plx += player.x
        ply += player.y
        
        for i in range(screen_width):
            ix = int(plx) & (map_height - 1)
            iy = int(ply) & (map_height - 1)
            
            depth = get_depth(depth_maps[map_id], ix, iy)
            height_on_screen = player.horizon + (player.height - depth) / z * scale_height
            
            color = get_color(color_maps[map_id], ix, iy)
            
            draw_vertical_line(pixels, i, int(height_on_screen), int(ybuffer[i]), color, screen_width, screen_height)
            
            if height_on_screen <= ybuffer[i]:
                ybuffer[i] = height_on_screen
                
            plx += dx
            ply += dy
            
        dz += 0.005
        z += dz

def get_depth(depth_map, x, y):
    r, _, _, _ = depth_map.at(x, y).rgba()
    return 255.0 * r / 65535.0

def get_color(color_map, x, y):
    return color_map.at(x, y)

def draw_vertical_line(pixels, x, ytop, ybot, color, screen_width, screen_height):
    if ytop < 0:
        ytop = 0
    if ytop > ybot:
        return
    
    r, g, b, _ = color.rgba()
    r_byte = int(255.0 * r / 65535.0)
    g_byte = int(255.0 * g / 65535.0)
    b_byte = int(255.0 * b / 65535.0)
    
    for y in range(ytop, ybot):
        idx = (y * screen_width + x) * 4
        pixels[idx] = r_byte
        pixels[idx + 1] = g_byte
        pixels[idx + 2] = b_byte
        pixels[idx + 3] = 255
```

### Edge Cases and Pitfalls
- **Map Wrapping**: The bitwise AND operation `& (mapHeight-1)` implies map dimensions must be powers of 2 [S1, unofficial]. Non-power-of-2 dimensions will cause incorrect wrapping [S1, unofficial].
- **Depth Extraction**: Only the Red channel is used for depth [S1, unofficial].
- **Clamping**: If `ytop < 0`, it is clamped to 0 [S1, unofficial]. If `ytop > ybot`, no drawing occurs [S1, unofficial].
- **Precision**: Floating-point accumulation in `plx` and `ply` may introduce drift over large `renderDist` values [G].

## Operating characteristics
Not given in the sources.

## Background
This method is derived from the VoxelSpaceEngine project by kryffon [S1, unofficial]. It represents a specific approach to rendering 2D height maps as 3D-like scenes using parallel projection [S1, unofficial].

## Sources
[S1] kryffon/VoxelSpaceEngine, https://github.com/kryffon/VoxelSpaceEngine, fetched 2026-11-05 (unofficial)

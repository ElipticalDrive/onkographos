# Heightfield Rendering

Also called: 2D Raycast Heightmap Renderer, Comanche Heightmap Algorithm, Comanche terrain engine, Heightmap Scanline Renderer, Scanline Heightmap Renderer, Terrain Raycaster, View-Z slices, Voxel-terrain-engine

## Overview
Heightfield Rendering is a software rendering technique that projects a 2D heightmap onto a 2D screen by casting rays from the camera through the scene depth at discrete intervals, sampling the heightmap to determine visible surface pixels, and filling vertical spans from the horizon down to the projected terrain height [S2, S3, S4, S6, unofficial]. It solves the hidden surface problem for terrain by maintaining a per-column occlusion buffer, ensuring only the closest visible segment is drawn [S1, S2, unofficial]. Unlike standard ray marching which casts one ray per pixel, this method casts multiple rays per column at increasing depth intervals (Level of Detail) to create a perspective effect [S2, S6, unofficial]. It builds on [Terrain Raymarching](1357-terrain-raymarching.md) by explicitly managing discrete depth slices and screen-space coordinate stepping [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A heightmap texture (grayscale or RGB where one channel encodes height), a color map texture (RGB), camera parameters (position, rotation, field of view, distance), and screen resolution [S3, S4, S6, unofficial].
*   **Outputs:** A 2D screen buffer (framebuffer) with pixels filled from the horizon to the terrain surface [S2, S5, unofficial].

**Data Structures:**
*   **Heightmap/Color Map:** 2D arrays of pixels [S2, S4, unofficial]. Stored as 1D arrays for performance, indexed by `x + y * width` [S2, unofficial]. Dimensions must be powers of two to allow efficient bitwise wrapping (modulo) [S2, S4, unofficial].
*   **Camera (`vsCamera`):** Struct containing `position` (x, y, z), `rotation` (x, y), `distance` (max view distance), and `fov` (field of view in degrees) [S2, unofficial].
*   **Screen Data (`vsScreenData`):** Struct containing `width`, `height`, `backgroundColor`, and a 1D `screen` array of colors indexed by `x + y * width` [S2, unofficial].
*   **Occlusion Buffer (`ybuffer` or `hiddenY`):** A 1D integer array of size `screen_width`, initialized to `screen_height` (the bottom of the screen) [S5, unofficial]. It tracks the lowest drawn Y coordinate per column to prevent drawing behind closer terrain [S2, S6, unofficial].

**Parameters:**
*   `screen_width`, `screen_height`: Resolution of the output window [S3, S6, unofficial].
*   `map_width`, `map_height`: Dimensions of the height/color maps (must be powers of two) [S2, S4, unofficial].
*   `camera.position`: Viewer location (x, y, z) [S4, unofficial].
*   `camera.rotation.y`: Horizontal rotation angle in radians [S4, unofficial].
*   `camera.fov`: Field of view in degrees (default 90.0) [S6, unofficial].
*   `camera.distance` / `MAX_DEPTH`: Maximum rendering distance [S6, unofficial]. Default values vary by implementation: 1024 [S6, unofficial], or 200–500 [S5, unofficial].
*   `camera.horizon`: Vertical screen offset for the horizon line (default 120.0) [S5, unofficial].
*   `height_scale` / `zScale`: Vertical scaling factor for heightmap values (default 1.0 or aspect-ratio adjusted) [S4, S6, unofficial].
*   `LOD_DISTANCE`: Distance interval at which ray step size increases (default 256) [S6, unofficial].
*   `LOD_AMOUNT`: Multiplier added to distance step when LOD triggers (default 1.5) [S6, unofficial].
*   `FOG_START`: Distance from camera where fog begins (default 256) [S6, unofficial].
*   `CLOSE_LOD`: Multiplier for column width near camera (default 1.0) [S6, unofficial].
*   `deltaZ`: Initial LOD step size (default 0.1f) [S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Initialize `ybuffer` array of size `screen_width` with `screen_height` [S2, S5, S6, unofficial].
    *   Initialize camera parameters [S3, S6, unofficial].
    *   Load heightmap and color map into memory [S3, unofficial].

2.  **Depth Loop:**
    *   Iterate depth `z` (or `d`) from 1.0 to `camera.distance` (or `MAX_DEPTH`) [S4, S6, unofficial].
    *   Update `z` using a variable step size: `z += dz` [S5, unofficial]. The step size `dz` increases with distance to implement Level of Detail (LOD): implementations use `dz += 0.02` [S5, unofficial] or `deltaZ += 0.00025f` [S2, unofficial]. Alternatively, `z` can be incremented by `((int)d / LOD_DISTANCE) * LOD_AMOUNT` [S6, unofficial].

3.  **Column Calculation:**
    *   For each depth `z`, calculate the screen-space endpoints of the ray line at that depth [S5, unofficial].
    *   Compute horizontal angle bounds: `left = camera.rotation + camera.fov / 2.0`, `right = camera.rotation - camera.fov / 2.0` [S4, unofficial].
    *   Calculate left and right screen-space coordinates for the current depth `z`:
        *   `plx = cos(camera.rotation.y) * z + sin(camera.rotation.y) * z` [S3, unofficial].
        *   `ply = sin(camera.rotation.y) * z - cos(camera.rotation.y) * z` [S3, unofficial].
        *   `prx = cos(camera.rotation.y) * z - sin(camera.rotation.y) * z` [S3, unofficial].
        *   `pry = sin(camera.rotation.y) * z + cos(camera.rotation.y) * z` [S3, unofficial].
    *   Add camera position: `plx += camera.position.x`, `ply += camera.position.z` [S2, unofficial].
    *   Compute pixel increments: `dx = (prx - plx) / screen_width`, `dy = (pry - ply) / screen_width` [S2, S5, unofficial].

4.  **Column Loop:**
    *   Iterate screen column `i` from 0 to `screen_width - 1` [S3, S5, unofficial].
    *   Calculate map coordinates for the current column at depth `z`:
        *   `map_x = camera.position.x + cos(phi) * z` [S4, unofficial].
        *   `map_y = camera.position.z + sin(phi) * z` [S4, unofficial].
        *   Where `phi = left + (right - left) / screen_width * i` [S4, unofficial].
        *   Alternatively, using linear interpolation: `samplePos.x = Lerp(-viewFactor*d, viewFactor*d, i/screen_width)`, `samplePos.y = d`, then apply rotation and translation [S6, unofficial].
    *   Sample heightmap at `(map_x, map_y)` using modulo wrapping (or bitwise AND if power-of-two): `wrapped_x = int(map_x) % map_width`, `wrapped_y = int(map_y) % map_height` [S5, S6, unofficial].
    *   Get height value `h` from heightmap (e.g., red channel) [S6, unofficial].
    *   Convert height to world units: `height_value = (h / 255.0) * height_scale` [S5, unofficial].
    *   Calculate projected screen Y coordinate:
        *   `height_on_screen = (camera.position.z - height_value) / z * height_scale + camera.horizon` [S5, unofficial].
        *   Or: `sy = (z / d) * HEIGHT + HEIGHT / 2` [S6, unofficial].
        *   Clamp `height_on_screen` to `[0, screen_height - 1]` [S3, S4, unofficial].

5.  **Occlusion Check and Drawing:**
    *   If `height_on_screen < ybuffer[i]`:
        *   Sample color from color map at `(wrapped_x, wrapped_y)` [S5, S6, unofficial].
        *   Apply fog if `z > MAX_DEPTH - FOG_START`: `color.a = 255 * (MAX_DEPTH - z) / FOG_START` [S6, unofficial].
        *   Draw a vertical line from `int(height_on_screen)` to `int(ybuffer[i])` using the sampled color [S2, S5, unofficial].
        *   Update `ybuffer[i] = height_on_screen` [S2, S5, unofficial].

6.  **Advance:**
    *   Increment `z` and `dz` for the next depth slice [S2, S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_heightfield(screen_width, screen_height, height_map, color_map, camera, map_width, map_height, screen_buffer):
    # Initialize occlusion buffer
    ybuffer = [screen_height] * screen_width
    
    # Precompute camera trigonometry
    cosang = math.cos(camera.rotation.y)
    sinang = math.sin(camera.rotation.y)
    
    # FOV factor
    fov_factor = camera.fov / 90.0
    
    # Depth loop parameters
    z = 1.0
    dz = 0.1  # Initial LOD step
    
    while z < camera.distance * fov_factor:
        # Calculate screen-space endpoints for current depth z
        plx = cosang * z + sinang * z + camera.position.x
        ply = sinang * z - cosang * z + camera.position.z
        prx = cosang * z - sinang * z + camera.position.x
        pry = sinang * z + cosang * z + camera.position.z
        
        # Pixel increments
        dx = (prx - plx) / screen_width
        dy = (pry - ply) / screen_width
        
        # Column loop
        for i in range(screen_width):
            # Map coordinates
            map_x = plx + dx * i
            map_y = ply + dy * i
            
            # Wrap coordinates
            wrapped_x = int(map_x) % map_width
            wrapped_y = int(map_y) % map_height
            
            # Sample height
            h = height_map[wrapped_y][wrapped_x]
            height_value = (h / 255.0) * camera.height_scale
            
            # Project to screen Y
            inv_z = 1.0 / z
            height_on_screen = (camera.position.z - height_value) * inv_z * camera.height_scale + camera.horizon
            
            # Clamp
            height_on_screen = max(0, min(screen_height - 1, height_on_screen))
            
            # Occlusion check
            if height_on_screen < ybuffer[i]:
                # Sample color
                color = color_map[wrapped_y][wrapped_x]
                
                # Fog
                if z > camera.distance - camera.fog_start:
                    fog_factor = (camera.distance - z) / camera.fog_start
                    color.a = int(255 * fog_factor)
                
                # Draw vertical line
                y_top = int(height_on_screen)
                y_bottom = int(ybuffer[i])
                for y in range(y_top, y_bottom):
                    screen_buffer[i + y * screen_width] = color
                
                # Update occlusion buffer
                ybuffer[i] = height_on_screen
        
        # Advance depth with LOD
        z += dz
        dz += 0.02  # Increase step size for distant slices [S5, unofficial]
```

**Edge Cases and Pitfalls:**
*   **Overshooting:** The naive distance field function $D(pos) = h(pos.xz) + pos.y$ can overestimate distance, causing rays to overshoot the heightfield if step size equals $D(pos)$ [S7, unofficial]. A shrink factor $\frac{1}{\sqrt{c^2+1}}$ should be applied, where $c$ is the bound on the heightfield's derivative [S7, unofficial].
*   **Map Dimensions:** Heightmap and color map dimensions must be powers of two for bitwise wrapping to work correctly [S4, S2, unofficial].
*   **Pitch Limits:** Pitch is limited to ±80° and roll is disabled to maintain stable view-Z slicing [S1, unofficial].
*   **Projection Bounds:** Projected height can be negative or exceed screen height; clamping is required [S3, S4, unofficial].
*   **Offset Errors:** Line drawing implementations may introduce 1-pixel offsets depending on coordinate system conventions [S6, unofficial].

## Subtopics

### [Vertical Buffer Terrain Rendering](3924-vertical-buffer-terrain-rendering.md)
A software rasterization technique that projects a 2D heightmap onto a screen by iterating through depth planes and drawing horizontal terrain slices from near to far. It solves the hidden surface problem for terrain by maintaining a per-column vertical occlusion buffer (`ybuf`), ensuring that only the closest visible terrain segment is drawn in each screen column. Unlike standard ray marching, it avoids per-pixel ray casting by using screen-space coordinate stepping and bitwise heightmap indexing, making it highly efficient for fixed-resolution 2D visualizations.

### [GBA Voxel Slice Heightmap Renderer](4080-gba-voxel-slice-heightmap-renderer.md)
A software rendering technique for 3D voxel terrain on constrained hardware that iterates over discrete depth/height slices, maps screen columns to world coordinates using precomputed lookup tables and fixed-point math, samples a heightmap, and draws vertical lines to a frame buffer while maintaining a per-column height buffer for occlusion. It builds on [Heightfield Rendering](1634-heightfield-rendering.md) by explicitly managing discrete depth slices with precomputed coordinate offsets (`matrizx`) to optimize the transformation loop for the Game Boy Advance's ARM7TDMI CPU, and differs from [Vertical Buffer Terrain Rendering](3924-vertical-buffer-terrain-rendering.md) by using a unified slice-based iteration structure rather than separate vertical buffer management.

## Operating characteristics
*   **Time Complexity:** $O(WIDTH \times (MAX\_DEPTH / LOD\_step))$ in the worst case, but optimized by variable column width (`colWidth`) which reduces the number of rays cast at greater distances [S6, unofficial].
*   **Memory Complexity:** $O(WIDTH + HEIGHT)$ for the screen buffer and occlusion buffer, plus $O(WIDTH \times HEIGHT)$ for the heightmap and color map [S2, S6, unofficial].
*   **Performance:** Performance scales with screen width and view distance. LOD reduces the number of samples at distance [S6, unofficial].
*   **Strengths:** Simple implementation, no need for complex 3D math per pixel, good performance on older hardware, easy to add fog and lighting [S2, S6, unofficial].
*   **Limitations:** Limited to heightfield-based terrain, no true 3D geometry (overhangs, caves), pitch and roll are restricted [S1, unofficial].
*   **When to Use:** Real-time terrain rendering for games with simple terrain (e.g., Comanche), embedded systems, or when GPU is unavailable [S4, S6, unofficial].
*   **When Not to Use:** Complex 3D scenes with overhangs, caves, or non-heightfield geometry [S7, unofficial].

## Background
Heightfield Rendering originates from the Comanche games, specifically the Voxel Space engine [S4, S6, unofficial]. It was popularized in modern implementations by s-macke/VoxelSpace and documented in a 2013 Codermind article [S4, unofficial]. The technique is a form of raycasting that projects a 2D heightmap onto a 2D screen, using a per-column depth buffer to handle occlusion [S3, S6, unofficial]. It is a CPU-driven rendering technique [S6, unofficial].

## Sources
[S1] varganorbert222/VoxelSpace, https://github.com/varganorbert222/VoxelSpace, fetched 2026-10-24 (unofficial)
[S2] Not-Nik/VoxelSpaceEngine, https://github.com/Not-Nik/VoxelSpaceEngine, fetched 2026-10-27 (unofficial)
[S3] AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, https://github.com/AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, fetched 2026-10-27 (unofficial)
[S4] matiaskotlik/voxelspace, https://github.com/matiaskotlik/voxelspace, fetched 2026-10-28 (unofficial)
[S5] kegma1/voxelspace_rendering, https://github.com/kegma1/voxelspace_rendering, fetched 2026-10-28 (unofficial)
[S6] PaigePalisade/HeightmapViewer, https://github.com/PaigePalisade/HeightmapViewer, fetched 2026-10-28 (unofficial)
[S7] A Note on Ray Marching with Heightfields, https://www.peterstefek.me/ray-marching-heightfields.html, fetched 2026-10-30 (unofficial)

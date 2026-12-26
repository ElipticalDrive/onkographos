# Heightfield Rendering

Also called: 2D Raycast Heightmap Renderer, Comanche Heightmap Algorithm, Comanche terrain engine, Heightmap Scanline Renderer, Scanline Heightmap Renderer, Terrain Raycaster, View-Z slices, Voxel-terrain-engine

## Overview
Heightfield Rendering is a software rendering technique that projects a 2D heightmap onto a 2D screen by casting rays from the camera through the scene depth at discrete intervals, sampling the heightmap to determine visible surface pixels, and filling vertical spans using a per-column occlusion buffer [S2, S3, S6, unofficial]. It solves the hidden surface problem for terrain without requiring a full 3D z-buffer by maintaining a `ybuffer` that tracks the lowest drawn pixel for each screen column, ensuring only the closest visible terrain segment is rendered [S1, S2, S6, unofficial]. Unlike standard ray marching which casts one ray per pixel, this method casts multiple rays per column at increasing depth intervals (Level of Detail) to create a perspective effect, making it highly efficient for fixed-resolution 2D visualizations [S2, S6, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A heightmap texture (or procedural function) $H(x, z)$, a color map $C(x, z)$, camera parameters (position $\mathbf{p}_{pos}$, rotation angle $\theta$, height $h_{eye}$, field of view $FOV$, maximum distance $z_{far}$), and screen resolution (width $W$, height $H$) [S2, S3, S6, unofficial]. The heightmap and color map are typically square, power-of-two dimensions (e.g., 1024×1024) to allow bitwise wrapping [S2, S4, unofficial].
- **Outputs:** A 2D screen buffer of size $W \times H$, where each pixel contains a color value [S2, unofficial].

**Data Structures:**
1. **Camera:** `position` (3D vector), `rotation` (scalar angle $\theta$ or 2D vector), `height` (eye height), `fov` (field of view), `distance` (max depth $z_{far}$) [S2, S3, S4, unofficial].
2. **Map:** `width`, `height` (dimensions), `shift` ($\log_2(\text{width})$ for bitwise modulo), `height_map` (array of height values), `color_map` (array of color values) [S2, S4, unofficial].
3. **Screen Buffer:** 1D array of colors indexed by $x + y \times W$ [S2, unofficial].
4. **Occlusion Buffer (`ybuffer`):** 1D integer array of size $W$, initialized to $H$ (the bottom of the screen). Stores the lowest drawn Y coordinate per column for hidden surface removal [S5, S6, unofficial].

**Parameters:**
- `deltaZ`: Initial depth step size. Default: 0.1 [S2, unofficial].
- `RENDER_DETAIL`: Controls multiplicative step size. Default: 150.0 [S4, unofficial].
- `LOD_DISTANCE`: Distance interval for LOD increase. Default: 256 [S6, unofficial].
- `LOD_AMOUNT`: Multiplier for LOD step increase. Default: 1.5 [S6, unofficial].
- `FOG_START`: Distance at which fog begins. Default: 256 [S6, unofficial].
- `CLOSE_LOD`: Multiplier for column width near camera. Default: 1.0 [S6, unofficial].
- `scale_height`: Vertical scaling factor. Default: 1.0 or aspect-ratio adjusted [S5, S6, unofficial].
- `horizon`: Vertical screen offset for the horizon line. Default: 120.0 [S5, unofficial].

**Algorithm Steps:**

1. **Initialization:**
    - Initialize `ybuffer` of size $W$ with value $H$ [S5, S6, unofficial].
    - Calculate camera trigonometry: $sin\theta = \sin(\theta)$, $cos\theta = \cos(\theta)$ [S2, unofficial].
    - Calculate FOV factor: $fovFactor = FOV / 90.0$ [S2, unofficial] or $viewFactor = \sin(FOV/2)$ [S6, unofficial].
    - Set initial depth $z = 1.0$ and step $dz = deltaZ$ [S2, S5, unofficial].

2. **Depth Loop (View-Z Slicing):**
    - Iterate $z$ from 1.0 to $z_{far}$ (or $distance \times fovFactor$) [S2, S4, S5, unofficial].
    - Update $z$ using $z += dz$ or $z += (z / RENDER\_DETAIL).max(1.0)$ [S4, S5, unofficial].
    - Increase $dz$ for LOD: $dz += 0.02$ or $dz += 0.00025f$ [S2, S5, unofficial].

3. **Column Sampling:**
    - Determine column width: $colWidth = \lfloor W / (viewFactor \times z \times 2 \times CLOSE\_LOD) \rfloor$. If $colWidth < 1$, set to 1 [S6, unofficial].
    - Iterate screen columns $sx$ from 0 to $W$ with step $colWidth$ [S6, unofficial].
    - For each column, calculate the sample position in camera space:
        - $x_{cam} = \text{Lerp}(-viewFactor \times z, viewFactor \times z, sx/W)$ [S6, unofficial].
        - $y_{cam} = z$ [S6, unofficial].
        - Apply rotation:
            - $samplePos.x = cos\theta \times x_{cam} - sin\theta \times y_{cam}$ [S6, unofficial].
            - $samplePos.y = sin\theta \times x_{cam} + cos\theta \times y_{cam}$ [S6, unofficial].
        - Translate by player position:
            - $samplePos.x += p_{pos}.x$
            - $samplePos.y += p_{pos}.y$ [S6, unofficial].
    - Alternatively, compute ray endpoints for the current depth $z$:
        - $plx = cos\theta \times z + sin\theta \times z + p_{pos}.x$ [S2, S3, unofficial].
        - $ply = sin\theta \times z - cos\theta \times z + p_{pos}.z$ [S2, S3, unofficial].
        - $prx = cos\theta \times z - sin\theta \times z + p_{pos}.x$ [S2, S3, unofficial].
        - $pry = sin\theta \times z + cos\theta \times z + p_{pos}.z$ [S2, S3, unofficial].
        - Calculate increments: $dx = (prx - plx) / W$, $dy = (pry - ply) / W$ [S2, S5, unofficial].
        - For each screen pixel $i$ from 0 to $W-1$:
            - $map\_x = plx + i \times dx$
            - $map\_y = ply + i \times dy$ [S2, S5, unofficial].

4. **Heightmap Sampling:**
    - Wrap coordinates to map dimensions using bitwise AND (if power-of-two) or modulo:
        - $wrapped\_x = map\_x \ \& \ (map\_width - 1)$ [S2, S4, unofficial].
        - $wrapped\_y = map\_y \ \& \ (map\_height - 1)$ [S2, S4, unofficial].
    - Sample height: $h_{val} = height\_map[wrapped\_x, wrapped\_y]$ [S5, unofficial].
    - Convert height to world units: $height\_value = (h_{val} / 255.0) \times scale\_height$ [S5, unofficial] or $z_{terrain} = -h_{val} \times zScale + p_{pos}.z$ [S6, unofficial].

5. **Projection and Occlusion:**
    - Calculate projected screen Y:
        - $y_{screen} = \frac{p_{pos}.z - height\_value}{z} \times scale\_height + horizon$ [S5, unofficial].
        - Or: $sy = \frac{z_{terrain}}{z} \times H + H/2$ [S6, unofficial].
        - Or: $proj\_height = \lfloor \frac{camera.height - heightmap}{z} \times SCALE\_FACTOR + camera.horizon \rfloor$ [S3, unofficial].
    - Clamp $y_{screen}$ to $[0, H-1]$ [S3, S4, unofficial].
    - **Hidden Surface Removal:** If $y_{screen} < ybuffer[i]$ (or $ybuffer[sx+i]$):
        - Sample color: $color = color\_map[wrapped\_x, wrapped\_y]$ [S5, unofficial].
        - Apply fog: If $z > z_{far} - FOG\_START$, $color.a = 255 \times \frac{z_{far} - z}{FOG\_START}$ [S6, unofficial].
        - Draw vertical line from $y_{screen}$ to $ybuffer[i]$ with $color$ [S2, S5, unofficial].
        - Update $ybuffer[i] = y_{screen}$ [S2, S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_heightfield(screen_width, screen_height, height_map, color_map, camera, map_width, map_height):
    # Initialize occlusion buffer
    ybuffer = [screen_height] * screen_width
    # Initialize screen buffer (1D array of colors)
    screen = [0] * (screen_width * screen_height)
    
    # Camera parameters
    cam_x, cam_y, cam_z = camera.position
    cam_height = camera.height
    cam_angle = camera.rotation
    fov = camera.fov
    z_far = camera.distance
    scale_height = camera.scale_height
    horizon = camera.horizon
    
    # Precompute trigonometry
    sin_ang = math.sin(cam_angle)
    cos_ang = math.cos(cam_angle)
    
    # FOV factor for perspective
    fov_factor = fov / 90.0
    
    # Depth loop parameters
    z = 1.0
    dz = 0.1
    fog_start = 256
    
    while z < z_far * fov_factor:
        # Ray endpoints for current depth z
        plx = cos_ang * z + sin_ang * z + cam_x
        ply = sin_ang * z - cos_ang * z + cam_z
        prx = cos_ang * z - sin_ang * z + cam_x
        pry = sin_ang * z + cos_ang * z + cam_z
        
        # Increments per screen pixel
        dx = (prx - plx) / screen_width
        dy = (pry - ply) / screen_width
        
        for i in range(screen_width):
            # Calculate map coordinates for pixel i at depth z
            map_x = plx + i * dx
            map_y = ply + i * dy
            
            # Wrap coordinates (power-of-two maps use bitwise AND)
            wrapped_x = int(map_x) & (map_width - 1)
            wrapped_y = int(map_y) & (map_height - 1)
            
            # Sample height
            h_val = height_map[wrapped_x, wrapped_y]
            height_value = (h_val / 255.0) * scale_height
            
            # Project to screen Y
            height_on_screen = (cam_height - height_value) / z * scale_height + horizon
            
            # Clamp to screen bounds
            y_top = int(max(0, min(screen_height - 1, height_on_screen)))
            
            # Occlusion check
            if y_top < ybuffer[i]:
                # Sample color
                color = color_map[wrapped_x, wrapped_y]
                
                # Fog
                if z > z_far - fog_start:
                    alpha = int(255 * (z_far - z) / fog_start)
                    color = (color[0], color[1], color[2], alpha)
                
                # Draw vertical line from y_top to ybuffer[i]
                for y in range(y_top, ybuffer[i]):
                    screen[i + y * screen_width] = color
                
                # Update buffer
                ybuffer[i] = y_top
                
        # Advance depth and LOD
        z += dz
        dz += 0.02
```

**Edge Cases and Pitfalls:**
- Pitch is limited to ±80° and roll is disabled to maintain stable view-Z slicing [S1, unofficial].
- Map dimensions must be a power of two for bitwise wrapping to work correctly; non-power-of-two sizes require slower modulo operations or fail [S4, unofficial].
- The naive distance field function $D(pos) = h(pos.xz) + pos.y$ can overestimate distance in the ray direction, causing overshoot if a step size of $D(pos)$ is used without a shrink factor [S7, unofficial].
- `proj_height` can be negative or exceed screen height; handled by clamping to $[0, SCREEN\_HEIGHT-1]$ [S3, unofficial].
- Line drawing implementations may introduce a 1-pixel offset depending on coordinate system conventions [S6, unofficial].

## Subtopics

### [Vertical Buffer Terrain Rendering](3924-vertical-buffer-terrain-rendering.md)
A software rasterization technique that projects a 2D heightmap onto a screen by iterating through depth planes and drawing horizontal terrain slices from near to far. It solves the hidden surface problem for terrain by maintaining a per-column vertical occlusion buffer (`ybuf`), ensuring that only the closest visible terrain segment is drawn in each screen column. Unlike standard ray marching, it avoids per-pixel ray casting by using screen-space coordinate stepping and bitwise heightmap indexing, making it highly efficient for fixed-resolution 2D visualizations.

### [GBA Voxel Slice Heightmap Renderer](4080-gba-voxel-slice-heightmap-renderer.md)
A software rendering technique for 3D voxel terrain on constrained hardware that iterates over discrete depth/height slices, maps screen columns to world coordinates using precomputed lookup tables and fixed-point math, samples a heightmap, and draws vertical lines to a frame buffer while maintaining a per-column height buffer for occlusion.

## Operating characteristics
- **Time Complexity:** $O(W \times \frac{z_{far}}{LOD\_step})$ in the worst case, where $W$ is screen width. The LOD mechanism reduces the number of rays cast at greater distances by increasing the step size $dz$ and column width [S6, unofficial].
- **Memory Complexity:** $O(W + H_{map} \times W_{map})$ for the occlusion buffer and map textures. The occlusion buffer is $O(W)$ [S2, S6, unofficial].
- **Performance:** Highly efficient on CPU for fixed-resolution 2D outputs due to simple arithmetic and bitwise operations. Avoids complex 3D ray-sphere/box intersections [S6, unofficial]. Performance degrades if $z_{far}$ is very large without LOD, or if map dimensions are not power-of-two (requiring slower modulo operations) [S2, S4, S6, unofficial].
- **Strengths:** Simple implementation, low memory footprint, real-time performance on modest hardware, natural handling of terrain occlusion via `ybuffer` [S2, S6, unofficial].
- **Limitations:** Limited to heightfield terrains (no overhangs or caves), pitch is limited (typically ±80°) and roll is disabled to maintain stable view-Z slicing [S1, unofficial], perspective distortion at extreme FOVs, and requires power-of-two map dimensions for optimal bitwise wrapping [S4, unofficial].
- **When to Use:** Retro-style terrain rendering, 2D side-scrollers with perspective, or constrained hardware where GPU ray marching is unavailable [S4, unofficial].
- **When Not to Use:** Scenes with complex 3D geometry, overhangs, or non-heightfield surfaces [G].

## Background
Heightfield Rendering originates from the *Comanche* video games (1990s), specifically the *Comanche* series which popularized the "Voxel Space" terrain engine [S4, unofficial]. It was documented in a 2013 Codermind article "Voxel-terrain-engine-building-the-terrain.html" and later implemented in modern open-source projects like *VoxelSpace* by s-macke and others [S4, unofficial]. The technique is a form of image-order rendering that predates modern GPU-based ray marching, relying on CPU-driven scanline or column-based projection [S2, S6, unofficial].

## Sources
[S1] varganorbert222/VoxelSpace, https://github.com/varganorbert222/VoxelSpace, fetched 2026-10-24 (unofficial)
[S2] Not-Nik/VoxelSpaceEngine, https://github.com/Not-Nik/VoxelSpaceEngine, fetched 2026-10-27 (unofficial)
[S3] AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, https://github.com/AndreasVlcek/Voxel-Space-Engine-Comanche-Terrain-Rendering, fetched 2026-10-27 (unofficial)
[S4] matiaskotlik/voxelspace, https://github.com/matiaskotlik/voxelspace, fetched 2026-10-28 (unofficial)
[S5] kegma1/voxelspace_rendering, https://github.com/kegma1/voxelspace_rendering, fetched 2026-10-28 (unofficial)
[S6] PaigePalisade/HeightmapViewer, https://github.com/PaigePalisade/HeightmapViewer, fetched 2026-10-28 (unofficial)
[S7] A Note on Ray Marching with Heightfields, https://www.peterstefek.me/ray-marching-heightfields.html, fetched 2026-10-30 (unofficial)

# Dual-Layer DDA Raycasting

Also called: 3D Raycaster, 3D Raycasting with Dual-Layer DDA, DDA Raycasting, DDA impl, Digital Differential Analyzer Raycasting, Voxel Marching

## Overview
Dual-Layer DDA Raycasting traverses a 3D voxel grid using the Digital Differential Analyzer algorithm to simultaneously detect occupied cells in two distinct vertical layers (typically floor and ceiling) per screen column [S3, unofficial]. It extends standard DDA traversal by maintaining separate hit states for each layer within a single pass, enabling correct depth ordering and lighting for both planes without sequential ray casts [S3, unofficial]. It builds on [Voxel Raycasting with DDA and Vertical Stripe Rendering](2206-voxel-raycasting-with-dda-and-vertical-stripe-rendering.md) by generalizing the vertical stripe concept to support two independent depth buffers per column [S3, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `worldMap`: 3D array `worldMap[layer][z][y][x]` representing the voxel grid, where layer 0 and layer 1 store distinct vertical planes [S3, unofficial].
- `cameraPos`: 3D position $(pos.x, pos.y, pos.z)$ [S1, unofficial].
- `cameraDir` & `cameraPlane`: 3D vectors $(dir.x, dir.y, dir.z)$ and $(plane.x, plane.y, plane.z)$ defining the camera orientation and perspective plane [S1, unofficial].
- `screenHeight` ($h$): Rendering window height in pixels [S3, unofficial].
- `maxDistance`: Maximum ray traversal distance before termination [S2, unofficial].

**Outputs:**
- Rendered vertical stripes for the first occupied voxel in each layer per screen column [S3, unofficial].

### Data Structures
The implementation uses the following structures (based on [S1, S3, unofficial]):
- `Point3D`: fields `x`, `y`, `z` (float) [S1, unofficial].
- `pos`: fields `x`, `y`, `z` (integer/char) [S1, unofficial].
- `step`, `s`, `delta`, `sdist`: parallel structures to `Point3D` or `pos` storing traversal state, direction signs, inverse magnitudes, and boundary distances [S1, unofficial].

### Algorithm Steps
1. **Initialize Ray Direction & Delta Distances**: Compute ray direction components from camera position, direction, and plane [S1, unofficial]. Calculate delta distances as the inverse absolute direction components: $\delta.a = 1.0 / |rayd.a|$ for $a \in \{x, y, z\}$ [S1, unofficial].
2. **Initialize Map Position & Side Distances**: Set current map coordinates to the floor of the camera position [S1, unofficial]. Determine step direction ($\pm 1$) based on ray direction sign [S1, unofficial]. Initialize side distances to the next grid boundary: if $rayd.a < 0$, $sdist.a = (pos.a - map.a) \cdot \delta.a$; else $sdist.a = (map.a + 1 - pos.a) \cdot \delta.a$ [S1, unofficial].
3. **Dual-Layer Traversal Loop**: Iterate until both layers are hit [S3, unofficial]. Compare $sdist$ values to find the closest axis boundary [S1, unofficial]. Advance the ray along that axis, update $sdist$ by adding $\delta$, increment map coordinates by $step$, and record the hit side [S1, unofficial]. Check `worldMap[0]` and `worldMap[1]` at the new coordinates to set hit flags [S3, unofficial].
4. **Calculate Perpendicular Distance**: Upon a hit, compute the perpendicular distance to the wall: $perpWallDist = (map.a - pos.a + (1 - step.a) / 2) / rayd.a / 2$, where $a$ corresponds to the hit side [S3, unofficial].
5. **Render Vertical Stripes**: Calculate line height $lineHeight = \lfloor h / perpWallDist \rfloor$ [S3, unofficial]. For layer 0, set $drawStart = \lfloor h/2 \rfloor$ and $drawEnd = \lfloor lineHeight/2 + h/2 \rfloor$ [S3, unofficial]. For layer 1, set $drawStart = \lfloor -lineHeight/2 + h/2 \rfloor$ and $drawEnd = \lfloor h/2 \rfloor$ [S3, unofficial]. Clamp both to $[0, h)$ and draw vertical lines, halving brightness if the hit side indicates a shadowed face [S3, unofficial].
6. **Lighting & Coloring**: Compute distance to light source $lightDist = \sqrt{(light.x - hit.x)^2 + (light.y - hit.y)^2 + (light.z - hit.z)^2}$ [S1, unofficial]. Apply thresholds: if $lightDist > 32$, color = 32; if $lightDist > 4$, color = $1024 / lightDist$; else color = 255 [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_layer_dda_raycast(worldMap, cameraPos, cameraDir, cameraPlane, cameraX, cameraY, h, light):
    # 1. Initialize ray direction and delta distances
    rayd_x = cameraDir.x + cameraPlane.x * cameraX
    rayd_y = cameraDir.y + cameraPlane.y * cameraX
    rayd_z = cameraDir.z + cameraPlane.z * cameraY

    delta_x = 1.0 / abs(rayd_x) if rayd_x != 0 else float('inf')
    delta_y = 1.0 / abs(rayd_y) if rayd_y != 0 else float('inf')
    delta_z = 1.0 / abs(rayd_z) if rayd_z != 0 else float('inf')

    # 2. Initialize map position and side distances
    map_x = int(cameraPos.x)
    map_y = int(cameraPos.y)
    map_z = int(cameraPos.z)

    step_x = -1 if rayd_x < 0 else 1
    step_y = -1 if rayd_y < 0 else 1
    step_z = -1 if rayd_z < 0 else 1

    sdist_x = (cameraPos.x - map_x) * delta_x if rayd_x < 0 else (map_x + 1 - cameraPos.x) * delta_x
    sdist_y = (cameraPos.y - map_y) * delta_y if rayd_y < 0 else (map_y + 1 - cameraPos.y) * delta_y
    sdist_z = (cameraPos.z - map_z) * delta_z if rayd_z < 0 else (map_z + 1 - cameraPos.z) * delta_z

    hitA = False
    hitB = False
    side = 0
    perpWallDist = 0.0
    hit_side = 0

    # 3. Dual-layer traversal loop
    while not (hitA and hitB):
        if sdist_x < sdist_y:
            if sdist_x < sdist_z:
                sdist_x += delta_x
                map_x += step_x
                side = 0
            else:
                sdist_z += delta_z
                map_z += step_z
                side = 2
        else:
            if sdist_y < sdist_z:
                sdist_y += delta_y
                map_y += step_y
                side = 1
            else:
                sdist_z += delta_z
                map_z += step_z
                side = 2

        if not hitA and worldMap[0][map_z][map_y][map_x] > 0:
            hitA = True
            hit_side = side
            if side == 0: perpWallDist = (map_x - cameraPos.x + (1 - step_x) / 2) / rayd_x / 2
            elif side == 1: perpWallDist = (map_y - cameraPos.y + (1 - step_y) / 2) / rayd_y / 2
            else: perpWallDist = (map_z - cameraPos.z + (1 - step_z) / 2) / rayd_z / 2

        if not hitB and worldMap[1][map_z][map_y][map_x] > 0:
            hitB = True
            hit_side = side
            if side == 0: perpWallDist = (map_x - cameraPos.x + (1 - step_x) / 2) / rayd_x / 2
            elif side == 1: perpWallDist = (map_y - cameraPos.y + (1 - step_y) / 2) / rayd_y / 2
            else: perpWallDist = (map_z - cameraPos.z + (1 - step_z) / 2) / rayd_z / 2

    # 4. Render vertical stripes
    if hitA:
        lineHeight = int(h / perpWallDist)
        drawStart = int(h / 2)
        drawEnd = int(lineHeight / 2 + h / 2)
        drawStart = max(0, drawStart)
        drawEnd = min(h - 1, drawEnd)
        # Draw vertical line from drawStart to drawEnd, halve brightness if hit_side == 1

    if hitB:
        lineHeight = int(h / perpWallDist)
        drawStart = int(-lineHeight / 2 + h / 2)
        drawEnd = int(h / 2)
        drawStart = max(0, drawStart)
        drawEnd = min(h - 1, drawEnd)
        # Draw vertical line from drawStart to drawEnd, halve brightness if hit_side == 1

    # 5. Lighting & Coloring
    if hit_side == 0:
        hit_x = map_x + (1 if rayd_x < 0 else 0)
        relative_hit = hit_x - cameraPos.x
        hit_y = cameraPos.y + relative_hit / rayd_x * rayd_y
        hit_z = cameraPos.z + relative_hit / rayd_x * rayd_z
    elif hit_side == 1:
        hit_y = map_y + (1 if rayd_y < 0 else 0)
        relative_hit = hit_y - cameraPos.y
        hit_x = cameraPos.x + relative_hit / rayd_y * rayd_x
        hit_z = cameraPos.z + relative_hit / rayd_y * rayd_z
    else:
        hit_z = map_z + (1 if rayd_z < 0 else 0)
        relative_hit = hit_z - cameraPos.z
        hit_x = cameraPos.x + relative_hit / rayd_z * rayd_x
        hit_y = cameraPos.y + relative_hit / rayd_z * rayd_z

    light_dist = ((light.x - hit_x)**2 + (light.y - hit_y)**2 + (light.z - hit_z)**2)**0.5
    if light_dist > 32:
        color = 32
    elif light_dist > 4:
        color = 1024 / light_dist
    else:
        color = 255
```

### Parameters
- `maxDistance`: Default 1000 units [S2, unofficial].
- `lightDistanceThresholds`: 32 (maximum distance for lighting calculation), 4 (minimum distance for bright lighting) [S1, unofficial].
- `reflectionAttenuation`: 1.2 (color is divided by this value after reflection) [S1, unofficial].

### Edge Cases and Pitfalls
- **Zero Direction Component**: If $rayd.x$, $rayd.y$, or $rayd.z$ is zero, division by zero occurs in delta distance calculation [S2, unofficial]. Guard against this by setting the corresponding $\delta$ to infinity or handling axis-aligned rays separately [G].
- **Reflections**: If block type 6 triggers reflection, the ray direction and step are reversed for the hit side, and traversal restarts from the new position [S1, unofficial]. This requires careful state management to avoid infinite loops [S1, unofficial].
- **Boundary Conditions**: Ensure map coordinates remain within grid bounds before accessing `worldMap` [S2, unofficial].

## Subtopics

### [Voxel Raycasting with Vertical Slicing](2296-voxel-raycasting-with-vertical-slicing.md)
Extends dual-layer to 12 vertical layers for internal structure visualization. Choose when voxel thickness and internal geometry are critical.

### [Dual-Cell DDA Raycasting for Particles](5053-dual-cell-dda-raycasting-for-particles.md)
Optimizes for particle volumes using dual cells. Choose for glossy/refractive particle rendering.

### [Raycasting Texture Coordinate Calculation](5470-raycasting-texture-coordinate-calculation.md)
Computes texture coordinates from DDA state. Choose when texturing is required.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Why is my raycaster so slow?, https://computergraphics.stackexchange.com/questions/9465/why-is-my-raycaster-so-slow, fetched 2026-10-24 (unofficial)
[S2] 3D/ray/casting/dda/main.odin, https://github.com/algo-boyz/odins-raylib/blob/52b8fddb/3D/ray/casting/dda/main.odin, fetched 2026-10-25 (unofficial)
[S3] JCLemme/voxnine, https://github.com/JCLemme/voxnine, fetched 2026-10-28 (unofficial)

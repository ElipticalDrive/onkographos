# Ray Casting via Grid Line Intersection

Also called: DDA Raycasting, DDA Raycasting with Fish-eye Correction, Horizontal/Vertical Hit Comparison Raycaster, Vertical/Horizontal Collision Casting, Wolfy Style DDA Raycasting

## Overview
This method is a 2D grid-based raycasting algorithm that traces a ray from a player position through a grid of blocks to find the first wall intersection [S1, unofficial]. It distinguishes itself by explicitly calculating vertical and horizontal grid crossings separately, selecting the closest hit between the two traces, and applying a fish-eye correction to the distance for rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** 2D grid map (`level`), player position (`player.x`, `player.y`), ray angle (`angle`), grid cell size (`BLOCK_SIZE`), grid dimensions (`MAP_SIZE_X`, `MAP_SIZE_Y`), small epsilon (`EPSILON`), and scan mode (`scanmode`) [S1, unofficial].
- **Output:** Hit object containing intersection coordinates (`ray_x`, `ray_y`), direct distance (`distance_direct`), perpendicular distance (`distance_perpendicular`), step count, and texture coordinate (`texture_x`) [S1, unofficial].

**Data Structures:**
- `level`: A 2D array where `level[grid_y][grid_x]` stores wall type or color; a value greater than 0 indicates a wall [S1, unofficial].
- `shared.wall_colors_textures_list`: A dictionary mapping texture IDs to pixel arrays for rendering [S1, unofficial].

**Numbered Steps:**
1. Initialize horizontal ray parameters: Calculate `delta_yi` as `BLOCK_SIZE - offset_py` if `y_sign` is 1, else `-offset_py` [S1, unofficial].
2. If `delta_yi` is 0, set `distance_h` to 1000000 [S1, unofficial].
3. Calculate `delta_xi = delta_yi * (1 / tan(angle))` [S1, unofficial].
4. Adjust `delta_yi` for backward ray direction: If `y_sign` is -1, add `-EPSILON` to `delta_yi` to ensure correct grid index selection backwards [S1, unofficial].
5. Compute vertical ray direction: `right = abs(floor((angle - π / 2) / π) % 2)` [S2, unofficial].
6. Compute first vertical grid line intersection X: `firstX = right ? floor(player.x / 1) * 1 + 1 : floor(player.x / 1) * 1` [S2, unofficial].
7. Compute corresponding Y: `firstY = player.y + (firstX - player.x) * tan(angle)` [S2, unofficial].
8. Initialize ray position: `ray_x = player.x + delta_xi`, `ray_y = player.y + delta_yi` [S1, unofficial].
9. Calculate external deltas: `delta_ye = BLOCK_SIZE * y_sign`, `delta_xe = abs(1 / tan(angle) * BLOCK_SIZE) * x_sign` [S1, unofficial].
10. Set step vectors: `xA = right ? 1 : -1`, `yA = xA * tan(angle)` [S2, unofficial].
11. Loop for horizontal hit detection: Increment `steps_h` [S1, unofficial].
12. If `steps_h > MAP_SIZE_X * 2`, print error and quit [S1, unofficial].
13. Clamp `ray_x` to `[0, MAP_SIZE_X * BLOCK_SIZE - 1]` and `ray_y` to `[0, MAP_SIZE_Y * BLOCK_SIZE - 1]` [S1, unofficial].
14. Compute grid indices: `grid_x = int(ray_x / BLOCK_SIZE)`, `grid_y = int(ray_y / BLOCK_SIZE)` [S1, unofficial].
15. Check if `grid_x` or `grid_y` is out of bounds `[0, MAP_SIZE_X)` or `[0, MAP_SIZE_Y)`; if so, print error and quit [S1, unofficial].
16. Advance ray: `ray_x += delta_xe`, `ray_y += delta_ye` [S1, unofficial].
17. Compute horizontal ray direction: `up = abs(floor(angle / π) % 2)` [S2, unofficial].
18. Compute first horizontal grid line intersection Y: `firstY = up ? floor(player.y / 1) * 1 : floor(player.y / 1) * 1 + 1` [S2, unofficial].
19. Compute corresponding X: `firstX = player.x + (firstY - player.y) / tan(angle)` [S2, unofficial].
20. Set step vectors: `yA = up ? -1 : 1`, `xA = yA / tan(angle)` [S2, unofficial].
21. Loop stepping: `cellX = right ? floor(nextX / 1) : floor(nextX / 1) - 1`, `cellY = floor(nextY / 1)` [S2, unofficial].
22. Check bounds. If not a wall, `nextX += xA`, `nextY += yA` [S2, unofficial].
23. Select final hit: Compare `distance_h` and `distance_v` [S1, unofficial].
24. If `scanmode` is `'vertical'`, use vertical hit [S1, unofficial].
25. If `'horizontal'`, use horizontal hit [S1, unofficial].
26. If `'shortest'` (default), use the hit with the smaller distance [S1, unofficial].
27. Store selected `ray_x`, `ray_y`, `distance_direct`, `steps`, and `texture_x` [S1, unofficial].
28. Return hit object with Euclidean distance: `distance = sqrt((player.x - nextX)^2 + (player.y - nextY)^2)` [S2, unofficial].

**Formulas:**
- Fish-eye correction: `distance_perpendicular = distance_direct * cos(player.view_angle - ray_angle)` [S1, unofficial].
- Texture coordinate: `texture_x = (next_rayhit_x % BLOCK_SIZE) / BLOCK_SIZE` [S1, unofficial].

**Parameters:**
- `BLOCK_SIZE`: The size of each grid cell in world units, used to convert coordinates to grid indices and calculate deltas [S1, unofficial].
- `MAP_SIZE_X`, `MAP_SIZE_Y`: The dimensions of the grid in cells, used for boundary checks and loop termination [S1, unofficial].
- `EPSILON`: A small value added to `delta_yi` when `y_sign` is -1 to correctly select the grid index backwards [S1, unofficial].
- `distance_h`: Initial high value (1000000) for horizontal distance to prevent premature selection if no hit occurs [S1, unofficial].

**Edge Cases and Pitfalls:**
- Ray direction backward along the Y-axis requires adding `-EPSILON` to `delta_yi` to ensure correct grid index selection [S1, unofficial].
- Out-of-bounds grid access requires clamping coordinates before access and explicit bounds checks, quitting the program if indices fall outside `[0, MAP_SIZE_X)` or `[0, MAP_SIZE_Y)` [S1, unofficial].
- Infinite loop prevention is enforced by a maximum step count of `MAP_SIZE_X * 2` in the horizontal hit detection loop [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_casting_via_grid_line_intersection(level, player_x, player_y, angle, block_size, map_size_x, map_size_y, epsilon, scan_mode, view_angle):
    # 1. Initialize horizontal ray parameters
    offset_py = player_y % block_size
    y_sign = 1 if angle % (2 * math.pi) < math.pi else -1
    delta_yi = (block_size - offset_py) if y_sign == 1 else -offset_py
    
    # 2. If delta_yi is 0, set distance_h to 1000000
    if delta_yi == 0:
        distance_h = 1000000
        
    # 3. Calculate delta_xi
    delta_xi = delta_yi * (1.0 / math.tan(angle))
    
    # 4. Adjust delta_yi for backward ray direction
    if y_sign == -1:
        delta_yi -= epsilon
        
    # 5. Compute vertical ray direction
    right = abs(math.floor((angle - math.pi / 2) / math.pi) % 2)
    
    # 6. Compute first vertical grid line intersection X
    first_x = (math.floor(player_x / 1) * 1 + 1) if right else (math.floor(player_x / 1) * 1)
    
    # 7. Compute corresponding Y
    first_y = player_y + (first_x - player_x) * math.tan(angle)
    
    # 8. Initialize ray position
    ray_x = player_x + delta_xi
    ray_y = player_y + delta_yi
    
    # 9. Calculate external deltas
    delta_ye = block_size * y_sign
    x_sign = 1 if right else -1
    delta_xe = abs(1.0 / math.tan(angle) * block_size) * x_sign
    
    # 10. Set step vectors
    x_step_v = 1 if right else -1
    y_step_v = x_step_v * math.tan(angle)
    
    # 11-16. Loop for horizontal hit detection
    steps_h = 0
    while steps_h <= map_size_x * 2:
        steps_h += 1
        ray_x += delta_xe
        ray_y += delta_ye
        ray_x = max(0.0, min(ray_x, map_size_x * block_size - 1))
        ray_y = max(0.0, min(ray_y, map_size_y * block_size - 1))
        grid_x = int(ray_x / block_size)
        grid_y = int(ray_y / block_size)
        if not (0 <= grid_x < map_size_x and 0 <= grid_y < map_size_y):
            raise ValueError("Out of bounds grid access")
        if level[grid_y][grid_x] > 0:
            break
    vertical_hit_dist = math.sqrt((player_x - ray_x)**2 + (player_y - ray_y)**2)
    
    # 17. Compute horizontal ray direction
    up = abs(math.floor(angle / math.pi) % 2)
    
    # 18. Compute first horizontal grid line intersection Y
    first_y = (math.floor(player_y / 1) * 1) if up else (math.floor(player_y / 1) * 1 + 1)
    
    # 19. Compute corresponding X
    first_x = player_x + (first_y - player_y) / math.tan(angle)
    
    # 20. Set step vectors
    y_step_h = -1 if up else 1
    x_step_h = y_step_h / math.tan(angle)
    
    # 21-22. Loop stepping
    next_x = first_x
    next_y = first_y
    while True:
        cell_x = math.floor(next_x / 1)
        cell_y = (math.floor(next_y / 1) - 1) if up else math.floor(next_y / 1)
        if not (0 <= cell_y < map_size_y and 0 <= cell_x < map_size_x):
            break
        if level[cell_y][cell_x] == 0:
            next_x += x_step_h
            next_y += y_step_h
        else:
            break
    horizontal_hit_dist = math.sqrt((player_x - next_x)**2 + (player_y - next_y)**2)
    
    # 23-26. Select final hit
    if scan_mode == 'vertical':
        selected_dist = vertical_hit_dist
        selected_x, selected_y = ray_x, ray_y
    elif scan_mode == 'horizontal':
        selected_dist = horizontal_hit_dist
        selected_x, selected_y = next_x, next_y
    else:
        if vertical_hit_dist < horizontal_hit_dist:
            selected_dist = vertical_hit_dist
            selected_x, selected_y = ray_x, ray_y
        else:
            selected_dist = horizontal_hit_dist
            selected_x, selected_y = next_x, next_y
            
    # 27. Store selected values
    distance_direct = selected_dist
    distance_perpendicular = distance_direct * math.cos(view_angle - angle)
    texture_x = (selected_x % block_size) / block_size
    
    # 28. Return hit object
    return {
        'distance_direct': distance_direct,
        'distance_perpendicular': distance_perpendicular,
        'texture_x': texture_x
    }
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Explicitly calculates vertical and horizontal traces separately, allowing precise control over hit selection and fish-eye correction [S1, unofficial].
- **Limitations:** Requires computing two separate traces and comparing distances, which may be less efficient than a single unified DDA traversal [S1, unofficial].
- **When to use:** Suitable for 2D grid-based raycasting where explicit horizontal/vertical hit comparison and fish-eye correction are required [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
Origin: Not given in the sources. History and development: Not given in the sources. Where it is used: Implemented in a Pygame-based Wolfenstein 3D-style demo application [S1, unofficial].

## Sources
[S1] roymasad/3draycaster, https://github.com/roymasad/3draycaster, fetched 2026-10-24 (unofficial)
[S2] Raycasting Prototype with DDA - GitHub, https://github.com/GPMLAD/raycasting, fetched 2026-10-25 (unofficial)

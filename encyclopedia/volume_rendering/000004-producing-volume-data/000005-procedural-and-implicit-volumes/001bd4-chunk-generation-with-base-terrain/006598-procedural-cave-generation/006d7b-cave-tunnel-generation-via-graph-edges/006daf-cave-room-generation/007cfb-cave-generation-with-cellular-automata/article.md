# Cave Generation with Cellular Automata

Also called: Cave Generation, Cave Map Creation, Grid-based Terrain Generation, MapGenerator, Procedural Cave Mesh, Random Map Generation with Cellular Automata Smoothing, Random Map Generation with Smoothing

## Overview
Cave Generation with Cellular Automata is a procedural technique that creates a 2D binary map of a cave by randomly filling interior cells and iteratively smoothing the result using a cellular automata rule based on neighbor wall counts [S1, S2, S3, unofficial]. It differs from [Cave Room Generation](21416-cave-room-generation.md) by generating organic, continuous tunnel networks rather than static, prefab-defined rooms, and from [Cave Tunnel Generation via Graph Edges](21417-cave-tunnel-generation-via-graph-edges.md) by relying on local density rules rather than global pathfinding constraints [G].

## How it works
**Inputs:**
- `width`: Integer, width of the map grid in cells [S3, unofficial].
- `height`: Integer, height of the map grid in cells [S3, unofficial].
- `randomFillPercent`: Integer between 0 and 100, controlling the initial density of walls [S1, S3, unofficial].
- `smoothingPasses`: Integer, number of smoothing iterations [S1, unofficial]. Sources fix this at 5 [S2, S3, unofficial].
- `borderSize`: Integer, thickness of the wall border [S1, unofficial]. Sources fix this at 5 [S1, unofficial].
- `useRandomSeed`: Boolean, whether to use a time-based seed [S3, unofficial].

**Outputs:**
- `borderedMap`: 2D array of size `(width + borderSize*2) x (height + borderSize*2)` containing the final cave map, where 1 represents a wall and 0 represents empty space [S1, unofficial].

**Data Structures:**
- `map`: 2D integer array of size `width x height`. Values are 0 (empty) or 1 (wall) [S2, unofficial].
- `pseudoRandom`: Pseudo-random number generator instance [S3, unofficial].

**Steps:**

1. **Initialize Map:** Create `map` of size `width x height` [S1, S2, unofficial].
2. **Random Fill:**
   - If `useRandomSeed` is true, set `seed = Time.time.ToString()` and initialize `pseudoRandom` with `seed.GetHashCode()` [S3, unofficial].
   - Iterate `x` from 0 to `width-1` and `y` from 0 to `height-1` [S2, S3, unofficial].
   - If `x==0` or `x==width-1` or `y==0` or `y==height-1`, set `map[x,y] = 1` (border walls) [S1, S3, unofficial].
   - Else, if `pseudoRandom.Next(0, 100) < randomFillPercent`, set `map[x,y] = 1`, else `0` [S1, S3, unofficial].
3. **Smooth Map:** Repeat `smoothingPasses` times (fixed at 5) [S2, S3, unofficial]:
   - Create a temporary copy of `map` to ensure simultaneous updates (required for correctness in cellular automata; sources describe iterating and setting values, but simultaneous update is standard [G]).
   - Iterate `x` from 0 to `width-1` and `y` from 0 to `height-1` [S2, S3, unofficial].
   - Calculate `neighborWallCount` using `GetSurroundingWallCount(x, y)` [S2, S3, unofficial].
   - If `neighborWallCount > 4`, set `map[x,y] = 1` [S2, S3, unofficial].
   - Else if `neighborWallCount < 4`, set `map[x,y] = 0` [S2, S3, unofficial].
   - If `neighborWallCount == 4`, leave `map[x,y]` unchanged (stable equilibrium) [S2, S3, unofficial].
4. **Create Bordered Map:**
   - Create `borderedMap` of size `(width + borderSize*2) x (height + borderSize*2)` [S1, unofficial].
   - Initialize all cells in `borderedMap` to 1 (wall) [S1, unofficial].
   - Iterate `x` from `borderSize` to `width + borderSize - 1` and `y` from `borderSize` to `height + borderSize - 1` [S1, unofficial].
   - Set `borderedMap[x,y] = map[x - borderSize, y - borderSize]` [S1, unofficial].

**Helper Function: GetSurroundingWallCount(gridX, gridY)**
- Initialize `wallCount = 0` [S2, S3, unofficial].
- Iterate `neighborX` from `gridX-1` to `gridX+1` and `neighborY` from `gridY-1` to `gridY+1` [S2, S3, unofficial].
- If `neighborX == gridX` and `neighborY == gridY`, continue (skip self) [S3, unofficial].
- If `0 <= neighborX < width` and `0 <= neighborY < height`:
  - Add `map[neighborX, neighborY]` to `wallCount` [S2, S3, unofficial].
- Else (out of bounds):
  - Increment `wallCount` by 1 (treat out-of-bounds as walls) [S2, S3, unofficial].
- Return `wallCount` [S2, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def generate_cave(width, height, random_fill_percent, smoothing_passes=5, border_size=5, use_random_seed=False):
    # Step 1 & 2: Initialize and Random Fill
    map_grid = [[0 for _ in range(height)] for _ in range(width)]
    
    if use_random_seed:
        import time
        seed = str(time.time())
        pseudo_random = random.Random(seed)
    else:
        pseudo_random = random.Random()
        
    for x in range(width):
        for y in range(height):
            if x == 0 or x == width - 1 or y == 0 or y == height - 1:
                map_grid[x][y] = 1
            else:
                if pseudo_random.randint(0, 99) < random_fill_percent:
                    map_grid[x][y] = 1
                else:
                    map_grid[x][y] = 0
                    
    # Step 3: Smooth Map
    for _ in range(smoothing_passes):
        new_map_grid = [[0 for _ in range(height)] for _ in range(width)]
        for x in range(width):
            for y in range(height):
                neighbor_wall_count = get_surrounding_wall_count(map_grid, x, y, width, height)
                if neighbor_wall_count > 4:
                    new_map_grid[x][y] = 1
                elif neighbor_wall_count < 4:
                    new_map_grid[x][y] = 0
                else:
                    new_map_grid[x][y] = map_grid[x][y]
        map_grid = new_map_grid
        
    # Step 4: Create Bordered Map
    bordered_width = width + border_size * 2
    bordered_height = height + border_size * 2
    bordered_map = [[1 for _ in range(bordered_height)] for _ in range(bordered_width)]
    
    for x in range(border_size, width + border_size):
        for y in range(border_size, height + border_size):
            bordered_map[x][y] = map_grid[x - border_size][y - border_size]
            
    return bordered_map

def get_surrounding_wall_count(map_grid, grid_x, grid_y, width, height):
    wall_count = 0
    for neighbor_x in range(grid_x - 1, grid_x + 2):
        for neighbor_y in range(grid_y - 1, grid_y + 2):
            if neighbor_x == grid_x and neighbor_y == grid_y:
                continue
            if 0 <= neighbor_x < width and 0 <= neighbor_y < height:
                wall_count += map_grid[neighbor_x][neighbor_y]
            else:
                wall_count += 1
    return wall_count
```

**Parameters:**
- `randomFillPercent`: 0-100. Typical values not specified in sources [S1, S3, unofficial].
- `smoothingPasses`: Fixed at 5 in all cited sources [S2, S3, unofficial].
- `borderSize`: Fixed at 5 in cited sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Out-of-bounds neighbors are counted as walls. This ensures the map remains enclosed and prevents smoothing from eroding the boundary [S2, S3, unofficial].
- **Threshold Stability:** The threshold is 4. Cells with exactly 4 wall neighbors remain unchanged, creating a stable equilibrium [S2, S3, unofficial].
- **Precision:** Uses integer arithmetic for neighbor counts and random comparisons [S2, S3, unofficial].

## Subtopics

### Cave Tunnel Generation via Graph Edges
- **What it is:** A method that generates cave tunnels by connecting points using graph edges, ensuring connectivity and avoiding overlaps [G].
- **Difference:** Uses global pathfinding and graph theory rather than local cellular automata rules [G].
- **When to choose:** When guaranteed connectivity and specific tunnel shapes are required [G].
- **Link:** Cave Tunnel Generation via Graph Edges

## Operating characteristics
- **Time Complexity:** $O(W \cdot H \cdot S)$, where $W$ is width, $H$ is height, and $S$ is the number of smoothing passes [G]. Each pass iterates over all cells and checks 8 neighbors [G].
- **Memory Complexity:** $O(W \cdot H)$ for the map grid, plus $O((W+2B) \cdot (H+2B))$ for the bordered map, where $B$ is border size [G].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Performance scales linearly with map size and smoothing passes [G].
- **Strengths:** Simple to implement, produces organic-looking caves, fast for small to medium maps [G].
- **Limitations:** No guarantee of connectivity or specific room structures, can produce isolated pockets if `randomFillPercent` is too low or high [G].
- **When to use:** For general-purpose cave generation where organic appearance is prioritized over strict connectivity [G].
- **When not:** When guaranteed connectivity or specific room layouts are required [G].

## Background
The specific implementation details (border size, smoothing iterations) are derived from the cited GitHub repositories [S1, S2, S3, unofficial].

## Sources
[S1] Datedsandwich/procedural-cave-generation, https://github.com/Datedsandwich/procedural-cave-generation, fetched 2026-11-04 (unofficial)
[S2] tylerc515/Procedural-Cave-Generation, https://github.com/tylerc515/Procedural-Cave-Generation, fetched 2026-11-04 (unofficial)
[S3] Tkidder132/Procedural-Caves, https://github.com/Tkidder132/Procedural-Caves, fetched 2026-11-04 (unofficial)

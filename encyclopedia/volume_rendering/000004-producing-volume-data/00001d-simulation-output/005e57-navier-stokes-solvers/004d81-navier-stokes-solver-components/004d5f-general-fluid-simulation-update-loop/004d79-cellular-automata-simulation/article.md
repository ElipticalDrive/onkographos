# Cellular Automata Simulation
Also called: Elementary Cellular Automata, Rule 110, Rule 90, Voxel-based Cellular Automata

## Overview
Cellular automata simulation generates volume data by evolving discrete grid states through local interaction rules, producing emergent patterns such as fluid flow or geological structures [S1, unofficial]. Unlike physics-based Navier-Stokes solvers, this method relies on deterministic or pseudo-random state transitions rather than differential equations, making it computationally lightweight and suitable for real-time procedural generation [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D voxel grid representing the current state (e.g., air, water, lava, sand, stone) and a simulation time step $t$ [S1, unofficial].
- Output: A 3D voxel grid representing the state at time step $t+1$ [S1, unofficial].

**Data Structures:**
- `current_grid` and `next_grid`: 3D arrays used for double-buffering to prevent race conditions during parallel GPU updates [S1, unofficial].
- `persistent_direction`: A 3D buffer storing the horizontal movement direction for water and lava voxels [S1, unofficial].

**Steps:**
1. **Initialize Buffers:** Copy `current_grid` to `next_grid` to preserve unchanged cells and prevent race conditions during parallel updates [S1, unofficial].
2. **Process Water:** For each water voxel, check the voxel directly underneath; if air, move the water voxel there [S1, unofficial]. If obstructed, compute a pseudo-random direction using a hash of the position and frame number [S1, unofficial]. Move the voxel in that axis-aligned direction if the target voxel is not solid [S1, unofficial]. Store the first successful horizontal direction in `persistent_direction` and continue moving in it until a wall is hit, then randomly select a new direction [S1, unofficial]. Apply a small probability to change direction sideways for natural appearance [S1, unofficial].
3. **Process Lava:** Apply the same movement logic as water [S1, unofficial]. In a second pass, check the von Neumann neighborhood (up, down, left, right) of each lava voxel for water [S1, unofficial]. If found, convert the lava voxel to stone [S1, unofficial].
4. **Process Sand:** For each sand voxel, check the voxel directly underneath; if air, move down directly [S1, unofficial]. If obstructed by a liquid, push the liquid up to the voxel above if empty, then move the sand down [S1, unofficial]. If obstructed by a solid, fall down diagonally [S1, unofficial].
5. **Swap Buffers:** Assign `next_grid` to `current_grid` for the next iteration [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

# Constants
AIR = 0
WATER = 1
LAVA = 2
SAND = 3
STONE = 4
SOLID = 5

def hash_direction(x, y, z, t):
    # Deterministic pseudo-random direction: 1 or -1
    val = (x * 73 + y * 137 + z * 211 + t * 31) % 100
    return 1 if val < 50 else -1

def update_cellular_automata(current_grid, next_grid, persistent_direction, t, p_change, grid_dims):
    depth, width, height = grid_dims
    # Initialize next_grid as a copy of current_grid
    for z in range(height):
        for y in range(width):
            for x in range(depth):
                next_grid[x][y][z] = current_grid[x][y][z]

    # Pass 1: Movement
    for z in range(height):
        for y in range(width):
            for x in range(depth):
                voxel = current_grid[x][y][z]

                if voxel == WATER:
                    # Gravity: check underneath
                    if y > 0 and current_grid[x][y-1][z] == AIR:
                        next_grid[x][y-1][z] = WATER
                        next_grid[x][y][z] = AIR
                        continue

                    # Sideways movement with persistence
                    dir = persistent_direction[x][y][z]
                    if dir == 0:
                        dir = hash_direction(x, y, z, t)
                        persistent_direction[x][y][z] = dir

                    target_x = x + dir
                    if 0 <= target_x < depth and current_grid[target_x][y][z] not in [WATER, LAVA, SAND, STONE, SOLID]:
                        next_grid[target_x][y][z] = WATER
                        next_grid[x][y][z] = AIR
                        # Small probability to change direction for natural look
                        if random.random() < p_change:
                            persistent_direction[x][y][z] = -dir
                    else:
                        # Hit wall or obstacle, reset direction for next frame
                        persistent_direction[x][y][z] = 0

                elif voxel == LAVA:
                    # Same movement logic as water
                    dir = persistent_direction[x][y][z]
                    if dir == 0:
                        dir = hash_direction(x, y, z, t)
                        persistent_direction[x][y][z] = dir

                    target_x = x + dir
                    if 0 <= target_x < depth and current_grid[target_x][y][z] not in [WATER, LAVA, SAND, STONE, SOLID]:
                        next_grid[target_x][y][z] = LAVA
                        next_grid[x][y][z] = AIR
                        if random.random() < p_change:
                            persistent_direction[x][y][z] = -dir
                    else:
                        persistent_direction[x][y][z] = 0

                elif voxel == SAND:
                    # Fall down directly
                    if y > 0 and current_grid[x][y-1][z] == AIR:
                        next_grid[x][y-1][z] = SAND
                        next_grid[x][y][z] = AIR
                    # Push up liquids it falls onto
                    elif y > 0 and current_grid[x][y-1][z] in [WATER, LAVA]:
                        if y + 1 < width and current_grid[x][y+1][z] == AIR:
                            next_grid[x][y+1][z] = current_grid[x][y-1][z]
                            next_grid[x][y][z] = SAND
                            next_grid[x][y-1][z] = AIR
                    else:
                        # Fall diagonally if obstructed
                        if y > 0:
                            if x > 0 and current_grid[x-1][y-1][z] == AIR:
                                next_grid[x-1][y-1][z] = SAND
                                next_grid[x][y][z] = AIR
                            elif x + 1 < depth and current_grid[x+1][y-1][z] == AIR:
                                next_grid[x+1][y-1][z] = SAND
                                next_grid[x][y][z] = AIR

    # Pass 2: Lava Reaction
    for z in range(height):
        for y in range(width):
            for x in range(depth):
                if current_grid[x][y][z] == LAVA:
                    neighbors = [(x+1, y, z), (x-1, y, z), (x, y+1, z), (x, y-1, z)]
                    for nx, ny, nz in neighbors:
                        if 0 <= nx < depth and 0 <= ny < width and 0 <= nz < height:
                            if current_grid[nx][ny][nz] == WATER:
                                next_grid[x][y][z] = STONE
                                break
```

**Parameters:**
- $p_{change}$: Probability of changing horizontal direction for water. Value not given in the sources [G: typical value 0.01-0.1].
- Hash function: Any deterministic hash mapping position and time to a binary direction [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Concurrency:** Writing to neighboring voxels simultaneously on the GPU causes race conditions. Using double-buffered textures (current/next) is required for correctness [S1, unofficial].
- **Solid Obstacles:** Movement rules must check for non-air, non-liquid solids to prevent voxels from passing through walls [S1, unofficial].
- **Sand Stacking:** Sand logic must handle diagonal falling to create natural pyramid shapes rather than flat piles [S1, unofficial].

## Subtopics

### Conway's Game of Life
An archetypal 2D cellular automaton where each cell’s next state depends on its eight neighbors according to four rules [S2, unofficial]. It is set apart by its binary state and discrete topological neighborhood [S2, unofficial]. Choose it for procedural art and music synchronization, where stable patterns and gliders are treated as triggers [S2, unofficial]. Pre-compute a timeline of cell births aligned with BPM markers to drive particle emission or color shifts [S2, unofficial]. It runs efficiently on the GPU via double-buffered textures in GLSL [S2, unofficial].

### Elementary Cellular Automata (Rule 110, Rule 90)
One-dimensional cellular automata that generate complex patterns from a single seed row [S2, unofficial]. Choose them for generating 1D history volumes that can be extruded into 3D [S2, unofficial]. They are computed using bitwise operations from a single seed row, keeping executable size minimal for 64k intros [S2, unofficial].

### 3D Sandpile Model
A 3D discrete dynamical system where cells accumulate value and topple when exceeding a threshold, distributing value to neighbors [S3, unofficial]. Choose it for simulating granular flow and self-organized criticality [S3, unofficial]. If $n > 5$, set $n = n - 6$ [S3, unofficial]. Check 6 neighbors (up, down, left, right, forward, back); if neighbor.$n > 5$, increment current $n$ by 1 [S3, unofficial]. If the cell is at the center (row=9, col=11, lev=8), increment $n$ by 1 [S3, unofficial]. Topple threshold is 5 [S3, unofficial]. Value colors map $n$ values to an array of 12 RGB tuples, e.g., [0,0,0], [0.267,0.005,0.329], ..., [1.0,0.0,0.8] [S3, unofficial]. Cell state layout is `{ n: number, color: [r,g,b] }` [S3, unofficial].

### 3D Game of Life
A 3D cellular automaton where cells are either alive or dead, updated based on neighbor counts in a 3x3x3 neighborhood [S3, unofficial]. Choose it for cyclic pattern formation in 3D grids [S3, unofficial]. Count living neighbors by iterating `nrow` in `[row-1, row, row+1]`, `ncol` in `[col-1, col, col+1]`, `nlev` in `[lev-1, lev, lev+1]`, skipping out-of-bounds, and incrementing `n_living_neighbors` if `grid[idx].alive` [S3, unofficial]. Update rule: `alive_new = (n_living_neighbors < 4) and ((is_alive and n_living_neighbors > 1) or n_living_neighbors > 2)` [S3, unofficial]. Initial alive probability is 0.01 [S3, unofficial]. Cell state layout is `{ alive: boolean, color: [r,g,b] }` [S3, unofficial]. Neighbor counting includes the cell itself, so the rule implicitly handles this by requiring >1 or >2 neighbors [S3, unofficial].

### 3D Rock-Paper-Scissors Automaton
A 3D cyclic cellular automaton with 3 states (1, 2, 3) that convert based on neighbor counts [S3, unofficial]. Choose it for simulating cyclic competition and pattern formation in 3D [S3, unofficial]. Initialize counts: `count_1=0, count_2=0, count_3=0` [S3, unofficial]. Iterate 3D neighbors with toroidal wrapping: `nrow = (nrow + num_rows) % num_rows`, `ncol = (ncol + num_cols) % num_cols`, `nlev = (nlev + num_levs) % num_levs` [S3, unofficial]. Update state: if `old_state==1` and `count_2 > THRESHOLD`, `new_state=2`; if `old_state==2` and `count_3 > THRESHOLD`, `new_state=3`; if `old_state==3` and `count_1 > THRESHOLD`, `new_state=1` [S3, unofficial]. States are 1, 2, 3 with colors 1=[1,0,0], 2=[0,1,0], 3=[0,0,1] [S3, unofficial]. THRESHOLD is 8 [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Elementary CAs update 512×512 grids at 200 fps on CPU (Processing 4.3) and 4K resolution on GPUs [S2, unofficial].
- **Strengths:** Minimal code size for 64k intros, emergent complexity from simple rules [S1, S2, unofficial].
- **Limitations:** Discrete grid alignment limits smoothness, lacks physical accuracy of Navier-Stokes solvers [S1, S2, unofficial].
- **When to use:** Procedural art and demoscene productions [S1, S2, unofficial].
- **When not to use:** Not given in the sources.

## Background
Cellular automata were popularized by John Conway’s Game of Life in 1970 [S2, unofficial]. Elementary cellular automata, particularly Rule 110 and Rule 90, have been used in creative coding and the demoscene for generating procedural graphics [S2, unofficial]. The technique is favored in size-constrained environments like 64k intros due to its minimal computational requirements and bitwise optimization potential [S2, unofficial]. It is often compared to L-systems and reaction-diffusion systems in procedural art contexts [S2, unofficial].

## Sources
[S1] Ray-Marched Voxel Simulation - Joris Rijsdijk, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)
[S2] Procedural Graphics: Noise, Fractals and Mathematical Art, https://www.mattcurrent.org/procedural-graphics-guide/, fetched 2026-10-27 (unofficial)
[S3] JeremyIV/volumetric-display, https://github.com/JeremyIV/volumetric-display, fetched 2026-10-26 (unofficial)

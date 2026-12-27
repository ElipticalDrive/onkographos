# 3D Diamond-Square Terrain Generation

Also called: 3D Diamond-Square, Modified Diamond Square

## Overview
3D Diamond-Square is a procedural generation method that produces a 3-dimensional map of a fractal surface using voxels, allowing for the generation of relief structures such as caves, canyons, and quarries that cannot be generated using a regular 2D elevation map [S1]. Unlike its 2D predecessor, which generates heightmaps, this method fills a volumetric grid, enabling complex internal geometry [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A cubic 3D grid of dimensions $(2^n + 1) \times (2^n + 1) \times (2^n + 1)$ for some integer $n \ge 1$. A boolean data type is used for storage [S1].
*   **Output:** A fully populated 3D boolean array where `true` represents solid voxel space and `false` represents empty space [S1].

**Data Structures:**
*   `Grid[x][y][z]`: A 3D array of booleans representing the voxel field [S1].
*   The algorithm operates on "cubes" defined by their corner vertices, recursively subdividing the grid [S1].

**Parameters:**
*   $n$: The recursion depth or subdivision level. The grid size is $N = 2^n + 1$ [S1].
*   $R$: A random value added during updates. It decreases as the height limit is approached, tending to zero after the height limit [S1]. [G] The exact decay function is not specified in the sources; a standard implementation halves the random scale each iteration.

**Steps:**
The algorithm proceeds through recursive subdivision [S1]. In each level of recursion, the grid is divided into 8 sub-cubes [S1]. For each sub-cube, three steps are performed in order: Center, Diamond, and Square [S1]. This process repeats until all points in the 3D grid are assigned values [S1].

1.  **Initialization:**
    *   Assign the value `true` to the eight corner points of the 3D array (indices $(0,0,0), (0,0,N), (0,N,0), (0,N,N), (N,0,0), (N,0,N), (N,N,0), (N,N,N)$) [S1].
    *   Assign the value `false` to the top surface points and `true` to the lower surface points [S1]. [G] Standard interpretation suggests the "bottom" of the world is solid (`true`) and the "top" is air (`false`), creating a base terrain.

2.  **Recursive Subdivision Loop:**
    *   Let the current grid size be $S$. Initially $S = N$.
    *   While $S > 1$:
        *   Calculate the step size (half the current cube side): $step = S / 2$ [S1].
        *   Iterate through all cubes in the current grid resolution [S1]. A cube is defined by its minimum corner $(x, y, z)$ where $x, y, z \in \{0, step, 2 \cdot step, \dots, N - step\}$ [S1].
        *   For each cube, perform the following three steps:

        **Step A: Center Step**
        *   Identify the median point (center) of the cube: $C = (x + step, y + step, z + step)$ [S1].
        *   Identify the eight angular (corner) points of the cube: $V_{000}$ to $V_{111}$ [S1].
        *   Calculate the average of the eight corners:
            $$ V_{avg} = \frac{1}{8} \sum_{i=0}^{7} V_i $$
        *   Set the center value:
            $$ V_C = V_{avg} + R $$
            where $R$ is a random value [S1].

        **Step B: Diamond Step**
        *   Identify the reference points (midpoints of the cube faces/edges relative to the center) [S1].
        *   The source specifies these are points where the average of five points is set: four corner points of the specific face/edge and the center point [S1].
        *   This corresponds to the 6 face centers of the cube [S1].
        *   For each of the 6 faces:
            *   Identify the 4 corner points of that face [S1].
            *   Calculate average:
                $$ V_{avg} = \frac{1}{5} \left( \sum_{j=1}^{4} V_{face\_corners, j} + V_C \right) $$
            *   Set the face center value:
                $$ V_{face\_center} = V_{avg} + R $$
                [S1].

        **Step C: Square Step**
        *   Identify the vertices (sub-cube corners) [S1].
        *   Set their values to the arithmetic average of corner points plus a random value [S1].
        *   The source explicitly says "average of corner points" [S1]. Following the 2D analogy and the source's literal wording, we average the 2 original corner points of the edge [S1]. [G] Standard 3D extensions often use the 4 surrounding face centers, but we stick to the source's "corner points" phrasing for the edge midpoints.
        *   For each of the 12 edges:
            *   Identify the 2 original corners of the edge [S1].
            *   Calculate average:
                $$ V_{avg} = \frac{1}{2} (V_{corner1} + V_{corner2}) $$
                [S1].
            *   Set the edge midpoint value:
                $$ V_{edge} = V_{avg} + R $$
                [S1].

        **Random Value $R$:**
        *   $R$ is a random value. It decreases as the height limit is approached, tending to zero after the height limit [S1]. [G] Typical implementation halves the random scale each iteration.

3.  **Recursion:**
    *   The steps are called sequentially and recursively until all array values are found [S1]. The source mentions calling the steps eight times, which refers to the 8 sub-cubes processed per level or a fixed depth, but the robust condition is until all points are set [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def generate_3d_diamond_square(size_n):
    """
    Generates a 3D boolean grid using the Modified Diamond-Square algorithm.
    size_n: The exponent n, grid size is (2^n + 1).
    """
    N = (1 << size_n) + 1
    grid = [[[False] * N for _ in range(N)] for _ in range(N)]
    
    # Initialization
    # Set 8 corners to True
    corners = [
        (0, 0, 0), (0, 0, N-1), (0, N-1, 0), (0, N-1, N-1),
        (N-1, 0, 0), (N-1, 0, N-1), (N-1, N-1, 0), (N-1, N-1, N-1)
    ]
    for x, y, z in corners:
        grid[x][y][z] = True
        
    # Set top surface to False, lower surface to True
    for x in range(N):
        for y in range(N):
            grid[x][y][0] = True   # Lower surface
            grid[x][y][N-1] = False # Top surface
            
    # Random value scale
    # [G] The source does not specify the initial random scale or decay function.
    # A standard implementation uses a scale that halves each iteration.
    random_scale = 0.5 
    
    step = N - 1
    
    while step > 1:
        half = step // 2
        
        # Iterate over all cubes in the current grid resolution
        for x in range(0, N - step, step):
            for y in range(0, N - step, step):
                for z in range(0, N - step, step):
                    
                    # Get the 8 corners of the current cube
                    c = [
                        grid[x][y][z], grid[x+step][y][z], grid[x][y+step][z], grid[x][y][z+step],
                        grid[x+step][y+step][z], grid[x+step][y][z+step], grid[x][y+step][z+step], grid[x+step][y+step][z+step]
                    ]
                    
                    # Step 1: Center
                    cx, cy, cz = x + half, y + half, z + half
                    grid[cx][cy][cz] = sum(c) / 8.0 + random.uniform(-random_scale, random_scale)
                    
                    # Step 2: Diamond (Face Centers)
                    # Bottom (z)
                    grid[x+half][y+half][z] = (c[0]+c[1]+c[2]+c[4] + grid[cx][cy][cz]) / 5.0 + random.uniform(-random_scale, random_scale)
                    # Top (z+step)
                    grid[x+half][y+half][z+step] = (c[3]+c[5]+c[6]+c[7] + grid[cx][cy][cz]) / 5.0 + random.uniform(-random_scale, random_scale)
                    # Front (y)
                    grid[x+half][y][z+half] = (c[0]+c[1]+c[3]+c[5] + grid[cx][cy][cz]) / 5.0 + random.uniform(-random_scale, random_scale)
                    # Back (y+step)
                    grid[x+half][y+step][z+half] = (c[2]+c[4]+c[6]+c[7] + grid[cx][cy][cz]) / 5.0 + random.uniform(-random_scale, random_scale)
                    # Left (x)
                    grid[x][y+half][z+half] = (c[0]+c[2]+c[3]+c[6] + grid[cx][cy][cz]) / 5.0 + random.uniform(-random_scale, random_scale)
                    # Right (x+step)
                    grid[x+step][y+half][z+half] = (c[1]+c[4]+c[5]+c[7] + grid[cx][cy][cz]) / 5.0 + random.uniform(-random_scale, random_scale)
                    
                    # Step 3: Square (Edge Midpoints)
                    # Bottom edges
                    grid[x+half][y][z] = (c[0]+c[1]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x+half][y+step][z] = (c[2]+c[4]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x][y+half][z] = (c[0]+c[2]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x+step][y+half][z] = (c[1]+c[4]) / 2.0 + random.uniform(-random_scale, random_scale)
                    # Top edges
                    grid[x+half][y][z+step] = (c[3]+c[5]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x+half][y+step][z+step] = (c[6]+c[7]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x][y+half][z+step] = (c[3]+c[6]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x+step][y+half][z+step] = (c[5]+c[7]) / 2.0 + random.uniform(-random_scale, random_scale)
                    # Vertical edges
                    grid[x+half][y][z+half] = (c[0]+c[3]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x+half][y+step][z+half] = (c[2]+c[5]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x][y+half][z+half] = (c[0]+c[3]) / 2.0 + random.uniform(-random_scale, random_scale)
                    grid[x+step][y+half][z+half] = (c[1]+c[5]) / 2.0 + random.uniform(-random_scale, random_scale)
                    
        # Decrease random scale
        random_scale /= 2.0
        step = half
        
    return grid
```

## Operating characteristics
*   **Time Complexity:** The algorithm requires approximately $n^3 - n^2$ more actions than the original 2D diamond-square algorithm due to operating in 3D space [S1].
*   **Memory Usage:** The algorithm uses a boolean data type but consumes a lot of RAM to process the 3D grid [S1].
*   **Strengths:** Generates complex 3D relief structures (caves, canyons, quarries) that 2D heightmaps cannot produce [S1].
*   **Limitations:**
    *   **Flying Structures:** The algorithm tends to create disconnected "flying" structures that must be removed using a separate auxiliary algorithm/script [S1].
    *   **Control:** Less control than the original algorithm, which had a single random factor multiplier. The modified algorithm's randomness can lead to unrealistic structures [S1].
    *   **Speed:** Slower than 2D variants due to the cubic increase in operations [S1].

## Background
The Modified Diamond-Square algorithm was presented by V.O. Pozdeev and colleagues in 2019 [S1]. It is an extension of the original Diamond-Square algorithm (2D) to 3D space, specifically designed for procedural generation in game systems and multimedia applications [S1]. It was implemented in the Unity environment for building game levels and constructing 3D maps of fractal surfaces [S1].

## Sources
[S1] Algorithmic modifications in procedural generation systems, https://doi.org/10.15407/csc.2019.03.052, fetched 2026-10-26

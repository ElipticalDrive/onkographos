# Voxel Generation: Sphere, Cube, Branch, Tree

Also called: SVO voxelization primitives, procedural voxel generation

## Overview
This method provides procedural voxelization routines to populate a sparse voxel octree (SVO) data structure with occupancy and color data [S1, unofficial]. It generates spherical, cubical, and hierarchical branching/tree structures directly into a voxel grid using a direct bit-setting rasterizer [S1, unofficial]. The grid layout matches the SVO tree memory layout described in [Sparse Voxel Tree Data Layout](21134-sparse-voxel-tree-data-layout.md) [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Input**: Voxel grid arrays `voxel` (occupancy), `voxel_col1`, and `voxel_col2` (color), along with grid dimensions `vx8` (width in 8-voxel blocks), `vx8vy` (height in 8-voxel blocks), `width`, `height`, and `depth` [S1, unofficial].
*   **Input**: Geometric parameters (positions, radii, bounds, recursion depth, iteration indices) [S1, unofficial].
*   **Output**: Modified `voxel`, `voxel_col1`, and `voxel_col2` arrays reflecting the generated shape [S1, unofficial].

### Data Structures
The voxel grid is stored in a linear array [S1, unofficial]. The offset for a voxel at integer coordinates $(x, y, z)$ is calculated as:
$$ \text{ofs} = \lfloor x/8 \rfloor + y \cdot \text{vx8} + z \cdot \text{vx8vy} $$
The occupancy bit within the byte at `ofs` is determined by:
$$ \text{bit} = 1 \ll (x \pmod 8) $$
Color bits are packed into `voxel_col1` and `voxel_col2` using the same bit index [S1, unofficial].

### Algorithms

#### 1. Sphere Generation
Generates a solid sphere of radius $r$ centered at `pos` [S1, unofficial].

**Steps:**
1. Iterate $x$ from $\lfloor \text{pos}.x - r \rfloor$ to $\lceil \text{pos}.x + r \rceil$ [S1, unofficial].
2. Iterate $y$ from $\lfloor \text{pos}.y - r \rfloor$ to $\lceil \text{pos}.y + r \rceil$ [S1, unofficial].
3. Iterate $z$ from $\lfloor \text{pos}.z - r \rfloor$ to $\lceil \text{pos}.z + r \rceil$ [S1, unofficial].
4. Compute squared distance: $a = (\text{pos}.x - x)^2 + (\text{pos}.y - y)^2 + (\text{pos}.z - z)^2$ [S1, unofficial].
5. If $a \le r^2$:
    * Calculate `ofs` and `bit` [S1, unofficial].
    * Set occupancy: `voxel[ofs] |= bit` [S1, unofficial].
    * **Mode 0 (Color)**: Update color arrays using `bit = x & 7` [S1, unofficial].
        * `voxel_col1[ofs] |= (color & 1) << bit` [S1, unofficial].
        * `voxel_col2[ofs] |= (color >> 1) << bit` [S1, unofficial].
    * **Mode 1 (Clear)**: Clear the occupancy bit: `voxel[ofs] &= ~bit` [S1, unofficial].

#### 2. Cube Generation
Generates a solid axis-aligned cube defined by two corner points `pos1` and `pos2` [S1, unofficial].

**Steps:**
1. Iterate $x$ from $\min(\text{pos1}.x, \text{pos2}.x)$ to $\max(\text{pos1}.x, \text{pos2}.x)$ [S1, unofficial].
2. Iterate $y$ from $\min(\text{pos1}.y, \text{pos2}.y)$ to $\max(\text{pos1}.y, \text{pos2}.y)$ [S1, unofficial].
3. Iterate $z$ from $\min(\text{pos1}.z, \text{pos2}.z)$ to $\max(\text{pos1}.z, \text{pos2}.z)$ [S1, unofficial].
4. Clamp $x, y, z$ to the valid grid dimensions $[0, \text{width}-1] \times [0, \text{height}-1] \times [0, \text{depth}-1]$ [S1, unofficial].
5. Calculate `ofs` and `bit` [S1, unofficial].
6. Set occupancy: `voxel[ofs] |= bit` [S1, unofficial].

#### 3. Branch Generation
Generates a recursive branching structure between two points `a` and `b` [S1, unofficial].

**Parameters**: `a` (start point), `b` (end point), `thicknessA` (thickness at a), `thicknessM` (thickness at midpoint), `iA` (iteration index at a), `iM` (iteration index at midpoint), `thicknessB` (thickness at b), `iB` (iteration index at b).

**Steps:**
1. Compute midpoint: $\text{middle} = \frac{a+b}{2} + \text{rnd} \cdot \text{length} \cdot 0.1$ [S1, unofficial]. (`length` is $|b-a|$, `rnd` is a random direction) [S1, unofficial].
2. Call `sphere(middle, thicknessM)` [S1, unofficial].
3. Compute offset vector `add` using sine/cosine of `iM` and `thicknessM` [S1, unofficial].
4. Call `sphere(middle + add, thicknessM / 3)` with color 3 [S1, unofficial].
5. Recursively call `branch(a, middle, thicknessA, thicknessM, iA, iM)` [S1, unofficial].
6. Recursively call `branch(middle, b, thicknessM, thicknessB, iM, iB)` [S1, unofficial].

#### 4. Tree Generation
Generates a fractal tree structure starting from `root1` to `root2` [S1, unofficial].

**Parameters**: `root1` (current base), `root2` (target end), `thickness` (current thickness), `iteration` (current depth).

**Steps:**
1. **Base Case**: If `iteration > 5` or `thickness < 2`, call `sphere(root1, thickness)` with color 2 and return [S1, unofficial].
2. Increment `iteration` [S1, unofficial].
3. Call `branch(root1, root2, thickness, thickness * 0.4f)` [S1, unofficial].
4. Compute delta: $\delta = \text{root2} - \text{root1}$ [S1, unofficial].
5. Compute length: $L = |\delta| \cdot 0.5$ [S1, unofficial].
6. Loop 4 times:
    * Generate random direction `rnd` [S1, unofficial].
    * Adjust vertical component: $\text{rnd}.y += 0.6 \cdot \text{iteration} - 0.5$ [S1, unofficial].
    * Scale `rnd` to length $L$ [S1, unofficial].
    * Compute branch vector: $\text{branch} = \delta \cdot 0.6 + \text{rnd}$ [S1, unofficial].
    * Recursively call `tree(root2, root2 + branch, thickness * 0.4f)` [S1, unofficial].
7. Decrement `iteration` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

# Global grid state (as implied by the source)
voxel = []
voxel_col1 = []
voxel_col2 = []
vx8 = 0  # Width in 8-voxel blocks
vx8vy = 0 # Height in 8-voxel blocks
width = 0
height = 0
depth = 0

def sphere(pos, radius, color=0, mode=0):
    x_min = int(pos[0] - radius)
    x_max = int(pos[0] + radius)
    y_min = int(pos[1] - radius)
    y_max = int(pos[1] + radius)
    z_min = int(pos[2] - radius)
    z_max = int(pos[2] + radius)
    r_sq = radius * radius
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            for z in range(z_min, z_max + 1):
                dx = pos[0] - x
                dy = pos[1] - y
                dz = pos[2] - z
                if dx*dx + dy*dy + dz*dz <= r_sq:
                    ofs = (x // 8) + y * vx8 + z * vx8vy
                    bit = 1 << (x & 7)
                    if mode == 1:
                        voxel[ofs] &= ~bit
                    else:
                        voxel[ofs] |= bit
                        voxel_col1[ofs] |= (color & 1) << (x & 7)
                        voxel_col2[ofs] |= (color >> 1) << (x & 7)

def cube(pos1, pos2):
    x_min = max(0, min(pos1[0], pos2[0]))
    x_max = min(width - 1, max(pos1[0], pos2[0]))
    y_min = max(0, min(pos1[1], pos2[1]))
    y_max = min(height - 1, max(pos1[1], pos2[1]))
    z_min = max(0, min(pos1[2], pos2[2]))
    z_max = min(depth - 1, max(pos1[2], pos2[2]))
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            for z in range(z_min, z_max + 1):
                ofs = (x // 8) + y * vx8 + z * vx8vy
                bit = 1 << (x & 7)
                voxel[ofs] |= bit

def branch(a, b, thickness_a, thickness_m, i_a, i_m, thickness_b, i_b):
    length = math.sqrt((b[0]-a[0])**2 + (b[1]-a[1])**2 + (b[2]-a[2])**2)
    rnd = normalize(random_vector())
    middle = ((a[0]+b[0])/2 + rnd[0]*length*0.1,
              (a[1]+b[1])/2 + rnd[1]*length*0.1,
              (a[2]+b[2])/2 + rnd[2]*length*0.1)
    sphere(middle, thickness_m)
    add = (math.cos(i_m) * thickness_m, math.sin(i_m) * thickness_m, 0)
    sphere((middle[0]+add[0], middle[1]+add[1], middle[2]+add[2]), thickness_m / 3, color=3)
    branch(a, middle, thickness_a, thickness_m, i_a, i_m, thickness_m, i_m)
    branch(middle, b, thickness_m, thickness_b, i_m, i_b)

def tree(root1, root2, thickness, iteration):
    if iteration > 5 or thickness < 2:
        sphere(root1, thickness, color=2)
        return
    iteration += 1
    # Iteration indices not specified in source for this call; default to 0
    branch(root1, root2, thickness, thickness * 0.4, 0, 0, thickness * 0.4, 0)
    delta = (root2[0]-root1[0], root2[1]-root1[1], root2[2]-root1[2])
    length = math.sqrt(delta[0]**2 + delta[1]**2 + delta[2]**2) * 0.5
    for _ in range(4):
        rnd = normalize(random_vector())
        rnd_y = rnd[1] + 0.6 * iteration - 0.5
        rnd_len = math.sqrt(rnd[0]**2 + rnd_y**2 + rnd[2]**2)
        if rnd_len == 0: rnd_len = 1
        scale = length / rnd_len
        branch_vec = (delta[0]*0.6 + rnd[0]*scale,
                      delta[1]*0.6 + rnd_y*scale,
                      delta[2]*0.6 + rnd[2]*scale)
        tree(root2, (root2[0]+branch_vec[0], root2[1]+branch_vec[1], root2[2]+branch_vec[2]), thickness * 0.4, iteration)
    iteration -= 1

def random_vector():
    return (random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1))

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0, 0, 0)
```

### Edge Cases and Pitfalls
*   **Precision**: Squared distance calculations should use floating point to avoid integer truncation errors in radius checks [S1, unofficial].
*   **Boundaries**: Cube generation must clamp coordinates to grid dimensions to prevent out-of-bounds memory access [S1, unofficial].
*   **Recursion Depth**: Tree generation has a hard limit of `iteration > 5`. Exceeding this without the base case check will cause stack overflow [S1, unofficial].
*   **Randomness**: Branch and Tree generation rely on `rnd`. For deterministic results, a seeded random number generator must be used [S1, unofficial].
*   **Color Packing**: The color bits are packed into `voxel_col1` and `voxel_col2` using the x-coordinate's bit index. This means color data is interleaved with occupancy data in a non-standard way, requiring careful unpacking during rendering [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Sphere**: $O(r^3)$ where $r$ is the radius. Each voxel is checked once [S1, unofficial].
*   **Cube**: $O(w \cdot h \cdot d)$ where $w, h, d$ are the dimensions of the bounding box [S1, unofficial].
*   **Branch/Tree**: Exponential in recursion depth. For Tree, roughly $O(4^d)$ where $d$ is depth (max 5) [S1, unofficial].

### Measured Performance
*   **Hardware**: CPU-based voxelization [S1, unofficial].
*   **Resolution**: Depends on grid size `vx8`, `vx8vy` [S1, unofficial].
*   **Scene**: Simple geometric primitives [S1, unofficial].

### Strengths and Limitations
*   **Strengths**: Simple implementation, direct memory access, no complex geometry processing [S1, unofficial].
*   **Limitations**: Low resolution for large objects (voxel aliasing), no smooth surfaces, limited to simple shapes [S1, unofficial].

### When to Use
*   When generating test data for SVO raycasting [S1, unofficial].
*   When simplicity of implementation is prioritized over visual fidelity [S1, unofficial].

### When Not to Use
*   For high-quality rendering requiring smooth surfaces [S1, unofficial].
*   For large-scale scenes with complex geometry [S1, unofficial].

## Background

### Origin
This method originates from the `sp4cerat/Sparse-Voxel-Octree-Raycasting` repository [S1, unofficial]. It is part of a tutorial or example codebase demonstrating how to populate a sparse voxel octree with procedural geometry for raycasting [S1, unofficial].

### History
The code is part of an unofficial GitHub repository, likely created for educational purposes or as a proof-of-concept for SVO raycasting [S1, unofficial]. It does not appear to be from a peer-reviewed paper [S1, unofficial].

### Usage
Used in the context of the `sp4cerat` SVO raycasting example to generate test scenes (spheres, cubes, trees) for visualizing the raycasting algorithm [S1, unofficial].

## Sources

[S1] sp4cerat/Sparse-Voxel-Octree-Raycasting, https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting, fetched 2026-10-24 (unofficial)

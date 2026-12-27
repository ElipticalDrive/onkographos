# Terrain Chunk Voxel Generation

Also called: Perlin Noise Heightmap Generation, Voxel Chunk Generation

## Overview
Terrain Chunk Voxel Generation populates a 3D voxel chunk grid with `Solid` or `Air` blocks based on a 2D Perlin noise heightmap [S1, unofficial]. It explicitly handles both surface terrain ($y \ge 0$) and subsurface layers ($y < 0$) within the same generation pass [S2, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: Chunk position $(C_x, C_y, C_z)$ in chunk coordinates; chunk dimensions $WIDTH$ (x/z) and $HEIGHT$ (y); noise parameters ($dilation$, $BIG\_NUMBER$, $m\_frequency$, $nbOctaves$); and a `colorist` for surface block coloring [S1, unofficial].
- **Output**: A 3D array `voxels[WIDTH][WIDTH][HEIGHT]` indexed as `voxels[i][j][k]` where $i$ is the x-axis, $j$ is the z-axis, and $k$ is the y-axis [S1, unofficial].

**Data Structures**
- `voxels`: 3D array of size $WIDTH \times WIDTH \times HEIGHT$ storing voxel instances [S1, unofficial].
- `Voxel`: Struct containing a type enum (`Solid`, `Air`), world position, and metadata (e.g., color) [S1, unofficial].
- `dilation`: Vector3 $(d_x, d_y, d_z)$ containing scaling factors for noise coordinates and height multiplier [S1, unofficial].
- `BIG_NUMBER`: Constant offset added to noise coordinates to shift the sampling domain [S1, unofficial].

**Parameters**
- $WIDTH$: Chunk width in blocks, defining the x/z loop bounds and grid dimensions [S1, unofficial].
- $HEIGHT$: Chunk height in blocks, defining the vertical loop bound [S1, unofficial].
- $m\_frequency$: Noise frequency constant, set to $0.01f$ [S2, unofficial].
- $nbOctaves$: Number of noise octaves, set to $3$ [S2, unofficial].
- $dilation$: Scaling factors for noise $(x, z)$ and height $(y)$ [S1, unofficial].
- $BIG\_NUMBER$: Constant added to noise coordinates to shift sampling domain [S1, unofficial].

**Steps**
1. Iterate over local chunk coordinates $i$ (x) and $j$ (z) from $0$ to $WIDTH-1$ [S1, unofficial].
2. Compute world coordinates for the current column: $x = C_x \cdot WIDTH + i$ and $z = C_z \cdot WIDTH + j$ [S1, unofficial].
3. Calculate surface height $y_{max}$ using the Perlin noise function: $y_{max} = \lfloor d_y \cdot \frac{\text{Perlin2D}(x \cdot d_x + BIG\_NUMBER, z \cdot d_z + BIG\_NUMBER) + 1}{2} \rfloor + 1$ [S1, unofficial].
4. For surface terrain ($C_y \ge 0$): Iterate over vertical coordinate $k$ from $0$ to $HEIGHT-1$ [S1, unofficial]. If $k \le y_{max}$, assign `Solid` with color from `colorist`; else assign `Air` [S1, unofficial].
5. For subsurface terrain ($C_y < 0$): Iterate over chunk width ($i$), height ($j$), and depth ($k$) [S2, unofficial]. Compute world coordinates $x_w, y_w, z_w$ and set `voxels[i][j][k]` to the result of `getGroundAt` [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Voxel:
    def __init__(self, vtype, color=None):
        self.type = vtype
        self.color = color

def generate_terrain_chunk(chunk_pos, width, height, dilation, big_number, colorist):
    """
    Generates a voxel chunk based on Perlin noise heightmap.
    Args:
        chunk_pos: Tuple (cx, cy, cz) - chunk coordinates
        width: int - chunk width/depth
        height: int - chunk height
        dilation: Tuple (dx, dy, dz) - noise and height scaling
        big_number: float - noise domain shift
        colorist: Callable - returns color for solid voxels
    Returns:
        list: 3D list of Voxel objects [width][width][height]
    """
    voxels = [[[None] * height for _ in range(width)] for _ in range(width)]
    cx, cy, cz = chunk_pos

    for i in range(width):
        for j in range(width):
            x = cx * width + i
            z = cz * width + j
            
            noise_val = terrain_noise(x * dilation[0] + big_number, 
                                      z * dilation[2] + big_number)
            y_max = int(dilation[1] * ((noise_val + 1.0) / 2.0)) + 1
            
            if cy >= 0:
                for k in range(height):
                    if k <= y_max:
                        voxels[i][j][k] = Voxel("Solid", colorist(x, k, z))
                    else:
                        voxels[i][j][k] = Voxel("Air")
            else:
                for k in range(height):
                    y = cy * height + k
                    voxels[i][j][k] = get_ground_at(width, x, y, z)
    return voxels

def terrain_noise(x, z):
    # Calls parent method [Terrain Generation via Noise](2412-terrain-generation-via-noise.md) [G]
    pass

def get_ground_at(chunk_size, x, y, z):
    # Sources do not specify getGroundAt implementation [S2, unofficial]
    pass
```

**Edge Cases and Pitfalls**
Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
The method generates voxel terrain heightmaps using 2D Perlin noise, filling voxels from $y=0$ up to the calculated height [S1, unofficial].

## Sources
[S1] aaasen/voxel-party, https://github.com/aaasen/voxel-party, fetched 2026-10-27 (unofficial)
[S2] Lensimax/VoxelEngine: Voxel Engine is game ..., https://github.com/Lensimax/VoxelEngine, fetched 2026-10-27 (unofficial)

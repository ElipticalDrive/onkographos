# 2D Grid Marching (DDA)
Also called: marchGrid
## Overview
2D Grid Marching (DDA) traverses a 2D uniform grid using a Digital Differential Analyzer (DDA) approach to find the first voxel with a value $\le 0.0$ (solid/active) [S1, unofficial]. It starts from the ray's entry point into the grid and steps through cells until a hit is found or the grid is exhausted [S1, unofficial].
## How it works
### Inputs and Outputs
**Inputs:**
- `worldPos`: A 2D vector representing the ray origin in world coordinates [S1, unofficial].
- `dir`: A 2D vector representing the ray direction [S1, unofficial].
- `grid`: A 2D array of shape `[16, 16]` containing `Float32` values [S1, unofficial].
- `brickAABB`: A 2D bounding box defined as `[[minX, minY], [maxX, maxY]]` [S1, unofficial].
- `cellRadius`: The side length of each grid cell (scalar) [S1, unofficial].

**Outputs:**
- `boolean`: `true` if a solid voxel ($\le 0.0$) is found within the grid bounds; `false` otherwise [S1, unofficial].

### Data Structures
- **Grid**: `Float32Array` of shape `[16, 16]` (256 elements) [S1, unofficial].
- **AABB**: `brickAABB` is a 2D array of two 2D vectors, typically `[[-8 * cellRadius, -8 * cellRadius], [8 * cellRadius, 8 * cellRadius]]` [S1, unofficial].
- **Vectors**: 2D arrays/tuples for `gridPos`, `gridStep`, `invDir`, `ratio`, `ratioStep`, and `mask` [S1, unofficial].

### Parameters
- **Max Iterations**: 64 [S1, unofficial].
- **Grid Dimensions**: 16 $\times$ 16 [S1, unofficial].
- **Cell Radius**: 5 [S1, unofficial].

### Algorithm Steps
1. **Coordinate Transformation**: Compute the ray origin relative to the brick's local origin: $\text{worldToBrick} = \text{worldPos} - \text{brickAABB}_{\min}$ [S1, unofficial].
2. **Initial Grid Position**: Determine the starting voxel index: $\text{gridPos}_i = \left\lfloor \frac{\text{worldToBrick}_i}{\text{cellRadius}} + \frac{\text{dir}_i}{2} \right\rfloor$ for $i \in \{0, 1\}$ [S1, unofficial].
3. **Step Direction**: Compute traversal direction per axis: $\text{gridStep}_i = \text{sign}(\text{dir}_i)$, where $\text{sign}(v) = 1$ if $v > 0$, $-1$ if $v < 0$, and $0$ if $v = 0$ [S1, unofficial].
4. **Inverse Direction**: Compute inverse direction components: $\text{invDir}_i = 1/\text{dir}_i$ if $\text{dir}_i \neq 0$, else $0$ [S1, unofficial].
5. **Initial Ratio**: Calculate distance to the next grid boundary in normalized units: $\text{ratio}_i = (\text{gridPos}_i - \text{worldToBrick}_i / \text{cellRadius}) \times \text{invDir}_i$ [S1, unofficial].
6. **Ratio Step**: Calculate distance between consecutive grid boundaries: $\text{ratioStep}_i = \text{gridStep}_i \times \text{invDir}_i$ [S1, unofficial].
7. **Traversal Loop**: Iterate up to 64 times [S1, unofficial]:
   a. **Boundary Check**: If $\text{gridPos}_i < 0$ or $\ge \text{grid.shape}[i]$ for any $i$, return `false` [S1, unofficial].
   b. **Hit Test**: If $\text{grid}[\text{gridPos}_0, \text{gridPos}_1] \le 0.0$, return `true` [S1, unofficial].
   c. **Axis Selection**: Create a binary mask for the axis with the smaller ratio: $\text{mask}_i = 1$ if $\text{ratio}_i \le \text{ratio}_{1-i}$, else $0$ [S1, unofficial].
   d. **Update Position**: $\text{gridPos} \leftarrow \text{gridPos} + \text{gridStep} \times \text{mask}$ [S1, unofficial].
   e. **Update Ratio**: $\text{ratio} \leftarrow \text{ratio} + \text{ratioStep} \times \text{mask}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marchGrid(worldPos, dir, grid, brickAABB_min, cellRadius):
    # 1. Coordinate transformation
    worldToBrick_x = worldPos[0] - brickAABB_min[0]
    worldToBrick_y = worldPos[1] - brickAABB_min[1]

    # 2. Initial grid position
    gridPos_x = int((worldToBrick_x / cellRadius) + (dir[0] * 0.5))
    gridPos_y = int((worldToBrick_y / cellRadius) + (dir[1] * 0.5))

    # 3. Step direction
    gridStep_x = 1 if dir[0] > 0 else (-1 if dir[0] < 0 else 0)
    gridStep_y = 1 if dir[1] > 0 else (-1 if dir[1] < 0 else 0)

    # 4. Inverse direction (handle zero to avoid NaN)
    invDir_x = 0.0 if dir[0] == 0 else 1.0 / dir[0]
    invDir_y = 0.0 if dir[1] == 0 else 1.0 / dir[1]

    # 5. Initial ratio (distance to next boundary in normalized units)
    ratio_x = (gridPos_x - (worldToBrick_x / cellRadius)) * invDir_x
    ratio_y = (gridPos_y - (worldToBrick_y / cellRadius)) * invDir_y

    # 6. Ratio step (distance between boundaries)
    ratioStep_x = gridStep_x * invDir_x
    ratioStep_y = gridStep_y * invDir_y

    # 7. Loop
    for _ in range(64):
        # Boundary check
        if gridPos_x < 0 or gridPos_x >= grid.shape[0] or gridPos_y < 0 or gridPos_y >= grid.shape[1]:
            return False

        # Hit test
        if grid[gridPos_x, gridPos_y] <= 0.0:
            return True

        # Axis selection
        mask_x = 1 if ratio_x <= ratio_y else 0
        mask_y = 1 if ratio_y <= ratio_x else 0

        # Update position
        gridPos_x += gridStep_x * mask_x
        gridPos_y += gridStep_y * mask_y

        # Update ratio
        ratio_x += ratioStep_x * mask_x
        ratio_y += ratioStep_y * mask_y

    return False
```

### Edge Cases and Pitfalls
- **Zero Direction Components**: If `dir[i]` is 0, `invDir[i]` is set to 0, preventing NaN propagation but making `ratioStep[i]` zero so the ray never steps in that axis [S1, unofficial].
- **Equal Ratios**: When `ratio_x == ratio_y`, both masks become 1, stepping diagonally, which matches the reference implementation's bitwise OR coercion [S1, unofficial].
- **Boundary Precision**: The `dir * 0.5` offset in the initial position calculation ensures correct cell assignment when the ray originates exactly on a grid boundary [S1, unofficial].

## Operating characteristics

## Background
This method originates from an unofficial GitHub repository by tmpvar [S1, unofficial]. It implements a 2D DDA traversal for interactive visualization [S1, unofficial].

## Sources
[S1] tmpvar/2d-ray-dda, https://github.com/tmpvar/2d-ray-dda, fetched 2026-11-04 (unofficial)

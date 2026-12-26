# Corner-based Voxel Volume Calculation

Also called: Corner-based Voxel Volume Calculation for DDA Raymarching, corner-based volume, surface block maxing

## Overview
A technique to compute voxel volume values at corners for smooth terrain rendering, replacing side-based volume storage with corner-based values to better represent surface geometry during raymarching [S1, unofficial].

## How it works
**Inputs:**
- `WX`: Current voxel x-coordinate index [S1, unofficial].
- `Walls`: Boundary limit for x-coordinates, referenced as `length - 1` in the source [S1, unofficial].
- `Volume`: The 3D voxel grid data structure storing height/volume values [S1, unofficial].
- `ColorIndex`: A grid of material identifiers associated with each voxel [S1, unofficial].
- `SurfaceBoxHeight`: The maximum height/depth value for a surface block [S1, unofficial].

**Outputs:**
- Updated `Volume` value at the current corner/voxel position [S1, unofficial].

**Data Structures:**
- `Volume[x][y][z]`: Stores the volume/height value [S1, unofficial].
- `ColorIndex[x][y][z]`: Stores the material identifier [S1, unofficial].

**Steps:**
1. **Boundary Check:** Verify if `WX == 0` or `WX == Walls - 1` [S1, unofficial]. If true, skip complex neighbor averaging to prevent edge corruption at x=0 and x=63 [S1, unofficial].
2. **Non-Surface Tile Handling:** If the current voxel is not a surface tile, set its volume directly to the tile's volume instead of averaging with neighbors [S1, unofficial].
3. **Neighbor Sampling:** Sample adjacent voxels in the local plane (Left, Right, Front, Back, NW, NE, SW, SE) [S1, unofficial].
4. **Surface Block Maxing:** If any adjacent voxel is a surface block, clamp or max out the volume to `SurfaceBoxHeight` [S1, unofficial].
5. **Color Index Summation:** Sum the `ColorIndex` values of the sampled neighbors [S1, unofficial].
6. **Solid/Air Classification:** If the sum is greater than zero, set the volume content to 7, indicating at least one wall is not air [S1, unofficial]. If the sum is zero, set the volume content to 0 [S1, unofficial].
7. **Float Average:** If none of the sidewalls are surface blocks, compute a float average using the formula $V_{avg} = (V_{sum} \times 0.5) / 4$, where $V_{sum}$ is the sum of neighbor color indices [S1, unofficial].
8. **Shader Deferment:** Defer complex intersection depth calculations along angled lines to the shader, as the CPU-side volume generation does not fully derive the exact mathematical intersection point [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_corner_volume(WX, Walls, Volume, ColorIndex, SurfaceBoxHeight):
    # Step 1: Boundary Check
    if WX == 0 or WX == Walls - 1:
        return Volume[WX] # Skip complex averaging to prevent edge corruption at x=0 and x=63

    # Step 2: Non-Surface Tile Handling
    # [G] Exact surface tile flag not specified in sources; assumed available in Volume data
    if not Volume[WX].is_surface:
        Volume[WX] = Volume[WX].volume # Set directly to tile's volume
        return Volume[WX]

    # Step 3 & 4: Sample neighbors and sum color indices
    neighbor_offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    has_surface_neighbor = False
    color_sum = 0

    for dx, dz in neighbor_offsets:
        nx = WX + dx # [G] Z-coordinate assumed constant for this slice; exact 3D layout not specified
        n_vol = Volume[nx]
        n_color = ColorIndex[nx]

        if n_vol.is_surface: # [G] Surface block check
            has_surface_neighbor = True
        color_sum += n_color

    # Step 5: Surface Block Maxing
    if has_surface_neighbor:
        Volume[WX] = max(Volume[WX].volume, SurfaceBoxHeight)
        return Volume[WX]

    # Step 6 & 7: Solid/Air Check and Float Average
    if color_sum > 0:
        Volume[WX] = 7 # Indicates at least one wall is not air
    else:
        Volume[WX] = 0 # All walls are air

    # Step 8: Float Average Calculation
    if not has_surface_neighbor:
        Volume[WX] = (color_sum * 0.5) / 4.0

    return Volume[WX]
```

**Parameters:**
- `SurfaceBoxHeight`: Not given in the sources.
- `ColorIndex` values: Not explicitly defined in the sources; only their sum is used to determine if walls are air or solid [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Corruption:** Incorrect boundary handling at `WX == 0` and `WX == Walls - 1` will corrupt every wall at x=0 and x=63 [S1, unofficial].
- **Intersection Precision:** The exact mathematical intersection point along angled lines is not fully derived in the CPU code and requires shader-side differential or angle calculations [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Better representation of surface geometry during raymarching by using corner-based values [S1, unofficial].
- **Limitations:** Requires shader-side calculations for precise intersection points [S1, unofficial]. Boundary handling is critical and prone to corruption if not implemented correctly [S1, unofficial].

## Background
Origin: Unofficial video tutorial "Smooth terrain with voxel DDA raymarching" [S1, unofficial].
History: Developed as part of a voxel DDA raymarching implementation for smooth terrain rendering [S1, unofficial].
Usage: Used in voxel-based terrain rendering to improve surface smoothness and accuracy [S1, unofficial].

## Sources
[S1] Smooth terrain with voxel DDA raymarching, https://www.youtube.com/watch?v=CxoC0E7inUg, fetched 2026-10-25 (unofficial)

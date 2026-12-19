# LINE and CHECK Chunks

Also called: 45 degree lines, Checkerboxes

## Overview
LINE and CHECK chunks are optional compression primitives for the XYZI+CUBE format that handle specific geometric patterns—45-degree lines and checkerboards—respectively, which standard cubes cannot compress efficiently [S1, unofficial]. They are distinct from the primary CUBE primitive by targeting linear and alternating spatial distributions rather than solid volumetric blocks [S1, unofficial].

## How it works
### Inputs and Outputs
The method takes a 3D voxel grid as input and outputs a list of compressed chunks (CUBE, CHECK, LINE) [S1, unofficial]. Any voxels not captured by these patterns are handled according to the base format specification [G].

### Data Structures and Layout
**LINE Chunk**
*   **Overhead:** 12 bytes per chunk [S1, unofficial].
*   **Per-Line Data:** 6 bytes per line [S1, unofficial].
*   **Fields:** Starting point, direction, length, and colour [S1, unofficial].
*   **Bit-width:** Not given in the sources [S1, unofficial].

**CHECK Chunk**
*   **Overhead:** Not given in the sources [S1, unofficial].
*   **Per-Checkerbox Data:** 8 bytes per checkerbox [S1, unofficial].
*   **Fields:** Position/bounds and colours [S1, unofficial].
*   **Bit-width:** Not given in the sources [S1, unofficial].

### Algorithm Steps
1.  Load the voxel grid into a 3D matrix structure to enable $O(1)$ neighbor access [S1, unofficial].
2.  Find and remove all maximal cubes of uniform color from the grid [S1, unofficial].
3.  Identify checkerboard patterns in the remaining voxels and store them as CHECK chunks [S1, unofficial].
4.  Identify contiguous 45-degree diagonal lines in the remaining voxels and store them as LINE chunks [S1, unofficial].
5.  Return the combined list of CUBE, CHECK, and LINE chunks [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_voxels(voxel_grid):
    """
    Compress voxel grid using CUBE, CHECK, and LINE chunks.
    voxel_grid: 3D list [x][y][z] of color indices (0 = empty).
    Returns: List of chunk dictionaries.
    """
    width, height, depth = len(voxel_grid), len(voxel_grid[0]), len(voxel_grid[0][0])
    processed = set()
    chunks = []

    # Step 1: Find Cubes
    # [G] Standard maximal cube detection algorithm required.
    # cubes = find_maximal_cubes(voxel_grid, processed)
    # chunks.extend(cubes)

    # Step 2: Find CHECK (Checkerboxes)
    # [G] Checkerbox detection algorithm required.
    # checkers = find_checkerboxes(voxel_grid, processed)
    # chunks.extend(checkers)

    # Step 3: Find LINE (45-degree lines)
    directions = [(1, 1, 0), (1, 0, 1), (0, 1, 1), (-1, -1, 0), (-1, 0, -1), (0, -1, -1)]
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                if (x, y, z) in processed:
                    continue
                color = voxel_grid[x][y][z]
                if color == 0:
                    continue
                for dx, dy, dz in directions:
                    prev_x, prev_y, prev_z = x - dx, y - dy, z - dz
                    # Determine if (x,y,z) is a valid start point
                    is_start = True
                    if 0 <= prev_x < width and 0 <= prev_y < height and 0 <= prev_z < depth:
                        if voxel_grid[prev_x][prev_y][prev_z] == color:
                            is_start = False
                    if not is_start:
                        continue
                    
                    # Trace line forward
                    length = 0
                    cx, cy, cz = x, y, z
                    while 0 <= cx < width and 0 <= cy < height and 0 <= cz < depth:
                        if voxel_grid[cx][cy][cz] != color:
                            break
                        processed.add((cx, cy, cz))
                        length += 1
                        cx += dx
                        cy += dy
                        cz += dz
                    
                    if length > 1:
                        chunks.append({
                            "type": "LINE",
                            "start": (x, y, z),
                            "direction": (dx, dy, dz),
                            "length": length,
                            "color": color
                        })
    return chunks
```

### Edge Cases and Pitfalls
*   **Order of Operations:** The detection order must be Cubes $\rightarrow$ CHECK $\rightarrow$ LINE to prevent larger patterns from being fragmented into smaller, less efficient chunks [S1, unofficial].
*   **Checkerboard Worst-Case:** The checkerboard pattern is considered a worst-case scenario for compression efficiency, potentially equivalent to raw XYZI storage if not handled well [S1, unofficial].
*   **Overhead:** LINE chunks carry a 12-byte overhead per chunk, so short lines may result in a net size increase if the 6-byte payload plus overhead exceeds the raw voxel storage [S1, unofficial].

## Subtopics

### Hierarchical Chunk Overlapping
A hierarchy system for chunks that allows overlapping to handle patterns like checkerboards that standard chunks cannot efficiently compress [S1, unofficial]. One color (typically the most frequent) is assigned to a parent chunk filling the entire model, while remaining voxels (including air) are stored as children at their specific locations, allowing the decoder to resolve overlaps via priority [S1, unofficial]. This reduces checkerboard size by half but increases encoding and decoding speed costs [S1, unofficial]. Storing air as children can increase file size compared to standard XYZI+CUBE if the hierarchy does not sufficiently reduce other chunk volumes [S1, unofficial]. To ensure optimal size, the encoder may need to test all compression schemes and compare results to pick the smallest output due to variable size reduction benefits [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Encoding is slower than standard XYZI+CUBE due to multiple detection passes [S1, unofficial]. Hierarchical overlapping adds further encoding and decoding overhead [S1, unofficial].
*   **Memory Complexity:** Depends on the number of detected patterns [S1, unofficial]. LINE chunks consume 6 bytes plus 12-byte overhead per line; CHECK chunks consume 8 bytes per checkerbox [S1, unofficial].
*   **Performance:** The checkerbox problem is a known weakness of the base format [S1, unofficial]. Implementing CHECK or Hierarchical Overlapping mitigates this but introduces speed costs [S1, unofficial].
*   **When to Use:** Use LINE and CHECK when source data contains significant 45-degree diagonal structures or checkerboard patterns [S1, unofficial]. Use Hierarchical Overlapping only if the checkerboard reduction outweighs the overhead of storing air and the performance cost is acceptable [S1, unofficial].

## Background
The LINE and CHECK chunks, along with the Hierarchical Chunk Overlapping variant, were proposed in an unofficial discussion on the `ephtracy/voxel-model` GitHub repository regarding the optimization of the vox format [S1, unofficial]. The ideas were contributed by users Foxiquek and Jelle Bouma in August 2022 [S1, unofficial].

## Sources
[S1] Optional optimised format, https://github.com/ephtracy/voxel-model/issues/52, fetched 2026-10-28 (unofficial)

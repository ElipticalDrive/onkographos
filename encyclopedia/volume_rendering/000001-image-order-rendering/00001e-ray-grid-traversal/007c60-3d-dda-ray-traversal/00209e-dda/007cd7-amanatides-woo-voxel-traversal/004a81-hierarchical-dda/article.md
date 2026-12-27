# Hierarchical DDA

Also called: 3-level bit pyramid traversal, Multilevel DDA Raycasting

## Overview
Hierarchical DDA traverses a 3-level occupancy-bit pyramid (chunk → tile → brick) to skip empty space during ray marching [S1, unofficial][S2, unofficial]. It solves the performance bottleneck of standard DDA, which visits every voxel and is slow in open space [S2, unofficial]. It sets itself apart from standard DDA by allowing large spaces to be skipped via hierarchy descent, and from pure voxel marching by maintaining a hierarchical structure that enables large-step traversal [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, hierarchical voxel map (3-level bit pyramid).
*   Output: Hit point, material, or null if no hit.

**Data Structures:**
The hierarchy consists of three levels [S1, unofficial]:
1.  **Chunk:** Contains bits for $16^3$ tiles.
2.  **Tile:** Contains bits for $4^3$ bricks.
3.  **Brick:** Has a 64-bit occupancy mask.
*Note: The exact bit-packing layout of the Chunk and Tile levels is not given in the sources.* [G]

**Steps:**
1.  **Cast Ray on Top Level:** Start traversal at the top level of the hierarchy (Chunk level) [S2, unofficial].
2.  **Check Occupancy:** Determine if the current cell (Chunk, Tile, or Brick) is occupied.
3.  **Skip Empty Space:** If the cell is empty, skip it. Empty space is skipped at 16- or 4-voxel granularity using exact cell-boundary snapping via `skip_to_cell` [S1, unofficial].
4.  **Descend on Hit:** If the ray hits something (cell is occupied), descend to the next lower level [S2, unofficial].
5.  **Repeat:** Continue descending until reaching the base level (Brick level) [S2, unofficial].
6.  **Base Level Traversal:** Perform standard DDA or voxel marching within the occupied brick [G].
7.  **Termination:** If a solid surface is encountered, terminate. If bounds are exceeded, return null.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_dda(ray_origin, ray_direction, hierarchy):
    # Start at the top level (Chunk)
    current_level = hierarchy.top_level
    
    while current_level is not None:
        # Determine the current cell bounds based on ray position and level
        cell_bounds = get_cell_bounds(ray_origin, ray_direction, current_level)
        
        # Check if the cell is occupied
        if is_occupied(cell_bounds, current_level):
            # If we are at the base level, perform detailed traversal
            if current_level.is_base_level():
                return trace_base_level(ray_origin, ray_direction, cell_bounds)
            
            # Otherwise, descend to the next level
            current_level = current_level.get_child(cell_bounds)
        else:
            # Skip empty space at 16- or 4-voxel granularity
            # Exact cell-boundary snapping is used
            ray_origin = skip_to_cell(ray_origin, ray_direction, cell_bounds)
            
            # Continue with the same level or move to next cell in hierarchy
            # Implementation detail: sources do not specify if we stay in the same cell 
            # or move to the next sibling cell in the DDA sequence.
            # Assuming standard DDA progression within the level:
            ray_origin = advance_ray_in_cell(ray_origin, ray_direction, cell_bounds)
            
            # If ray exits the current cell bounds, we might need to re-evaluate occupancy
            # or descend if the parent was marked as occupied but this child is empty.
            # The sources imply descent happens "if you hit something", 
            # suggesting we only descend into occupied cells.
            # If we are skipping empty space, we likely stay at the current level 
            # and move to the next cell.
            
            # Check if we have exhausted the current level's scope
            if ray_exhausted_level(ray_origin, ray_direction, current_level):
                # This case is not explicitly detailed in sources.
                # [G] Assume we return to parent or terminate if no more cells.
                return None

    return None
```

**Parameters:**
*   Chunk size: $64^3$ voxels [S1, unofficial].
*   Tile size: $16^3$ voxels (implied by "bit per $16^3$ tile in each $64^3$ chunk") [S1, unofficial].
*   Brick size: $4^3$ voxels (implied by "bit per $4^3$ brick in each tile") [S1, unofficial].
*   Brick occupancy mask: 64 bits [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Exact cell-boundary snapping is required to avoid gaps or overlaps when skipping [S1, unofficial].
*   **Empty Space:** Standard DDA is slow in open space; this method addresses this by skipping [S2, unofficial].
*   **Implementation:** The method was initially implemented on the CPU [S2, unofficial].

## Subtopics

### [Hierarchical DDA with Chunk Stepping](8591-hierarchical-dda-with-chunk-stepping.md)
Traces a ray through a hierarchical voxel map by stepping through large chunks using a 3D DDA algorithm, detecting solid chunks, converting to local coordinates, and continuing the ray until a hit is found or bounds are exceeded. It builds on [Hierarchical DDA](12757-hierarchical-dda.md) by explicitly managing the transition between chunks with varying refractive indices and handling asynchronous chunk loading via flags. It sets itself apart from standard DDA by skipping empty space at the chunk level and from pure voxel marching by maintaining a hierarchical structure that allows for large-step traversal.

### [3DDDA Ray Traversal for Hierarchical Grids](16833-3ddda-ray-traversal-for-hierarchical-grids.md)
Performs ray traversal on hierarchical grid structures by combining a top-level grid traversal with 3DDDA (3D Digital Differential Analyzer) steps at each level. It solves the problem of efficiently skipping empty space in sparse volumetric data or hierarchical scene representations. It differs from its parent [Hierarchical DDA](12757-hierarchical-dda.md) by explicitly utilizing the 3DDDA algorithm for stepping through voxels within a grid instance, and from its sibling [Hierarchical DDA with Chunk Stepping](8591-hierarchical-dda-with-chunk-stepping.md) by relying on standard 3DDDA logic rather than chunk-based optimization [G].

## Operating characteristics
*   **Time Complexity:** Significantly faster than standard DDA in scenes with large open spaces, as it skips empty cells [S2, unofficial].
*   **Memory Complexity:** Requires storage for the 3-level bit pyramid hierarchy [S1, unofficial].
*   **Strengths:** Efficiently skips empty space; allows large-step traversal [S1, unofficial].
*   **Limitations:** More complex to implement than standard DDA; requires hierarchical data structure [S2, unofficial].
*   **When to Use:** Scenes with large open spaces or sparse volumetric data [S2, unofficial].
*   **When Not to Use:** Dense scenes with little empty space, where the overhead of hierarchy traversal may not be justified.

## Background
Hierarchical DDA, also known as Multilevel DDA Raycasting, was developed by Breck Massey [S2, unofficial]. It was initially implemented on the CPU before being converted to a GPU raymarcher using Shadertoy [S2, unofficial]. The method is used in voxel rendering techniques to optimize ray marching through hierarchical voxel maps [S1, unofficial][S2, unofficial].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S2] Voxel Rendering Techniques - Breck Massey, https://breckmassey.com/project?id=voxelRenderingTechniques, fetched 2026-10-25 (unofficial)

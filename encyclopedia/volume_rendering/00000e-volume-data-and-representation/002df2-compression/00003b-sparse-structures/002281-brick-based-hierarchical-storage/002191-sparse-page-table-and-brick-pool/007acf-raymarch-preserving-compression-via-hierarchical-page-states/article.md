# Raymarch-Preserving Compression via Hierarchical Page States

Also called: Certified step compression, Macro page traversal, Sparse3DCache alternative

## Overview
This method compresses sparse voxel grids by replacing individual empty or sky voxels with traversable macro pages that carry proofs of emptiness, allowing the raymarcher to take large certified steps through void space [S1, unofficial]. It differs from sibling methods like [Memory Pool Sizing](2898-memory-pool-sizing.md) by focusing on semantic page states rather than just memory allocation, and from [Sparse Brickmap Volume Rendering](2978-sparse-brickmap-volume-rendering.md) by explicitly encoding "sky" and "uniform" semantics to avoid sampling distant or homogeneous regions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse voxel grid (e.g., up to $2048^3$ cells) represented by the parent [Sparse Page Table and Brick Pool](2550-sparse-page-table-and-brick-pool.md) structure.
*   **Output:** A compressed representation where empty/sky regions are stored as lightweight page headers, enabling a raymarcher to skip large distances without sampling individual voxels.

**Data Structures:**
The core unit is the **Page Header**, stored in the page table. It contains:
1.  `page_state`: An enum with values `EMPTY`, `SKY`, `UNIFORM_SEMANTIC`, `MIXED`, `HAS_CHILDREN`.
2.  `bounds`: Implicitly defined by the page's logical address in the 3D grid (e.g., an 8³ or 64³ region).
3.  `child_mask`: Optional bitmask indicating the presence of child bricks or sub-pages (must be 0 if `page_state` is `EMPTY`).
4.  **Conservative Summary Fields** (used to validate `EMPTY` state):
    *   `occupied_count`: Must be 0.
    *   `renderable_count`: Must be 0.
    *   `max_opacity`: Must be 0.
    *   `child_mask`: Must be 0.

**Numbered Steps:**
1.  **Hierarchy Construction:** Build a hierarchy where each macro page contains an occupancy summary, empty/sky run metadata, and optional child bricks.
2.  **Raymarch Loop Initialization:** Start with the ray origin and direction.
3.  **Page Lookup:** Determine the page at the current ray position.
    *   If the page is missing from memory, use the coarse parent page or request it from the stream [S1, unofficial].
4.  **State Evaluation:** Check `page_state`:
    *   If `EMPTY`: Advance the ray position to the page exit boundary. Continue the loop.
    *   If `SKY`: Write the sky semantic (procedural shader or infinite distance) and break the loop.
    *   If `UNIFORM_SEMANTIC`: Handle the uniform semantic analytically or skip to the page exit.
    *   If `MIXED`: Descend into the resident brick to march or check occupancy.
5.  **Voxel Sampling (for MIXED):**
    *   If the sampled voxel is occupied and `render_on` is true, write the hit and break the loop.
    *   Otherwise, continue marching within the brick or descend further if sub-pages exist.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raymarch_preserving_compression(ray_origin, ray_direction, page_table):
    """
    Raymarch through a sparse voxel grid using hierarchical page states.
    Assumes page_table is a function lookup(page_address) -> PageHeader or None.
    Assumes page_address is derived from ray position and page size.
    """
    t = 0.0  # Distance along ray
    current_pos = ray_origin
    
    while t < MAX_DISTANCE:
        # 1. Determine current page address based on current_pos
        page_addr = get_page_address(current_pos, PAGE_SIZE)
        
        # 2. Lookup page
        page = page_table.lookup(page_addr)
        
        # 3. Handle missing page (fallback to parent or stream)
        if page is None:
            # Use coarse parent or request stream [S1, unofficial]
            page = page_table.lookup_coarse_parent(page_addr)
            if page is None:
                # Fallback to dense sampling or error if no parent exists
                # [G] Implementation detail: typically returns a default empty page
                page = PageHeader(state=EMPTY)
        
        # 4. Evaluate page state
        if page.page_state == EMPTY:
            # Advance to page exit boundary
            # [G] Calculate exit distance for the ray within the page bounds
            exit_t = calculate_exit_distance(current_pos, ray_direction, page.bounds)
            if exit_t is not None:
                t += exit_t
                current_pos = ray_origin + ray_direction * t
            else:
                # Ray does not intersect page (should not happen if logic is correct)
                break
                
        elif page.page_state == SKY:
            # Sky is a terminal semantic [S1, unofficial]
            return SkySemantic()
            
        elif page.page_state == UNIFORM_SEMANTIC:
            # Handle uniform semantic analytically or skip
            # [G] Specific shading logic for uniform color/density
            return UniformSemantic(page.semantic_data)
            
        elif page.page_state == MIXED:
            # Descend into resident brick
            # [G] Assume brick data is loaded or streamed
            brick = page.resident_brick
            hit = march_brick(ray_origin, ray_direction, brick, t)
            if hit is not None:
                return hit
            # Update t and current_pos based on brick exit
            t += brick_exit_distance
            current_pos = ray_origin + ray_direction * t
            
        elif page.page_state == HAS_CHILDREN:
            # Descend into children
            # [G] Iterate through child pages or sub-bricks
            # This is handled by recursing or updating page_addr
            continue
            
        else:
            # Unknown state
            break

def calculate_exit_distance(origin, direction, bounds):
    """
    Calculate the distance from origin to the exit of the bounding box defined by bounds.
    Returns None if the ray does not intersect the box.
    """
    # [G] Standard AABB intersection code
    t_min = -infinity
    t_max = infinity
    
    for axis in [0, 1, 2]:
        if direction[axis] == 0:
            if origin[axis] < bounds.min[axis] or origin[axis] > bounds.max[axis]:
                return None
        else:
            t1 = (bounds.min[axis] - origin[axis]) / direction[axis]
            t2 = (bounds.max[axis] - origin[axis]) / direction[axis]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
            
    if t_max < 0 or t_min > t_max:
        return None
        
    return t_min if t_min > 0 else t_max
```

**Parameters:**
*   **Page Size:** Examples include 8³ or 64³ voxels. A 64³ brick at 1 cm resolution has 262,144 voxels [S1, unofficial].
*   **Page State Enum:** `EMPTY`, `SKY`, `UNIFORM_SEMANTIC`, `MIXED`, `HAS_CHILDREN` [S1, unofficial].
*   **Conservative Summary Thresholds:** `occupied_count == 0`, `renderable_count == 0`, `max_opacity == 0` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Conservative Compression:** An empty page can only be marked `EMPTY` if it is guaranteed to contain no occupied renderable voxel. Otherwise, the ray skips real geometry [S1, unofficial].
*   **Sky Handling:** Sky should not be stored as distant voxels. It is treated as a terminal semantic (procedural shader or infinite distance) to avoid storing trillions of blue voxels [S1, unofficial].
*   **Collision Geometry:** For render-off collision geometry, separate summaries may be needed (e.g., `visual_empty = true`, `collision_empty = false`) to preserve hidden geometry layers [S1, unofficial].

## Operating characteristics
*   **Compression Ratio:** Achieves thousands-to-one compression for empty regions. For example, a 64³ empty brick (65 KB raw 2-bit storage) is reduced to a header of 4-16 bytes [S1, unofficial].
*   **Memory Usage:** Significantly reduces memory for large sparse worlds (e.g., 200m x 200m x 200m), avoiding the 2TB required for dense grids with color attributes [S1, unofficial].
*   **Performance:** Enables large certified steps through empty space, reducing the number of ray-voxel intersections. Performance scales with the density of occupied regions; sparse scenes benefit most.
*   **Strengths:** Efficient handling of large voids and sky; preserves raymarching ability; low memory footprint for sparse data.
*   **Limitations:** Requires conservative validation to avoid skipping geometry; complex hierarchy management for mixed/child pages.

## Background
This method is part of the MiLO / RGBUVQXYZ rendering architecture for VR/XR, designed to handle large sparse worlds without excessive memory usage [S1, unofficial]. It addresses the challenge of compressing sky/empty addresses while preserving raymarch ability by storing them as traversable spans/pages with proofs of emptiness [S1, unofficial]. The approach collapses spatial and color identity into the same coordinate system, removing indirection present in most voxel engines [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)

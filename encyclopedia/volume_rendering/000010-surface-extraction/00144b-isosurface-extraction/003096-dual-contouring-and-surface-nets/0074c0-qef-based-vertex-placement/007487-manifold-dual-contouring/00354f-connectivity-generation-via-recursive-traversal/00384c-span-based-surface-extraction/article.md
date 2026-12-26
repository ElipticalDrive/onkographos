# Span-based Surface Extraction

Also called: Connected Surface Construction

## Overview
Span-based Surface Extraction is a method for extracting connected surface topology from voxelized particle data by identifying depth intervals (spans) in voxel columns and linking overlapping spans in neighboring columns [S1]. It builds on [Connectivity Generation via Recursive Traversal](7454-connectivity-generation-via-recursive-traversal.md) by converting minimal edge connectivity into a continuous surface representation suitable for filtering and rendering [S1]. Unlike dual contouring methods that rely on quadric error metrics and vertex optimization, this approach operates directly on compressed depth lists [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A compressed list of depth values marking entry and exit points of the volume along each voxel column. These depths define "spans" (intervals between successive entry and exit depths) [S1].
*   **Output:** A set of surface connection links stored in parallel to the surface depth values, enabling traversal of the continuous surface [S1].

**Data Structures:**
*   **Span:** Defined by an entry depth ($d_{in}$) and an exit depth ($d_{out}$) within a specific voxel column [S1].
*   **Link Storage:** For each pixel (voxel column), surface connection links to its four direct neighbors are packed into one 32-bit machine word and stored in parallel to the surface depth values [S1].
*   **Special Link Values:** Two special integer values are reserved to indicate links to subsequent or preceding entries/exits within the same column [S1].

**Algorithm Steps:**
1.  **Identify Spans:** Iterate through each voxel column to identify all spans formed by pairs of successive entry and exit depths [S1].
2.  **Find Neighbor Spans:** For each `current_span` in a column, identify relevant overlapping spans in the four direct neighboring columns [S1].
    *   `front_nb`: The first neighbor span where the neighbor's exit depth is greater than or equal to the current span's entry depth ($d_{nb, out} \ge d_{curr, in}$) [S1].
    *   `back_nb`: The last neighbor span where the neighbor's entry depth is less than or equal to the current span's exit depth ($d_{nb, in} \le d_{curr, out}$) [S1].
3.  **Link Entries (Front Connection):** Check if `front_nb` overlaps with `current_span` ($d_{nb, in} \le d_{curr, out}$) [S1].
    *   If `front_nb` is not connected to the previous span in the neighbor column ($d_{nb, in} > d_{prev, out}$), link `current_span.entry` to `front_nb.entry` [S1].
    *   Otherwise (the neighbor span is the same as the previous one, forming a bubble wall), link `current_span.entry` to `previous_span.exit` of the neighbor column [S1].
4.  **Link Exits (Back Connection):** Check if `back_nb` is not connected to the next span in the neighbor column ($d_{next, in} > d_{nb, out}$) [S1].
    *   If so, link `current_span.exit` to `back_nb.exit` [S1].
    *   Otherwise (the neighbor recurs in the next span, forming a bubble wall), link `current_span.exit` to `next_span.entry` of the neighbor column [S1].
5.  **Handle Non-Overlapping Cases:** If there is no overlapping neighbor span, link the entry and exit depths of the current span to each other [S1].
6.  **Handle Internal Bubbles:** Inner exit depths are connected to the subsequent entry depth in their own column, and inner entry depths are connected to the preceding exit depth [S1]. This accounts for bubbles inside the volume [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def span_based_extraction(grid):
    # grid[y][x] is a list of (entry, exit) tuples per voxel column
    link_grid = [[[] for _ in row] for row in grid]
    for y in range(len(grid)):
        for x in range(len(grid[y])):
            col = grid[y][x]
            for i, (curr_in, curr_out) in enumerate(col):
                word = 0
                # Process four direct neighbors
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < len(grid) and 0 <= nx < len(grid[ny])):
                        continue
                    nb_col = grid[ny][nx]
                    
                    # front_nb: first neighbor span with exit >= curr_in
                    front_nb = None
                    for s in nb_col:
                        if s.exit >= curr_in:
                            front_nb = s
                            break
                    
                    # back_nb: last neighbor span with entry <= curr_out
                    back_nb = None
                    for s in nb_col:
                        if s.entry <= curr_out:
                            back_nb = s
                    
                    # Link entries
                    if front_nb is not None and front_nb.entry <= curr_out:
                        prev_nb_idx = nb_col.index(front_nb) - 1
                        prev_nb_exit = nb_col[prev_nb_idx][1] if prev_nb_idx >= 0 else None
                        if prev_nb_exit is None or front_nb.entry > prev_nb_exit:
                            word |= (curr_in << 16) | front_nb.entry
                        else:
                            word |= (curr_in << 16) | prev_nb_exit
                    
                    # Link exits
                    if back_nb is not None:
                        next_nb_idx = nb_col.index(back_nb) + 1
                        next_nb_entry = nb_col[next_nb_idx][0] if next_nb_idx < len(nb_col) else None
                        if next_nb_entry is None or next_nb_entry > back_nb.exit:
                            word |= (curr_out << 16) | back_nb.exit
                        else:
                            word |= (curr_out << 16) | next_nb_entry
                    else:
                        word |= (curr_in << 16) | curr_out
                
                link_grid[y][x].append(word)
    return link_grid
```

**Parameters and Edge Cases:**
*   **Bubbles:** The algorithm explicitly handles internal bubbles by linking inner exit to subsequent entry and inner entry to preceding exit within the same column [S1].
*   **Boundary Spans:** If a span has no overlapping neighbor, entry and exit are linked to each other, effectively closing the surface at boundaries [S1].
*   **State Change Detection:** Ray casting or state changes between inside and outside can be detected by checking the LSB of the layer index when entering a new column [S1].

## Operating characteristics
*   **Memory Complexity:** Highly memory-efficient. Links are packed into 32-bit words per pixel, stored in parallel with depth values [S1].
*   **Strengths:** Suitable for large-scale particle data due to low memory footprint. Enables easy application of smoothing filters (e.g., blurring, curvature flow) via surface traversal [S1].
*   **Limitations:** Relies on compressed depth lists; performance depends on the efficiency of the preceding voxelization and compression steps [S1].

## Background
The method appears in the paper "Memory-Efficient On-The-Fly Voxelization of Particle Data" [S1]. It addresses the challenge of extracting connected surfaces from compressed voxel data without storing explicit mesh structures, enabling efficient filtering and rendering of complex particle systems [S1].

## Sources
[S1] Memory-Efficient On-The-Fly Voxelization of Particle Data, https://doi.org/10.2312/pgv.20151150, fetched 2026-10-26

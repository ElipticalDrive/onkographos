# Scan-line Clipping Algorithm

Also called: 3D Scan-line Clipping, CFB Clipping

## Overview
The Scan-line Clipping Algorithm is a 3D generalization of the classic scan-line algorithm designed for low-level hardware implementation to determine visible portions of a volume or room within a Voxel Frame Buffer (CFB) [S1]. It solves the problem of occlusion by ensuring that only visible segments of a primitive are written to the frame buffer, respecting a priority system where higher-priority rooms obscure lower-priority ones [S1]. Unlike window-manager level algorithms that recursively subdivide space into subrectangles, this method processes only the visible segments, leaving invisible sections to the application [S1]. The scan-line is obtained differently in five cases: constant colouring, writing, copying, zooming, and orienting a room [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A primitive $r$ (room/figurine) with defined bounds ($X_{min}, X_{max}, Y_{min}, Y_{max}, Z_{min}, Z_{max}$), a priority value, and a voxel value [S1].
*   **Output:** Updates to the CFB with voxel values for the visible portions of $r$ [S1].

**Data Structures:**
*   **CFB:** The 3D voxel grid storing voxel values [S1].
*   **InterTable:** A temporary table storing identifiers of rooms intersecting with $r$ that have higher priority [S1]. It is sorted by $Z_{min}$, then $Y_{min}$, then $X_{min}$ [S1].
*   **Active Table:** A subset of InterTable containing primitives intersecting with the current scan-line [S1].

**Parameters:**
*   **Zoom Registers:** $ZoomX, ZoomY, ZoomZ$ [S1]. Default value is 1 [S1]. These control voxel replication [S1].
*   **Orient Register:** Default value is 0 degrees [S1]. Controls rotation [S1].
*   **Mode Registers:** Colour Mode, Texture Mask, Voxel_Ops [S1]. These determine how data is written (e.g., boolean operations, masking) [S1].

**Algorithm Steps:**
1.  **Initialize InterTable:** Create `InterTable` containing identifiers of all rooms intersecting with $r$ that have a higher priority than $r$ [S1]. Sort this table by $Z_{min}$, then $Y_{min}$, then $X_{min}$ [S1].
2.  **Z-Scan Loop:** Iterate $Z_{scan}$ from $Z_{min}$ to $Z_{max}$ of room $r$ [S1]:
    a.  **Prune InterTable:** Remove primitives from `InterTable` that are below the current $Z_{scan}$ (i.e., their $Z_{max} < Z_{scan}$) [S1].
    b.  **Build Active Table:** Sort the remaining primitives in `InterTable` by $Y$ then $X$ that intersect with the current $Z_{scan}$ line [S1].
    c.  **Y-Scan Loop:** Iterate $Y_{scan}$ from $Y_{min}$ to $Y_{max}$ of room $r$ [S1]:
        i.  Initialize `LeftBound` and `RightBound`. `RightBound` is set to the right X-coordinate of the leftmost primitive ("left primitive") in the sorted list. `LeftBound` is set to the left X-coordinate of the next leftmost primitive ("right primitive") [S1].
        ii. **Clipping Loop:** While `LeftBound` < `RightBound` and `InterTable` is not empty:
            1.  Get the next "right" primitive from the list and update `LeftBound` to its left X-coordinate [S1].
            2.  Check adjacency: If the current "left" and "right" primitives are adjacent in the sorted list:
                *   Write the voxel value of $r$ to the CFB for the run from `RightBound` to `LeftBound` along the $Y_{scan}$ line [S1].
                *   Get the next "left" and "right" primitives from the list [S1].
            3.  Else (if not adjacent):
                *   Get the next "left" primitive.
                *   Update `RightBound` if the right edge of the new "left" primitive is to the right of the current `RightBound` [S1].
3.  **Apply Zoom:** Before writing runs of voxels between `RightBound` and `LeftBound`, replicate the voxels or intervals of voxels according to the $ZoomX, ZoomY, ZoomZ$ registers [S1].
4.  **Apply Mode:** Consult Mode Registers (Colour Mode, Texture Mask, Voxel_Ops) to determine the final color/operation before placing data in the CFB [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scanline_clipping(cfb, room_r, inter_table, zoom_x, zoom_y, zoom_z, colour_mode, texture_mask, voxel_ops):
    # inter_table is pre-sorted by (z_min, y_min, x_min) [S1]
    # Save all jacks [S1]
    for z_scan in range(room_r.z_min, room_r.z_max + 1):
        # Remove primitives below z_scan
        inter_table = [p for p in inter_table if p.z_max >= z_scan]
        # Filter and sort primitives intersecting z_scan line by Y then X [S1]
        active = sorted([p for p in inter_table
                         if p.y_min <= room_r.y_max and p.y_max >= room_r.y_min and
                            p.x_min <= room_r.x_max and p.x_max >= room_r.x_min],
                        key=lambda p: (p.y_min, p.x_min))

        for y_scan in range(room_r.y_min, room_r.y_max + 1):
            if len(active) < 2:
                break

            left_prim = active[0]
            right_prim = active[1]
            right_bound = left_prim.x_max
            left_bound = right_prim.x_min

            idx_left = 0
            idx_right = 1
            while left_bound < right_bound and idx_right < len(active):
                # Get next "right" primitive and update LeftBound
                idx_right += 1
                right_prim = active[idx_right]
                left_bound = right_prim.x_min

                if idx_right == idx_left + 1:
                    # Adjacent: write visible run
                    write_voxel_run(cfb, room_r, y_scan, right_bound, left_bound, zoom_x, zoom_y, zoom_z, colour_mode, texture_mask, voxel_ops)
                    # Get next "left" and "right"
                    idx_left = idx_right
                    left_prim = right_prim
                    if idx_right + 1 < len(active):
                        idx_right += 1
                        right_prim = active[idx_right]
                        left_bound = right_prim.x_min
                        right_bound = left_prim.x_max
                    else:
                        break
                else:
                    # Not adjacent: get next "left" and update RightBound
                    idx_left = idx_right
                    left_prim = right_prim
                    if left_prim.x_max > right_bound:
                        right_bound = left_prim.x_max
                    # right_prim stays the same for next iteration
    # Restore saved jacks [S1]

def write_voxel_run(cfb, room, y, x_start, x_end, zoom_x, zoom_y, zoom_z, colour_mode, texture_mask, voxel_ops):
    # Replicate voxels or intervals of voxels according to ZoomX, ZoomY, ZoomZ registers [S1]
    for x in range(x_start, x_end):
        # Consult Colour Mode, Texture Mask, and Voxel_Ops registers to determine correct colour/operation [S1]
        # If Texture_Mask is enabled, write selectively according to the binary mask [S1]
        # If Voxel_Ops is enabled, perform a boolean operation between source and destination before placing in CFB [S1]
        cfb[y][x][room.z_min] = room.voxel_value
```

**Edge Cases and Pitfalls:**
*   **Zoom/Orient Effects:** The sequence by which $r$ is clipped is not the order of the input stream and can be drastically affected by $ZoomX, ZoomY, ZoomZ$, and $Orient$ registers [S1].
*   **Voxel Replication:** Voxels or intervals of voxels must be replicated according to the Zoom registers before writing runs [S1].
*   **Priority:** When reading a room, overlapping is ignored and priorities play no role in that process [S1]. When writing, higher priority rooms are not overwritten [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm involves sorting and iterating through primitives [S1]. The performance depends on the number of intersecting higher-priority rooms and the bounding box dimensions of the primitive [S1]. Sorting by $Z_{min}$ allows early termination of the search, making it less costly [S1].
*   **Memory Complexity:** Requires storage for `InterTable` and `Active Table` [S1].
*   **Strengths:** Efficiently handles occlusion by only processing visible segments [S1]. Suitable for low-level hardware implementation [S1].
*   **Limitations:** The clipping sequence is sensitive to register settings (Zoom, Orient), which can complicate debugging or prediction [S1].
*   **When to use:** When implementing a Voxel Frame Buffer processor with hardware support for scan-line clipping and priority-based occlusion [S1].

## Background
The algorithm was described in the context of the Voxblt Engine, a Voxel Frame Buffer Processor [S1]. It is a 3D generalization of the scan-line algorithm, adjusted for low-level processor implementation [S1]. It contrasts with Pike's algorithm, which operates at the window manager level and recursively subdivides windows [S1].

## Sources
[S1] The voxblt Engine: A Voxel Frame Buffer Processor, https://doi.org/10.2312/eggh/eggh88/085-102, fetched 2026-10-26

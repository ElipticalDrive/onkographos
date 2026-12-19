# Scan-line Clipping Algorithm

Also called: 3D Scan-line Clipping, CFB Clipping

## Overview
The Scan-line Clipping Algorithm is a 3D generalization of the classic scan-line algorithm designed for low-level hardware implementation to determine visible portions of a volume or room within a Voxel Frame Buffer (CFB) [S1]. It solves the problem of occlusion by ensuring that only visible segments of a primitive are written to the frame buffer, respecting a priority system where higher-priority rooms obscure lower-priority ones [S1]. Unlike window-manager level algorithms that recursively subdivide space into subrectangles, this method processes only the visible segments, leaving invisible sections to the application [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A primitive $r$ (room/figurine) with defined bounds ($X_{min}, X_{max}, Y_{min}, Y_{max}, Z_{min}, Z_{max}$), a priority value, and a list of all other rooms in the scene [S1].
*   **Output:** Updates to the CFB with voxel values for the visible portions of $r$ [S1].

**Data Structures:**
*   **CFB:** The 3D voxel grid storing color/depth data [S1].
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
def scanline_clipping(room_r, all_rooms):
    # 1. Initialize InterTable
    inter_table = [room for room in all_rooms 
                   if room.z_min <= room_r.z_max and room.z_max >= room_r.z_min and
                      room.y_min <= room_r.y_max and room.y_max >= room_r.y_min and
                      room.x_min <= room_r.x_max and room.x_max >= room_r.x_min and
                      room.priority > room_r.priority]
    inter_table.sort(key=lambda x: (x.z_min, x.y_min, x.x_min))
    
    # 2. Z-Scan Loop
    for z_scan in range(room_r.z_min, room_r.z_max + 1):
        # Remove primitives below z_scan
        inter_table = [room for room in inter_table if room.z_max >= z_scan]
        
        # Filter and sort primitives intersecting z_scan line
        active = [room for room in inter_table 
                  if room.y_min <= room_r.y_max and room.y_max >= room_r.y_min and
                     room.x_min <= room_r.x_max and room.x_max >= room_r.x_min]
        active.sort(key=lambda x: (x.y_min, x.x_min))
        
        # 3. Y-Scan Loop
        for y_scan in range(room_r.y_min, room_r.y_max + 1):
            if len(active) < 2:
                break
                
            left_prim = active[0]
            right_prim = active[1]
            right_bound = left_prim.x_max
            left_bound = right_prim.x_min
            
            # Clipping Loop
            while left_bound < right_bound and len(active) > 1:
                idx_right = active.index(right_prim)
                if idx_right + 1 >= len(active):
                    break
                right_prim = active[idx_right + 1]
                left_bound = right_prim.x_min
                
                idx_left = active.index(left_prim)
                if idx_right == idx_left + 1:
                    # Adjacent: write visible run
                    write_voxel_run(room_r, y_scan, right_bound, left_bound)
                    left_prim = right_prim
                    if idx_right + 2 < len(active):
                        right_prim = active[idx_right + 2]
                        left_bound = right_prim.x_min
                        right_bound = left_prim.x_max
                    else:
                        break
                else:
                    # Not adjacent: update RightBound
                    if right_prim.x_max > right_bound:
                        right_bound = right_prim.x_max
                    left_prim = right_prim

def write_voxel_run(room, y, x_start, x_end):
    # Replicate voxels according to ZoomX, ZoomY, ZoomZ registers [S1]
    for x in range(x_start, x_end):
        # Apply Mode Registers (Colour Mode, Texture Mask, Voxel_Ops) [S1]
        cfb[y][x][room.z_min] = room.color
```

**Edge Cases and Pitfalls:**
*   **Zoom/Orient Effects:** The sequence by which $r$ is clipped is not the order of the input stream and can be drastically affected by $ZoomX, ZoomY, ZoomZ$, and $Orient$ registers [S1].
*   **Voxel Replication:** Voxels or intervals of voxels must be replicated according to the Zoom registers before writing runs [S1].
*   **Priority:** Overlapping is ignored when reading a room, but priorities play no role in that process. When writing, higher priority rooms are not overwritten [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm involves sorting and iterating through primitives [S1]. The complexity depends on the number of intersecting rooms and the resolution of the scan-lines [S1]. The source notes that sorting by $Z_{min}$ allows stopping the search early, making it "less costly" [S1].
*   **Memory Complexity:** Requires storage for `InterTable` and `Active Table` [S1].
*   **Strengths:** Efficiently handles occlusion by only processing visible segments [S1]. Suitable for low-level hardware implementation [S1].
*   **Limitations:** The clipping sequence is sensitive to register settings (Zoom, Orient), which can complicate debugging or prediction [S1].
*   **When to use:** When implementing a Voxel Frame Buffer processor with hardware support for scan-line clipping and priority-based occlusion [S1].

## Background
The algorithm was described in the context of the Voxblt Engine, a Voxel Frame Buffer Processor [S1]. It is a 3D generalization of the scan-line algorithm, adjusted for low-level processor implementation [S1]. It contrasts with Pike's algorithm, which operates at the window manager level and recursively subdivides windows [S1].

## Sources
[S1] The voxblt Engine: A Voxel Frame Buffer Processor, https://doi.org/10.2312/eggh/eggh88/085-102, fetched 2026-10-26

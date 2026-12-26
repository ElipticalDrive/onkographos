# Dynamic Seeding Controller

Also called: Flow-Driven Seeding Strategy, Flow-Driven Seeding Strategy Controller, Pathline copying, Pathline reuse, SCAP Seeding Controller, Temporal and spatial seeding flexibilities

## Overview
The Dynamic Seeding Controller is a mechanism within the AUFLIC algorithm that governs seed distribution in a Single Cycle Advection Period (SCAP) to prevent redundant pathline copying or reuse while maintaining dense value scattering coverage [S1]. It decouples seed distribution from strict pixel-based image space and frame timing, using temporal and spatial flexibilities to release seeds along known pathlines, thereby reducing the number of seeds that require brute-force advection [S1]. It sets itself apart from static seeding strategies by dynamically balancing the trade-off between pathline reuse and advection to ensure a nearly constant frame rate and prevent computational cost fluctuations [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Velocity field data, the previous SCAP's saved pathlines, and the `NxtSema` array state from the previous SCAP [S1].
*   **Outputs:** Updated `CurSema` and `NxtSema` arrays for the current and next SCAPs, respectively; a set of pathlines (advected, reused, or copied) for rendering [S1].

**Data Structures:**
*   **CurSema:** A 2D boolean array matching the image resolution. Each element corresponds to a pixel. State is `True` (Open, allows seed release) or `False` (Closed, blocks seed release) [S1]. Determines whether a pathline is advected from scratch, reused and extended, or copied and truncated in the current SCAP [S1].
*   **NxtSema:** A 2D boolean array matching the image resolution. State is `True` (Open) or `False` (Closed) [S1]. Indicates whether a pathline generated in the current SCAP is saved for the next SCAP or deleted [S1].
*   **Pathline:** Stores the trajectory of a seed, including position, time, and integration history [G].

**Formulas:**
*   Not given in the sources.

**Parameters:**
*   **SCAP (Single Cycle Advection Period):** The duration of one full cycle of advection and rendering [S1].
*   **Fractional Time:** A small time offset past the beginning of a time step used for temporal flexibility [S1].
*   **Spatial Flexibility:** Allows seed release at an arbitrary position within a pixel rather than exactly at the pixel center [S1].

**Steps:**
1.  **Initialization:** When a SCAP begins, refresh the `CurSema` array by copying the values from the `NxtSema` array from the previous SCAP [S1]. Open all pixels in the `NxtSema` array (set all to `True`) to prepare for the next SCAP [S1].
2.  **Pathline Reuse (Inter-SCAP):** Iterate through pixels where `CurSema` is `Open`. If a pathline was saved from the previous SCAP for a pixel, retrieve the position the pathline passed through within a fractional time into the second time step of the previous SCAP [S1]. Release a new seed at exactly the same global time, but in the first time step of the current SCAP [S1]. This is **Pathline Reuse**. The new seed's trace is obtained by reusing the latter part of the known pathline from the previous SCAP, appended with integration over an additional time step [S1]. Mark the pixel in `CurSema` as `Closed` and `NxtSema` as `Open` [S1].
3.  **Pathline Advection and Copying (Intra-SCAP):** Scan image space in left-to-right, top-to-bottom order [S1]. For each pixel where `CurSema` is `Open`, check for existing pathlines (from reuse or previous advection) that pass near the current pixel's position [S1]. If found, apply **Pathline Copying**. This is an intra-SCAP operation where the seed's trace is used with minor corrections for other seeds subsequently released at several positions downstream along the same trace at fractional times shortly after the SCAP begins [S1]. The new seed travels through a different-length part of the same curve during the first time step of the SCAP, but synchronously runs through the same trace over the remaining time steps [S1]. Pathline copying applies whether the pathline was obtained by reuse or brute-force integration [S1]. Reserve several pixels in the opposite flow direction to enable pathline copying even in right-to-left or bottom-to-top flow areas [S1]. Mark the pixel in `CurSema` as `Closed` and `NxtSema` as `Open` [S1]. If no pathline is available, perform brute-force integration (advection) of a new pathline starting from an arbitrary position within the pixel [S1]. Mark `CurSema` as `Closed` and `NxtSema` as `Open` [S1].
4.  **Pathline Blocking and Deletion:** During advection or copying, if a pathline is blocked (e.g., by a boundary or termination condition), delete it [S1]. If a pathline is not blocked, it is saved for use in the next SCAP [S1]. If deleted, mark the corresponding pixel in `NxtSema` as `Closed` to prevent reuse in the next SCAP [S1].
5.  **Dynamic Update:** The `CurSema` and `NxtSema` arrays are dynamically updated as the SCAP runs to ensure no more than one seed is released from the same pixel in a SCAP [S1].

**Edge Cases and Pitfalls:**
*   Without the controller, many seeds might be released from the same pixel as more pathlines are copied and reused, while there might be no seeds released from other pixels in regions of divergence [S1].
*   Computational cost could severely fluctuate over SCAPs due to the trade-off between pathline reuse and advection [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structures
class Seed:
    def __init__(self, x, y, position, scap_index):
        self.x = x
        self.y = y
        self.position = position
        self.scap_index = scap_index

class Pathline:
    def __init__(self, seed, trajectory_points):
        self.seed = seed
        self.trajectory_points = trajectory_points
        self.is_blocked = False

def dynamic_seeding_controller(prev_nxt_sema, prev_saved_pathlines, velocity_field, image_width, image_height, scap_index):
    # Step 1: Initialization
    cur_sema = [row[:] for row in prev_nxt_sema] # Refresh CurSema with previous NxtSema
    nxt_sema = [[True] * image_width for _ in range(image_height)] # Open NxtSema for next SCAP
    current_pathlines = [] # Pathlines generated in this SCAP
    saved_for_next = {} # Pathlines to save for next SCAP

    # Step 2: Pathline Reuse (Inter-SCAP)
    for y in range(image_height):
        for x in range(image_width):
            if cur_sema[y][x]: # Pixel is Open
                if (x, y) in prev_saved_pathlines:
                    saved_pl = prev_saved_pathlines[(x, y)]
                    # Pathline Reuse: Get position from fractional time into second time step of previous SCAP
                    # Note: Exact fractional time is not specified in sources. [G]
                    reuse_position = saved_pl.get_position_at_fractional_time(0.1)
                    new_seed = Seed(x, y, reuse_position, scap_index)
                    # Trace = latter part of known pathline + integration over additional time step
                    # Standard numerical integration (e.g., RK4) is used. Not given in the sources. [G]
                    new_pl = Pathline(new_seed, []) 
                    current_pathlines.append(new_pl)
                    cur_sema[y][x] = False # Mark CurSema as Closed
                    nxt_sema[y][x] = True # Mark NxtSema as Open (to save for next SCAP)
                    saved_for_next[(x, y)] = new_pl

    # Step 3: Pathline Advection and Copying (Intra-SCAP)
    # Scan image space in left-to-right, top-to-bottom order
    for y in range(image_height):
        for x in range(image_width):
            if cur_sema[y][x]: # Pixel is Open
                copied = False
                # Check for Pathline Copying
                # Look for existing pathlines nearby. Sources do not specify the exact geometric search algorithm. [G]
                for existing_pl in current_pathlines:
                    if is_near_pixel(existing_pl, x, y):
                        # Pathline Copying: intra-SCAP operation
                        # New seed travels different-length part of same curve in first time step, synchronously runs same trace over remaining steps
                        copy_seed = Seed(x, y, existing_pl.seed.position, scap_index)
                        # Extracts trace with minor corrections. Not given in the sources. [G]
                        copy_pl = Pathline(copy_seed, existing_pl.trajectory_points)
                        current_pathlines.append(copy_pl)
                        cur_sema[y][x] = False # Mark CurSema as Closed
                        nxt_sema[y][x] = True # Mark NxtSema as Open
                        saved_for_next[(x, y)] = copy_pl
                        copied = True
                        break

                if not copied:
                    # Brute-force Advection
                    # Spatial flexibility: arbitrary position within pixel
                    advect_seed = Seed(x, y, (x + 0.5, y + 0.5), scap_index)
                    # Standard numerical integration (e.g., RK4) is used. Not given in the sources. [G]
                    advect_pl = Pathline(advect_seed, [])
                    if advect_pl.is_blocked:
                        # Pathline blocked: delete it
                        nxt_sema[y][x] = False # Mark NxtSema as Closed
                    else:
                        # Pathline not blocked: save for next SCAP
                        current_pathlines.append(advect_pl)
                        cur_sema[y][x] = False # Mark CurSema as Closed
                        nxt_sema[y][x] = True # Mark NxtSema as Open
                        saved_for_next[(x, y)] = advect_pl

    # Step 4: Dynamic Update & Return
    # Arrays are dynamically updated as SCAP runs to ensure no more than one seed per pixel per SCAP
    return cur_sema, nxt_sema, current_pathlines, saved_for_next

def is_near_pixel(pathline, x, y):
    # Geometric proximity check. Not given in the sources. [G]
    return False
```

## Operating characteristics
*   **Time Complexity:** The controller reduces the number of brute-force integrations by reusing and copying pathlines [S1]. The complexity depends on the number of pathlines that can be reused/copied versus those that must be advected [S1]. In regions of convergence, reuse and copying are frequent, reducing advection cost [S1]. In regions of divergence, advection is more frequent [S1].
*   **Memory Complexity:** Requires storage for `CurSema` and `NxtSema` arrays ($O(W \times H)$ where $W, H$ are image dimensions) and saved pathlines from the previous SCAP ($O(N)$ where $N$ is the number of pathlines) [S1].
*   **Measured Performance:** The method is reported to be 1 order-of-magnitude faster than static seeding strategies while maintaining high temporal-spatial coherence [S1].
*   **Strengths:** Prevents redundant pathline copying or reuse; maintains dense value scattering coverage; balances pathline reuse and advection to achieve a nearly constant frame rate; handles flow-aligned particles effectively [S1].
*   **Limitations:** Computational cost can fluctuate if the controller is not effective; requires careful implementation of pathline copying and reuse logic; spatial and temporal flexibilities may introduce slight inaccuracies if not handled precisely [S1].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The Dynamic Seeding Controller was introduced in the AUFLIC (Adaptive Unsteady Flow Line Integration) algorithm by Liu et al. in the paper "A Texture-Based Hardware-Independent Technique for Time-Varying Volume Flow Visualization" [S1]. It addresses the limitations of previous methods like UFLIC, which used intermittent seed release and strict pixel-based seeding, leading to performance fluctuations and reduced coherence [S1]. The controller provides adaptive, global, and organized control over seed placement, ensuring efficient and coherent visualization of unsteady flows [S1].

## Sources
[S1] A Texture-Based Hardware-Independent Technique for Time-Varying Volume Flow Visualization, http://www.zhanpingliu.org/VAUFLIC.pdf, fetched 2026-10-29

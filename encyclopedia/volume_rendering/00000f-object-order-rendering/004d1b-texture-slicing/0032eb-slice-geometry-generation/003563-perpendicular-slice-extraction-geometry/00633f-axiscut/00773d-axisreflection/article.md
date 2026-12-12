# AxisReflection


## Overview
AxisReflection is a geometry transformation filter that applies axis-aligned reflections to a hypertree grid to produce multiple images whose union forms a complete or symmetric shape without duplicating underlying data [S1, unofficial]. It is distinct from real data replication because it leverages the hypertree grid's structure-preserving paradigm to maintain negligible memory increase and execution time, making it suitable for large-scale AMR grids where memory constraints are critical [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ternary tree-based Adaptive Mesh Refinement (AMR) hypertree grid [S1, unofficial].
*   **Output:** A set of reflected hypertree grid instances whose union represents the target symmetric shape [S1, unofficial].

**Data Structures:**
The method operates on the internal structure of the hypertree grid, tracking leaves, trees, and Maximum Resident Set Size (RSS) in kiB [S1, unofficial].

**Parameters:**
*   **Number of reflections:** Typically 7 for completing a unit ball from a single octant [S1, unofficial].
*   **Reflection planes:** Axis-aligned planes passing through the center of the hypertree grid [S1, unofficial].

**Algorithm Steps:**
1.  **Define Bitmask:** Create a bitmask using a quadratic function to retain only those cells that are within or intersect a target shape (e.g., a truncated octant) [S1, unofficial].
2.  **Initial Octant:** Render or process the initial octant defined by the bitmask [S1, unofficial].
3.  **Successive Reflections:** Apply successive reflections across the defined axis-aligned planes passing through the grid center [S1, unofficial]. For a 3D cube/octant symmetry, 7 reflections are required to generate the remaining 7 octants from the initial one [S1, unofficial].
4.  **Union:** Union the reflected outputs with the initial octant to form the complete shape [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def axis_reflection(grid_cells, grid_center, num_reflections=7):
    # Step 1: Define bitmask using a quadratic function to retain cells within or intersecting a target shape (e.g., truncated octant)
    # [G] Evaluate quadratic function at cell centers; retain cells where value indicates inclusion
    mask = [quadratic_func(c['center']) for c in grid_cells]
    initial_octant = [c for c, m in zip(grid_cells, mask) if m]
    
    # Step 2 & 3: Apply successive reflections across axis-aligned planes passing through the grid center
    reflected_grids = [initial_octant]
    
    # For 3D octant symmetry, reflect across x, y, z axes iteratively
    for i in range(num_reflections):
        axis = ['x', 'y', 'z'][i % 3]
        reflected_cells = []
        for cell in reflected_grids[-1]:
            new_center = cell['center'].copy()
            new_center[axis] = grid_center[axis] - (cell['center'][axis] - grid_center[axis])
            reflected_cells.append({'center': new_center, 'data': cell['data']})
        reflected_grids.append(reflected_cells)
        
    # Step 4: Union the reflected outputs with the initial octant to form the complete shape
    # [G] Merge all grid instances into a single output structure
    return reflected_grids
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The bitmask definition must correctly handle cells intersecting the boundary of the target shape to ensure a complete union [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Execution Time:** Executing 7 reflections takes negligible time compared to octant creation or rendering [S1, unofficial]. This confirms the theoretical prediction that a correctly implemented reflection filter should have negligible execution time [S1, unofficial].
*   **Memory Footprint:** The memory footprint (RSS) for reflections is 45,172 kiB, which is identical to the leaf/tree counts of a single octant but vastly lower than real replication (359,392 kiB for octant*8) [S1, unofficial]. The memory increase is negligible compared to real replication, which scales commensurately with data size [S1, unofficial].

**Performance:**
*   In a test on a single core with a ternary tree-based AMR grid (5x5x6 root cells), the reflections resulted in an AMR mesh 8 times larger (over 1 million cells, 96.3% leaf cells) with negligible time and memory increase [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Structure-preserving, negligible memory increase, negligible execution time, suitable for large-scale AMR grids [S1, unofficial].
*   **Limitations:** Limited to axis-aligned reflections and symmetric shapes. Requires a hypertree grid structure [S1, unofficial].

**When to Use:**
*   Use AxisReflection when you need to visualize or analyze symmetric shapes from a partial representation (e.g., an octant) on large-scale AMR grids without incurring the memory cost of full data replication [S1, unofficial].

## Background
**Origin:**
AxisReflection is a native filter in the VTK (Visualization Toolkit) library, specifically designed for hypertree grids [S1, unofficial]. It was introduced as part of the Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry research [S1, unofficial].

**History and Development:**
The filter was developed to address the memory and performance limitations of real data replication for symmetric AMR grids [S1, unofficial]. It leverages the structure-preserving paradigm of hypertree grids to achieve efficient geometry transformations [S1, unofficial].

**Usage:**
It is used for structure-preserving geometry transformations on ternary tree-based AMR grids with bitmasks [S1, unofficial]. It is often used in conjunction with other filters like AxisCut and PlaneCutter for comprehensive AMR data analysis [S1, unofficial].

## Sources
[S1] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)

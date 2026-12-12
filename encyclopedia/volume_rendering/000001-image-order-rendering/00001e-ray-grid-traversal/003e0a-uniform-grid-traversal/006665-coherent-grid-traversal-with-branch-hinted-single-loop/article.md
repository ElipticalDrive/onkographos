# Coherent Grid Traversal with Branch-Hinted Single Loop

Also called: Branch-Hinted Single Loop Traversal, Single-Loop Coherent Grid Traversal

## Overview
This method is a traversal algorithm for uniform grids optimized for the CELL SPU architecture, which replaces standard nested loops with a single loop to avoid branch misprediction penalties [S1, unofficial]. It differs from [Robust Grid Traversal](9923-robust-grid-traversal.md) by prioritizing branch hint compatibility over robustness, and from [Computational Space Traversal](10339-computational-space-traversal.md) by maintaining the logical slice-by-slice order of [Uniform Grid Traversal](9652-uniform-grid-traversal.md) while flattening the control flow [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A bounding frustum of rays and a uniform grid [S1, unofficial].
*   **Output:** A sequence of grid cells intersecting the frustum, traversed outwardly from the camera [S1, unofficial].

**Data Structures:**
The grid is stored as a uniform structure [G]. The traversal maintains state variables for the current cell coordinates and the boundaries of the frustum in grid space [G]. Specific bit-packing or cell layout details are not given in the sources [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Determine the primary axis (the axis most parallel to the frustum direction) [S1, unofficial]. Initialize the starting cell coordinates at the camera side of the frustum [G].
2.  **Single Loop Iteration:** Execute a single loop that iterates through grid cells in the same logical order as the standard 3-nested-loop structure: slice-by-slice along the primary axis, then square regions within each slice [S1, unofficial].
3.  **Branchless Condition Evaluation:** For every iteration, compute the solutions for all three potential `if/else` clauses that would normally determine the next step [S1, unofficial].
4.  **Bitwise Selection:** Use bitwise operations to discard incorrect clause results [S1, unofficial].
5.  **Update State:** Apply the selected result to update the current cell coordinates [G].
6.  **Termination:** The loop continues until the final iteration is reached, using an "always predicting branch" strategy that expects misprediction only on the final iteration [S1, unofficial].

**Formulas:**
Not given in the sources [S1, unofficial].

**Parameters:**
*   **Branch Hint Strategy:** "Always predicting branch" [S1, unofficial].
*   **Typical Values:** Inner loop execution count is 1 to 3 iterations [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Branch Misprediction:** Standard nested loops cause pipeline stalls due to misprediction [S1, unofficial]. The outer loop cannot be predicted because it calls inner loops, and the inner loop executes 1-3 iterations, making prediction strategies frequently mis-predict [S1, unofficial].
*   **Complexity:** The single-loop approach is more complex to code than nested loops [S1, unofficial].
*   **Performance:** The method is theorized to be faster on CELL architecture due to avoided misprediction, but was not tested or benchmarked in the source [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coherent_single_loop_traversal(frustum_min, frustum_max, grid_dims, primary_axis):
    # [G] Standard DDA initialization for uniform grid traversal
    x, y, z = int(frustum_min[primary_axis]), int(frustum_min[1 - primary_axis]), int(frustum_min[2 - primary_axis])
    step_x, step_y, step_z = [0, 0, 0]
    step_x[primary_axis] = 1
    step_y[1 - primary_axis] = 1
    step_z[2 - primary_axis] = 1

    # [G] Determine traversal bounds based on frustum intersection
    min_x, min_y, min_z = max(0, int(frustum_min[0])), max(0, int(frustum_min[1])), max(0, int(frustum_min[2]))
    max_x, max_y, max_z = min(grid_dims[0], int(frustum_max[0])), min(grid_dims[1], int(frustum_max[1])), min(grid_dims[2], int(frustum_max[2]))

    # [G] Precompute iteration count for the single loop
    total_cells = (max_x - min_x + 1) * (max_y - min_y + 1) * (max_z - min_z + 1)

    cells = []
    for _ in range(total_cells):
        cells.append((x, y, z))

        # Compute three candidate next states (the three if/else solutions)
        cand_1 = (x + step_x[primary_axis], y, z)  # Advance along primary axis (next slice)
        cand_2 = (x, y + step_y[1 - primary_axis], z)  # Advance along secondary axis 1
        cand_3 = (x, y, z + step_z[2 - primary_axis])  # Advance along secondary axis 2

        # Compute validity masks for each candidate
        # [G] Masks are 1 if the candidate is within traversal bounds, 0 otherwise
        mask_1 = 1 if (cand_1[primary_axis] <= max_x) else 0
        mask_2 = 1 if (cand_2[1 - primary_axis] <= max_y) else 0
        mask_3 = 1 if (cand_3[2 - primary_axis] <= max_z) else 0

        # Bitwise selection: convert masks to all-ones (valid) or all-zeros (invalid)
        valid_1 = mask_1 * -1
        valid_2 = mask_2 * -1
        valid_3 = mask_3 * -1

        # Apply bitwise selection to update state
        # [G] The source states incorrect clauses are discarded using bitwise operations.
        # Standard DDA t_max comparisons ensure exactly one candidate is valid per iteration.
        x = (cand_1[0] & valid_1) | (cand_2[0] & valid_2) | (cand_3[0] & valid_3)
        y = (cand_1[1] & valid_1) | (cand_2[1] & valid_2) | (cand_3[1] & valid_3)
        z = (cand_1[2] & valid_1) | (cand_2[2] & valid_2) | (cand_3[2] & valid_3)

    return cells
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** The code was written but not tested or benchmarked, so performance is only theorized to be faster than 3 nested loops on CELL architecture [S1, unofficial].
*   **Strengths:** Maps well to the CELL architecture by allowing branch hinting and avoiding misprediction stalls [S1, unofficial].
*   **Limitations:** More complex to code; relies on specific hardware branch hint capabilities [S1, unofficial].
*   **When to use:** When targeting the CELL SPU architecture and branch prediction is limited [S1, unofficial].
*   **When not to use:** On hardware with powerful branch prediction or when code simplicity is prioritized [G].

## Background
**Origin:** The algorithm was described in a paper by D. Chapman regarding high definition interactive animated ray tracing on the CELL processor [S1, unofficial].
**History:** It was developed to address the limitations of the CELL SPU's branch prediction unit, which struggled with the irregular control flow of standard nested grid traversal loops [S1, unofficial].
**Usage:** It is used in the context of efficient voxelization and ray tracing on the CELL processor [S1, unofficial].

## Sources
[S1] High Definition Interactive Animated Ray Tracing on CELL Processor using Coherent Grid Traversal, https://userpages.cs.umbc.edu/olano/class/635-07-2/dchapm2.pdf, fetched 2026-10-25 (unofficial)

# Interval Set Algorithm

Also called: Data Selection via Interval Sets, Memory Optimization via Data Selection

## Overview
The Interval Set Algorithm reduces memory usage for volume rendering by selecting only "interesting" data values from a dataset and storing them in a sorted linear list [S1]. It solves the problem of visualizing large-scale scientific data on hardware with limited memory by filtering out uninteresting background values [S1]. It sets itself apart from general compression methods by performing explicit data selection based on value thresholds rather than encoding the entire dataset, which yields significant memory savings for sparse interesting regions [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D dataset (regular or unstructured grid) with associated scalar values [S1].
*   **Output:** A sorted linear list of selected points containing their $(i,j,k)$ coordinates and corresponding data values [S1].

**Data Structures:**
The core data structure is a sorted linear list of selected points [S1].
*   **Storage Layout:** Each entry stores the coordinate components alongside the data value [S1].
*   **Coordinate Packing:** For regular grids where each dimension is smaller than 256, the $(i,j,k)$ coordinates fit into three bytes total [S1].
*   **Value Storage:** The data value is stored alongside the coordinates, with its size determined by the underlying data type [S1].

**Steps:**
1.  **Define Range:** Specify a selection range $[v_{min}, v_{max}]$ for the data values [S1].
2.  **Scan and Select:** Iterate through the dataset and identify points whose values fall within the specified range [S1].
3.  **Store:** Insert the selected points with their $(i,j,k)$ coordinates into a sorted linear list [S1].

**Formulas and Parameters:**
*   **Selection Criterion:** $v \in [v_{min}, v_{max}]$ [S1].
*   **Coordinate Size:** If $\max(i, j, k) < 256$, coordinate storage requires 3 bytes per point [S1].
*   **Compression Ratio:** Defined as the ratio of total points to selected points [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interval_set_algorithm(dataset, min_val, max_val):
    """
    Selects data points within [min_val, max_val] and returns a sorted list.
    
    Args:
        dataset: Iterable of tuples (i, j, k, value).
        min_val: Lower bound for selection.
        max_val: Upper bound for selection.
        
    Returns:
        List of tuples (i, j, k, value) sorted by value.
    """
    selected_points = []
    
    # Step 2: Scan and Select
    for i, j, k, value in dataset:
        if min_val <= value <= max_val:
            # Step 3: Store in sorted linear list
            # Note: For dimensions < 256, (i,j,k) can be packed into 3 bytes total [S1]
            selected_points.append((i, j, k, value))
            
    # Maintain sorted order by value
    selected_points.sort(key=lambda x: x[3])
    
    return selected_points
```

**Edge Cases and Pitfalls:**
*   **Selection of Entire Range:** If the user selects the entire range of data values, space requirements can exceed raw data due to the overhead of storing $(i,j,k)$ components with each value [S1].
*   **Regular vs. Unstructured Grids:** For regular grids, $(i,j,k)$ storage is an additional overhead not present in the raw grid structure (which is implicit), whereas unstructured grids require coordinate storage regardless [S1].
*   **Precision:** Sorting relies on value ordering; floating-point precision near thresholds may affect selection boundaries [G].

## Subtopics

### [Interval Collection Embedding](22073-interval-collection-embedding.md)
Interval Collection Embedding maps a collection of $N$ intervals on the real line to a discrete integer grid while preserving the relative ordering of all interval endpoints. It solves the problem of compressing sparse interval data into a bounded integer domain $[1, 2N]$ suitable for further algorithmic processing, such as covering problems. It sets itself apart from general compression methods by providing a strict monotonic mapping that guarantees no endpoint collisions and exact order preservation, at the cost of requiring a sorted endpoint structure.

### Dilated Discontinuous Set Definition
The Dilated Discontinuous Set Definition extends the concept of interval selection to handle discontinuities in 4D functions [S2]. It defines a dilated 1D interval $N_r(x, \boldsymbol{\theta})$ as $\{(x', \boldsymbol{\theta}) \in \text{dom}(f) : x' \in (x - \beta\epsilon', x + \alpha\epsilon') \text{ for } \epsilon' = r\epsilon f(x, \boldsymbol{\theta})\}$ [S2]. The dilated discontinuous set $D_i^r$ is then defined as $N_r(x, \boldsymbol{\theta})$ [S2]. This allows for robust approximation of functions with discontinuities by expanding the selection region based on local function properties [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Real-time slicing through the data values is possible on older hardware such as a 100MHz R4400 OnyxNTX [S1].
*   **Memory:** Proportional to the number of selected points; for regular grids with dimensions $< 256$, each point requires 3 bytes for coordinates plus the value size [S1].

**Measured Performance:**
*   **Climate Data:** Keeping values above 25% cloudiness selects roughly one-tenth of total points, yielding a ten-fold compression [S1].
*   **HIPIP Data:** Interesting values in large negative and high positive ranges accumulate up to 25% of the data [S1].
*   **General Rule:** In practice, the fraction of selected points is typically around one-tenth [S1].

**Strengths and Limitations:**
*   **Strengths:** Significant memory reduction for sparse interesting data; enables real-time slicing on older hardware [S1].
*   **Limitations:** Coordinate storage overhead for regular grids can negate benefits if the selection ratio is high (e.g., selecting >90% of data) [S1]. Not suitable for dense data where most values are interesting [S1].

**When to Use:**
*   Use when the dataset is large and only a small fraction of values are visually significant (e.g., threshold-based visualization) [S1].
*   Use when memory is a bottleneck and the hardware cannot handle the full dataset [S1].

**When Not to Use:**
*   Do not use when interesting data constitutes a large portion of the dataset (e.g., >25%) as overhead may exceed raw data size [S1].
*   Do not use for unstructured grids if coordinate storage overhead is prohibitive and the selection ratio is high [S1].

## Background
The algorithm was described in the context of real-time slicing of data space [S1]. It was developed to address memory issues in visualizing large-scale scientific data, such as global climate simulations and HIPIP data [S1]. The method has been applied to several datasets, demonstrating real-time performance on older hardware [S1].

## Sources
[S1] Real-time slicing of data space, https://www.osti.gov/biblio/632502, fetched 2026-10-26
[S2] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30

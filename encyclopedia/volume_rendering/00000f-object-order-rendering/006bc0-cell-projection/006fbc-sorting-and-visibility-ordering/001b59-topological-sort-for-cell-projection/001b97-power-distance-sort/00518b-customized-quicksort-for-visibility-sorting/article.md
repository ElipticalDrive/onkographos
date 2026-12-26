# Customized Quicksort for Visibility Sorting
Also called: Customized Quicksort

## Overview
This method sorts volume rendering cells by tangential distance to their circumscribing spheres using a customized quicksort algorithm [S1, unofficial]. It outperforms generic library routines like `qsort()` by 75% to 89% through optimized handling of the specific coupled data structures required for visibility ordering [S1, unofficial].

## How it works
**Inputs:**
- An array of tetrahedral cells, each associated with a tangential squared distance to its circumscribing sphere and a unique tetrahedral index [S1, unofficial].

**Outputs:**
- The same array sorted in ascending order by tangential squared distance [S1, unofficial].

**Data Structures:**
- Each element stores two values: the tangential squared distance as a `float` and the tetrahedral index as an integer [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Assign each cell its tangential squared distance to the circumscribing sphere and its index [S1, unofficial].
2. **Partitioning:** Select a pivot element based on the tangential squared distance [G]. Rearrange elements so those with smaller distances precede the pivot and larger distances follow it [G].
3. **Swapping:** When exchanging elements during partitioning, move both the tangential squared distance and the tetrahedral index simultaneously to maintain their coupling [S1, unofficial].
4. **Recursion:** Recursively apply the partitioning step to the left and right sub-arrays until the entire array is sorted [G].

**Formulas:**
- Let $d^2$ denote the tangential squared distance to the circumscribing sphere for a given cell [S1, unofficial]. Sorting is performed by comparing $d^2$ values.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def customized_quicksort(cells, low, high):
    """Sorts the cells array in-place based on the 'dist' field."""
    if low < high:
        pivot_idx = partition(cells, low, high)
        customized_quicksort(cells, low, pivot_idx - 1)
        customized_quicksort(cells, pivot_idx + 1, high)

def partition(cells, low, high):
    """Partitions the array such that elements with dist <= pivot.dist are on the left."""
    pivot_dist = cells[high].dist
    i = low - 1
    for j in range(low, high):
        if cells[j].dist <= pivot_dist:
            i += 1
            cells[i], cells[j] = cells[j], cells[i]
    cells[i + 1], cells[high] = cells[high], cells[i + 1]
    return i + 1
```
The source does not provide pseudocode, so this implements the standard quicksort algorithm adapted to swap the two required fields [G].

**Parameters and Edge Cases:**
- **Pivot Selection:** The proper choice of pivots gives an efficient sorting of sorted and nearly sorted lists [S1, unofficial].
- **Precision:** Not given in the sources.
- **Degenerate Input:** Not given in the sources.

## Subtopics

### [View Coherence Optimization](14507-view-coherence-optimization.md)
Accelerates visibility sorting in volume rendering by reusing the sorted order from the previous frame to initialize the current frame's sort, exploiting the fact that small viewpoint changes result in nearly sorted data. Unlike methods that sort every list from scratch, it locally reorders previous frame’s depth lists based on current view changes, significantly reducing the computational work required for sorting. This approach is particularly effective when combined with smaller viewpoint changes, which maintain high coherence between frames.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Provides a 75% to 89% improvement over the C library utility `qsort()` [S1, unofficial]. The sorting rate varies between 600,000 to 2 million cells per second depending on the hardware and scene [S1, unofficial].
- **Strengths:** High efficiency due to optimized data movement (moving only two values: float and int) and avoidance of generic sorting overhead [S1, unofficial].
- **Limitations:** Not guaranteed to produce accurate visibility ordering unless the mesh is a Delaunay triangulation (inherited from the underlying Power Distance Sort method) [Parent](1060-power-distance-sort.md).

## Background
This method is described in the context of unstructured volume rendering, specifically for sorting tetrahedral cells based on tangential distances to circumscribing spheres, a technique originally proposed by Cignoni et al. and Karasick et al. [S1, unofficial]. The customized quicksort was developed to overcome the inefficiencies of generic sorting routines when handling the specific data structures required for this visibility sorting task [S1, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)

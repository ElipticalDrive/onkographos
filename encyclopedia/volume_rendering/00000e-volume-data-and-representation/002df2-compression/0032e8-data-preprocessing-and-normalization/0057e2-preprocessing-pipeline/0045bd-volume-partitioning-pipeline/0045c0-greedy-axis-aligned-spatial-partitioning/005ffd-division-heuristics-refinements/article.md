# Division Heuristics Refinements

## Overview
Division Heuristics Refinements are minor algorithmic optimizations applied to spatial partitioning to improve load-balancing accuracy during volume data subdivision [S1, unofficial]. These refinements address approximation errors inherent in linear division schemes by introducing binary search for cut location, recursive load recalculation, and multi-array workload tracking [S1, unofficial].

## How it works
**Inputs:** A spatial region, a set of work items (e.g., triangles or volume primitives), and a chosen split axis [S1, unofficial].
**Outputs:** A split position along the axis and two resulting sub-regions with updated workload estimates [S1, unofficial].

**Data Structures:**
- **Workload Arrays:** Multiple arrays store the workload contributions of individual items to improve approximation accuracy [S1, unofficial].

**Steps:**
1. **Binary Search for Cut:** Divide the region using a binary search to speed up the division process [S1, unofficial].
2. **Recursive Load Recalculation:** Re-calculate the work load for each region after each division is done in order to reduce approximation errors [S1, unofficial].
3. **Recursive FIND-DIVISION:** Use recursion in the `FIND-DIVISION` procedure in order to avoid cumulative errors introduced by the linear division [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def find_division(region_min, region_max, items, axis):
    low = region_min[axis]
    high = region_max[axis]
    # Binary search to find optimal split position
    while high - low > 1e-6:
        mid = (low + high) / 2.0
        left_work = 0.0
        right_work = 0.0
        for item in items:
            if item.pos[axis] < mid:
                left_work += item.workload_contributions[axis]
            else:
                right_work += item.workload_contributions[axis]
        if left_work < right_work:
            low = mid
        else:
            high = mid
    split_pos = (low + high) / 2.0
    # Re-calculate workload for each region after division
    left_work = 0.0
    right_work = 0.0
    for item in items:
        if item.pos[axis] < split_pos:
            left_work += item.workload_contributions[axis]
        else:
            right_work += item.workload_contributions[axis]
    left_min = list(region_min)
    left_max = list(region_max)
    left_max[axis] = split_pos
    right_min = list(region_min)
    right_max = list(region_max)
    right_min[axis] = split_pos
    return split_pos, (left_min, left_max, left_work), (right_min, right_max, right_work)
```

**Edge Cases and Pitfalls:**
- Not given in the sources.

## Subtopics

### [Recursive Heuristic](18040-recursive-heuristic.md)
The Recursive Heuristic is a load-balancing strategy for parallel volume rendering that recursively partitions the image plane into smaller rectangular regions until each processor manages a single region. It serves as a general superset of simpler 1D horizontal and vertical division schemes, dynamically choosing between horizontal and vertical cuts at each recursion level to optimize load balance. Unlike fixed-axis partitioning, it adapts the division orientation based on the computed load distribution, offering greater scalability flexibility at the cost of increased data exchange and loss of scanline coherency.

## Operating characteristics
- **Performance Impact:** These refinements do not significantly affect the overall runtime or results of the algorithm compared to earlier rasterization-stage refinements [S1, unofficial].

## Background
These refinements were proposed in the context of parallel volume rendering and spatial partitioning for load balancing [S1, unofficial]. They represent minor but practical improvements to division heuristics [S1, unofficial].

## Sources
[S1] ;Г, ,1:. 'i f ,3 Ψ |'̂*i, ̂ t ѴУ t ̂ -.̂ 'j f'\ ' ‘'̂ '· îM. Vl ■I ·' !■' Í; 1 ! é .1 li ifi; .· ̂'■ '’(■H ' ■'“' ’"ΐ ΐ'-ΐ ...., https://repository.bilkent.edu.tr/server/api/core/bitstreams/a7dc03c6-3640-4028-b1b3-d6296aa2d23c/content, fetched 2026-10-30 (unofficial)

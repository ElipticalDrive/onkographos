# Region Nesting Merge

Also called: MergeRegion

## Overview
Region Nesting Merge is a helper procedure for topological ray operations that removes inner regions from a ray's sample list by tracking nesting depth based on normal direction [S1]. It serves as the core filtering mechanism within [Ray Union](13990-ray-union.md) and [Ray Subtraction](14029-ray-subtraction.md) [S1].

## How it works
Region Nesting Merge processes a sorted list of ray samples to eliminate nested volumes [S1]. It assumes the input list is sorted by distance along the ray and that each sample possesses a normal vector [S1].

**Inputs and Outputs:**
*   **Input:** A ray $R$ containing a sample list $R.list$ and a direction vector $R.direction$ [S1].
*   **Output:** The same ray $R$, with $R.list$ replaced by a filtered list $T$ containing only the outermost boundaries [S1].

**Data Structures:**
*   **Sample:** Contains a normal vector $s.normal$ [S1].
*   **Ray:** Contains $R.direction$ and $R.list$ [S1].

**Algorithm Steps:**
1. Initialize a nesting counter $level = 0$ and an empty output list $T$ [S1].
2. Iterate through each sample $s$ in the sorted input list $R.list$ [S1].
3. Compute the dot product $d = \text{Dot}(s.normal, R.direction)$ [S1].
4. If $d < 0$ (normal points against the ray direction, indicating an entering boundary): decrement $level$ by 1; if $level == 0$, append $s$ to $T$ [S1].
5. Else (normal points with or perpendicular to the ray direction, indicating a leaving boundary): if $level == 0$, append $s$ to $T$; increment $level$ by 1 [S1].
6. Replace $R.list$ with $T$ [S1].

**Formulas:**
*   $d = \text{Dot}(s.normal, R.direction)$ determines whether a sample boundary is entered or left relative to the ray traversal [S1].

**Parameters:**
*   $R.direction$: The direction vector of the ray [S1].
*   $s.normal$: The normal vector of the sample [S1].

**Edge Cases and Pitfalls:**
*   **Sorting:** The algorithm requires $R.list$ to be sorted by distance along the ray; the parent [Ray Union](13990-ray-union.md) explicitly sorts the merged list before calling this procedure [S1].
*   **Normal Consistency:** Correctness depends on consistent normal orientation; [Ray Subtraction](14029-ray-subtraction.md) inverts normals of subtracted geometry before merging to ensure proper nesting identification [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def MergeRegion(R):
    level = 0
    T = []
    for s in R.list:
        d = dot(s.normal, R.direction)
        if d < 0:
            level = level - 1
            if level == 0:
                T.append(s)
        else:
            if level == 0:
                T.append(s)
            level = level + 1
    R.list = T
```

## Subtopics

### [Ray Subtraction](14029-ray-subtraction.md)
A boolean operation that removes material from a target ray by inverting the source ray's sample normals before merging, relying on Region Nesting Merge to eliminate the resulting inner volumes.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of samples, as it performs a single linear pass through the sorted list [G].
*   **Memory Complexity:** $O(N)$ in the worst case, as it allocates a new list $T$ [G].
*   **Strengths:** Efficiently cleans up topological artifacts from union and subtraction operations by filtering nested boundaries [S1].
*   **Limitations:** Requires pre-sorted data and consistent normal vectors [S1]. It does not handle complex self-intersections that violate the simple nesting assumption without additional preprocessing [G].
*   **When to use:** After merging sample lists from multiple primitives to ensure the resulting ray list represents a valid, non-overlapping volume [S1].

## Background
Region Nesting Merge was introduced as a helper procedure for ray union and subtraction operations in sculpting applications [S1]. It relies on the topological property that nested regions can be distinguished by the direction of their boundary normals relative to the ray traversal [S1].

## Sources
[S1] Detail sculpting using cubical marching squares, https://doi.org/10.1145/1152399.1152402, fetched 2026-11-06

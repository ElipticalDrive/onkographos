# Construction and Update of Importance Segments


## Overview
This method constructs and maintains a compact, piecewise-constant representation of the importance function $\tilde{k}(t)$ along a ray by merging newly sampled points with an existing list of segments [S1]. It solves the problem of efficiently updating the importance sampling distribution during rendering without storing every individual sample, thereby reducing memory usage and accelerating the binary search required for sampling [S1]. It differs from naive accumulation by actively discarding redundant samples and splitting segments when importance values change, ensuring the data structure remains a refined approximation of the true importance function [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A sorted list of existing segments `list` of size $n$, a new candidate sample `cand` (containing position $t_{cand}$ and importance $k_{cand}$), and a user-defined merge distance threshold $d$ [S1].
*   **Output:** The updated `list` of segments, and a flag indicating if the candidate was processed or needs later processing (specifically, `null` if processed, or an index if deferred) [S1].

**Data Structures**
Each segment $A_i$ in the list is defined by:
*   $t_i$: The start position of the segment.
*   $l_i$: The length of the segment.
*   $k_i$: The constant importance value for the segment.
*   $K_i$: The accumulated integral of importance up to the end of this segment (or the start of the next) [S1].

The list is sorted by position $t_i$. The merge distance threshold $d$ determines if two samples are considered "close enough" to form or extend a segment [S1].

**Algorithm Steps**
The update process merges the new candidate into the existing list using four merge rules [S1]:

1.  **Empty List:** If the list is empty ($n=0$), insert the candidate as the first segment and return [S1].
2.  **Same Importance, Close Proximity (Extension):** If the new candidate `cand` has the same importance value as the last segment in the list (`curr`), and the distance between the end of `curr` ($t_{curr} + l_{curr}$) and the start of `cand` ($t_{cand}$) is less than $d$, extend the last segment [S1]. Set the end of `curr` to the end of `cand` ($t_{curr} + l_{curr} \leftarrow t_{cand} + l_{cand}$) [S1].
3.  **Same Importance, Internal (Discard):** If two existing samples form a segment (distance $< d$) and have the same importance value as the new candidate `cand`, and `cand` lies strictly between them ($t_i < t_{cand} < t_{i+1}$), discard `cand` [S1].
4.  **Different Importance, Internal (Split):** If the new candidate `cand` lies on an existing segment $[t_i, t_{i+1}]$ but has a different importance value, store `cand` and split the segment $[t_i, t_{i+1}]$ into two new segments at the location of `cand` [S1].
5.  **Otherwise (Insert):** If none of the above conditions are met, insert the new segment into the list [S1].

**Integral Computation**
Along with merging, the algorithm precomputes the integral $K_i$ for each segment $A_i$ [S1]:
*   For unsampled regions between segments, the importance is approximated as the mean of the two surrounding segments' importance values: $k_{gap} = \frac{k_i + k_{i+1}}{2}$ [S1].
*   For empty regions at the beginning and end of the ray, the border importance is assumed to be 0 [S1].
*   Integrals are accumulated for each segment and empty region, and the result is stored in the next segment $A_{i+1}$ [S1].

**Pseudocode**
The following Python-like pseudocode implements the insertion logic described in Algorithm 1 of [S1]. It assumes `list` is a list of segment objects with attributes `importance`, `left()` (start position), and `right()` (end position).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_importance_segments(list, cand, d):
    """
    Updates the list of importance segments with a new candidate.
    
    Args:
        list: List of existing segment objects.
        cand: Candidate segment object with 'importance', 'left()', 'right()'.
        d: Merge distance threshold.
        
    Returns:
        None if processed, or an index if deferred (simplified to None for this implementation).
    """
    n = len(list)
    
    # Rule 1: Empty list
    if n == 0:
        list.append(cand)
        return None

    curr = list[n - 1]
    
    # Rule 2: Same importance and close proximity -> Extend
    if curr.importance == cand.importance:
        if cand.left() - curr.right() < d:
            curr.right(cand.right())
            return None

    # Rule 3: Same importance, internal -> Discard
    # Check if cand lies between two existing segments that form a segment
    for i in range(n - 1):
        seg_i = list[i]
        seg_next = list[i + 1]
        # Distance between starts of consecutive segments < d
        if seg_next.left() - seg_i.left() < d and seg_i.importance == seg_next.importance:
            if seg_i.left() < cand.left() < seg_next.left() and cand.importance == seg_i.importance:
                return None  # Discard cand

    # Rule 4: Different importance, internal -> Split
    for i in range(n):
        seg = list[i]
        if seg.left() <= cand.left() < seg.right():
            if cand.importance != seg.importance:
                # Split segment into two: [seg.left, cand.left] and [cand.left, seg.right]
                new_seg1 = create_segment(seg.left(), cand.left(), seg.importance)
                new_seg2 = create_segment(cand.left(), seg.right(), cand.importance)
                list[i] = new_seg1
                list.insert(i + 1, new_seg2)
                return None

    # Rule 5: Otherwise -> Insert
    insert_pos = 0
    for i in range(n):
        if cand.left() < list[i].left():
            insert_pos = i
            break
        else:
            insert_pos = i + 1
    list.insert(insert_pos, cand)
    return None

def create_segment(start, end, importance):
    """Helper to create a segment object."""
    class Segment:
        def __init__(self, start, end, importance):
            self.start = start
            self.end = end
            self.importance = importance
            self.length = end - start
        
        def left(self):
            return self.start
        
        def right(self):
            return self.end
            
        def right(self, val):
            self.end = val
            self.length = val - self.start
            
    return Segment(start, end, importance)

def compute_integrals(list):
    """
    Precomputes accumulated integrals K_i for each segment.
    Follows the rule: approximate gaps as mean importance, borders as 0.
    """
    n = len(list)
    if n == 0:
        return
    
    # Border importance at start is 0
    prev_importance = 0.0
    
    for i in range(n):
        seg = list[i]
        # Gap before this segment (if not first)
        if i > 0:
            gap_start = list[i-1].right()
            gap_end = seg.left()
            gap_len = gap_end - gap_start
            if gap_len > 0:
                gap_importance = (prev_importance + seg.importance) / 2.0
                seg.K = prev_importance + gap_importance * gap_len
            else:
                seg.K = prev_importance
        else:
            seg.K = 0.0
            
        # Integral over the segment itself
        seg.K += seg.importance * seg.length
        prev_importance = seg.importance
        
    # Border importance at end is 0 (handled implicitly for next ray or final accumulation)
```

**Parameters**
*   **Merge distance threshold $d$:** A user-defined threshold. If the distance between two samples is less than $d$, they are considered close enough to provide a sufficient approximation, and redundant samples of the same importance are omitted [S1].

**Edge Cases and Pitfalls**
*   **Precision:** The comparison `cand.left() - curr.right() < d` relies on floating-point arithmetic. Care must be taken with boundary conditions where samples are exactly at distance $d$ [S1].
*   **Empty Regions:** The assumption of 0 importance at ray boundaries and mean importance in gaps is a simplification that may introduce bias in regions with sharp importance gradients [S1].
*   **Degenerate Input:** If the list is empty, the first sample is always inserted [S1].

## Operating characteristics
*   **Time Complexity:** The insertion involves a linear scan of the list to find the correct position or check for splits, resulting in $O(n)$ time per update, where $n$ is the number of segments [S1].
*   **Memory Complexity:** The data structure stores only the segments, not every sample, leading to significant memory savings compared to storing all samples [S1].
*   **Strengths:** Reduces memory footprint; accelerates sampling via binary search on the accumulated integrals [S1].
*   **Limitations:** The approximation of unsampled regions using mean importance may be inaccurate for highly variable importance functions [S1].
*   **When to Use:** When rendering participating media with varying importance and a compact data structure is required [S1].
*   **When Not to Use:** When the importance function is extremely complex and requires high-fidelity sampling without approximation [S1].

## Background
This method is part of the "View-Dependent Visibility Optimization for Monte Carlo Volume Visualization" framework [S1]. It was developed to optimize the sampling process in volume rendering by maintaining a compact representation of the importance function along rays [S1]. The approach builds on the concept of importance sampling, where samples are concentrated in regions of high contribution to the final image [S1].

## Sources
[S1] View‐Dependent Visibility Optimization for Monte Carlo Volume Visualization, https://doi.org/10.1111/cgf.70064, fetched 2026-11-05

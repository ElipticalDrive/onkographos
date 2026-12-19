# Initial Upper Bound Estimation


## Overview
Initial Upper Bound Estimation is a heuristic sampling process that computes a tight initial upper bound to prune BVH-tree traversal during distance field computation [S1]. It differs from standard BVH traversal [Bounding Volume Hierarchy (BVH) Traversal](18487-bounding-volume-hierarchy-bvh-traversal.md) by establishing a pruning threshold before traversal begins, and from [BVH-Based Distance Field Computation with Heuristic Initialization](15459-bvh-based-distance-field-computation-with-heuristic-initiali.md) by explicitly evaluating the performance trade-off between sampling cost and traversal gain [S1].

## How it works
**Inputs and outputs:**
- Inputs: A set of $N$ sample points sampled from the approximated isosurface, and a BVH tree [S1].
- Outputs: An initial upper bound used to prune branches during traversal [S1].

**Data structures:**
- Not given in the sources.

**Steps:**
1. Sample a fixed number of points from the approximated surface [S1].
2. Compute an initial upper bound from these points [S1].
3. Use the bound to prune BVH traversal; if zero samples, traversal examines until the first leaf is reached [S1].
4. As sample count increases, estimation time rises linearly while traversal time falls rapidly, then slowly approaches a minimum [S1].

**Formulas:**
- Not given in the sources.

**Parameters:**
- Number of sample points ($N$): 1000 to 1500 is recommended for reasonable-sized datasets [S1].
- Evaluation value: 1500 was selected to yield swift traversal across all tested datasets [S1].
- Step size for evaluation: 50 points [S1].

**Edge cases and pitfalls:**
- For variables with high point counts and even spatial distribution (e.g., CHI, vorticity), increasing samples beyond 1500 causes rapid runtime increases due to convergence toward brute-force, outweighing traversal gains [S1].
- Without samples ($N=0$), the traversal takes the longest time as the tree must be examined until the first leaf is reached [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_initial_upper_bound(sample_points, query_point):
    """
    Computes the initial upper bound from sampled points.
    Returns the maximum distance from query_point to any sample point.
    """
    if not sample_points:
        return float('inf')  # Fallback if zero samples [S1]
    
    max_dist_sq = 0.0
    for p in sample_points:
        dx = p[0] - query_point[0]
        dy = p[1] - query_point[1]
        dz = p[2] - query_point[2]
        dist_sq = dx*dx + dy*dy + dz*dz
        if dist_sq > max_dist_sq:
            max_dist_sq = dist_sq
    return math.sqrt(max_dist_sq)

# Note: The full BVH traversal algorithm with pruning is not provided in the sources [G].
# Standard traversal would push nodes to a stack, compute min distance to node AABB,
# and skip children if min_dist > initial_upper_bound.
```

## Subtopics

### [BVH-Based Distance Field Computation with Heuristic Initialization](15459-bvh-based-distance-field-computation-with-heuristic-initiali.md)
Computes distance fields by initializing the upper bound with evenly sampled points to allow aggressive pruning at the start of traversal, differing from methods that wait for the first leaf encounter.

## Operating characteristics
- **Time Complexity:** Estimation time increases linearly with the number of sample points $N$ [S1]. Traversal time decreases rapidly then plateaus [S1].
- **Measured Performance:** Without samples ($N=0$), traversal takes the longest time as the tree is examined until the first leaf [S1]. Most datasets reach minimum traversal time between 2000 and 2300 points, fluctuating by 1 ms [S1]. For variables with high point counts (CHI, vorticity), minimums are reached earlier at 1200 and 1500 points respectively [S1]. Beyond these points, running times increase rapidly (CHI: 94.58 ms to 380.36 ms; vorticity: 69.25 ms to 248.82 ms) [S1].
- **Scaling:** Performance gained by tighter bounds usually outweighs costs for $N < 1500$ [S1].
- **Strengths:** Significantly reduces traversal time for most datasets by providing a tight initial bound [S1].
- **Limitations:** Inefficient for variables with very high point counts if $N$ is set too high, leading to brute-force-like behavior [S1].

## Background
This method was evaluated in the context of efficient GPU-accelerated computation of isosurface similarity maps [S1]. The approach was tested on various scientific datasets including combustion (CHI, vorticity), hurricane (water vapor ratio), and ionization (GT) data [S1].

## Sources
[S1] Efficient GPU-Accelerated Computation of Isosurface ..., https://academicweb.nd.edu/~cwang11/papers/pvis17-ism.pdf, fetched 2026-10-30

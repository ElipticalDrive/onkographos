# Priority-Based Content Allocation

Also called: allocateContentTargetsByChildCount, distributeRemainingByPriority

## Overview
Priority-Based Content Allocation is a deterministic method for distributing a fixed content budget among child nodes in a chunk-based spatial partitioning hierarchy [S1, unofficial]. It ensures that the total allocated content targets sum exactly to the available budget while respecting minimum constraints and prioritizing children with higher remaining capacity or count [S1, unofficial]. It builds on [Deterministic Integer Allocation](16520-deterministic-integer-allocation.md) by adding a priority-based tie-breaking mechanism for distributing the residual budget after minimums are satisfied [S1, unofficial].

## How it works
**Inputs:**
- `node.count`: Total expected count for the current node.
- `totalTarget`: Target total content budget for this level.
- `children`: List of child objects, each containing:
  - `count`: Expected count for the child.
  - `minimumContentTargetForVirtualBudget(child)`: Minimum allocation required.
  - `contentTargetOverride`: Field to store the final allocation.

**Outputs:**
- Updated `contentTargetOverride` for each child.

**Data Structures:**
- `allocation`: Integer array of size $N$ (number of children), initialized to minimums.
- `capacity`: Integer array of size $N$, where `capacity[i] = max(0, children[i].count - allocation[i])`.
- `frac_shares`: Float array of size $N$, storing the fractional part `exact - floor(exact)` for each child to drive priority sorting.

**Steps:**
1. **Filter:** Filter children to only those with `count > 0`. If none, return [S1, unofficial].
2. **Calculate Minimums:** Compute `minTotal` as the sum of `minimumContentTargetForVirtualBudget(child)` for all filtered children [S1, unofficial].
3. **Determine Total Budget:** Compute `total` as `max(minTotal, min(node.count, floor(totalTarget)))` [S1, unofficial].
4. **Initialize:** Set `allocation[i] = minimumContentTargetForVirtualBudget(children[i])` for all $i$, `capacity[i] = max(0, children[i].count - allocation[i])`, and initialize `frac_shares` [S1, unofficial].
5. **Proportional Distribution:** Compute `remaining = total - sum(allocation)`. Compute `denominator = sum(children[i].count for all i)`. For each child $i$: compute `exact = (remaining * children[i].count) / denominator`, `extra = min(capacity[i], floor(exact))`, update `allocation[i] += extra` and `capacity[i] -= extra`, and set `frac_shares[i] = exact - extra` [S1, unofficial].
6. **Sort by Priority:** Sort the active allocations by priority: `frac_shares` descending, then `children[i].count` descending, then child slot (index) ascending [S1, unofficial].
7. **Assign Final Allocations:** Distribute any remaining integer difference between `total` and `sum(allocation)` to the top children in the sorted order, then assign `entry.child.contentTargetOverride = entry.allocation` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def allocate_content_targets(node, children):
    active = [c for c in children if c.count > 0]
    if not active:
        return

    min_totals = [c.minimum_content_target_for_virtual_budget() for c in active]
    min_total = sum(min_totals)
    total = max(min_total, min(node.count, math.floor(node.total_target)))

    allocations = list(min_totals)
    capacities = [max(0, c.count - a) for c, a in zip(active, allocations)]
    remaining = total - sum(allocations)
    denominator = sum(c.count for c in active)

    if denominator == 0:
        return

    exact_shares = [(remaining * c.count) / denominator for c in active]
    frac_shares = []

    for i, (c, exact) in enumerate(zip(active, exact_shares)):
        extra = min(capacities[i], math.floor(exact))
        allocations[i] += extra
        capacities[i] -= extra
        frac_shares.append(exact - extra)

    indices = list(range(len(active)))
    indices.sort(key=lambda i: (-frac_shares[i], -active[i].count, i))

    current_sum = sum(allocations)
    diff = total - current_sum
    for k in range(diff):
        if k < len(indices):
            allocations[indices[k]] += 1

    for i, c in enumerate(active):
        c.content_target_override = allocations[i]
```

## Subtopics

### Instance Lifecycle and Zombie Recycling
Manages instance registry capacity by tracking match/miss counters for each instance [S2, unofficial]. If an instance is unmatched for $\theta_{miss}$ frames, it transitions to a zombie state [S2, unofficial]. When the registry nears capacity $J$, zombies are recycled first (longest-missing preferred), followed by all-zero columns [S2, unofficial]. Recycling zeroes the evidence column and returns the ID to the pool, ensuring $|I| \le J$ regardless of sequence length [S2, unofficial]. Parameters: $J$ (maximum registry capacity), $\theta_{miss}$ (missing window threshold) [S2, unofficial].

### Deferred GPU Streaming
Manages GPU memory by deferring data transfer until usage exceeds a threshold, then removing blocks based on spatial relevance [S3]. For RGB-D input, blocks outside the current camera frustum are removed; for LiDAR input, blocks beyond a predefined radius from the sensor pose are removed [S3]. The memory threshold is user-defined, e.g., 85% of total GPU memory allocated for voxel data [S3]. This capacity-driven policy minimizes unnecessary data transfers and synchronization overhead [S3].

## Operating characteristics
Time complexity is $O(N \log N)$ due to the priority sorting step, where $N$ is the number of children [S1, unofficial]. Memory complexity is $O(N)$ for storing allocations, capacities, and fractional shares [S1, unofficial]. Strengths include deterministic budget enforcement, strict minimum constraint respect, and predictable tie-breaking for proportional distribution [S1, unofficial]. Limitations include floating-point precision sensitivity during proportional distribution and sorting overhead for large $N$ [S1, unofficial]. Use when a fixed budget must be distributed among children with varying counts and minimum requirements, and priority-based residual allocation is required [S1, unofficial].

## Background
The method originates from a chunk-based world streaming and lifecycle management system for spatial data partitioning [S1, unofficial]. It is designed to handle capacity constraints in out-of-core streaming pipelines by deterministically allocating content targets across hierarchical nodes [S1, unofficial].

## Sources
[S1] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
[S2] DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation, https://doi.org/10.48550/arxiv.2610.16177, fetched 2026-10-26 (unofficial)
[S3] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29

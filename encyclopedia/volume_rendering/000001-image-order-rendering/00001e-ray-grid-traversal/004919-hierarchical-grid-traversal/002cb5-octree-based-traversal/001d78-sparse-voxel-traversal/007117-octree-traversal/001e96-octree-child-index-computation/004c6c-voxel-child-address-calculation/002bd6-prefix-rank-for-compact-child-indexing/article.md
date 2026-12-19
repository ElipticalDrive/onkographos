# Prefix Rank for Compact Child Indexing
Also called: Popcount-based Child Index Mapping, Prefix Rank
## Overview
Prefix Rank maps a logical child octant index to a compact payload index by counting the number of active children preceding the target in a bitmask [S1, unofficial]. It solves the dense-to-sparse index translation problem in sparse voxel octrees by eliminating gaps from inactive children [S1, unofficial]. It sets itself apart from its siblings by relying on a single bitwise AND and population count operation [S1, unofficial].
## How it works
**Inputs and outputs:**
- Input: `mask` (bitmask of occupied children), `child_index` (target child index).
- Output: `rank` (compact payload index).

**Data structures:**
- `mask`: An integer type where each bit represents the occupancy status of a child octant [S1, unofficial].
- `child_index`: An integer representing the target child's position in the full octant space (0–7 for 8-way, 0–63 for wide) [S1, unofficial].

**Steps:**
1. If `child_index <= 0`, return 0 [S1, unofficial].
2. Compute `lower_mask = (1 << child_index) - 1` [S1, unofficial].
3. Compute `active_preceding = mask & lower_mask` [S1, unofficial].
4. Return `popcount(active_preceding)` [S1, unofficial].

**Formulas:**
$$ \text{rank} = \text{popcount}(\text{mask} \ \& \ ((1 \ll \text{child\_index}) - 1)) $$
Where:
- $\text{popcount}(x)$ returns the number of set bits in $x$ [G].
- $\ll$ denotes the bitwise left shift operator [G].
- $\&$ denotes the bitwise AND operator [G].

**Parameters:**
- `mask`: Bitmask representing occupied children (1 bit per child) [S1, unofficial].
- `child_index`: Target child index (0–7 for 8-way, 0–63 for wide) [S1, unofficial].

**Edge cases and pitfalls:**
- If `child_index` is 0, `lower_mask` becomes 0 and the result is correctly 0 [S1, unofficial].
- Shifting by a value greater than or equal to the bit width of the integer type is undefined behavior in C++ [G]. The source code uses `std::uint8_t` and assumes `child_index` is within valid bounds [S1, unofficial].
- Precision issues are minimal as the operation is strictly integer-based [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def prefix_rank(mask: int, child_index: int) -> int:
    if child_index <= 0:
        return 0
    lower_mask = (1 << child_index) - 1
    return bin(mask & lower_mask).count('1')
```
Note: `bin().count('1')` is a standard Python equivalent for population count [G].
## Subtopics

### [Flat Rank](10397-flat-rank.md)
Flat Rank is a space-efficient approach for answering access and rank queries on bit vectors in constant time. It counts the number of set bits preceding a given index in a bitmask. It achieves this with a minimal additional space overhead of 3.51% compared to other constant-time rank approaches.

## Operating characteristics
**Time and memory complexity:**
- Time: $O(1)$ per operation [S1, unofficial].
- Memory: $O(1)$ auxiliary space [S1, unofficial].

**Measured performance:**
- Performance depends on the underlying popcount implementation [S1, unofficial].

**Scaling:**
- Not given in the sources.

**Strengths and limitations:**
- Strengths: Simple implementation [S1, unofficial].
- Limitations: Requires a popcount operation [S1, unofficial].

**When to use it and when not:**
- Use when a simple mapping from child index to compact index is needed [S1, unofficial].
- Not given in the sources.
## Background
**Origin:**
- The method is implemented in the `hectorpiteau/sparse-voxels` repository [S1, unofficial].

**History and development:**
- Not given in the sources.

**Where it is used:**
- Sparse voxel octrees [S1, unofficial].
## Sources
[S1] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)

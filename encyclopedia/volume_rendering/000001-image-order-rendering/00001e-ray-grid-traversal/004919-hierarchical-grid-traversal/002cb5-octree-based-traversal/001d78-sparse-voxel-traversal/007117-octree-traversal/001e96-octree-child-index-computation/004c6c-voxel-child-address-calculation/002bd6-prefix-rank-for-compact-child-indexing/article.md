# Prefix Rank for Compact Child Indexing
Also called: Popcount-based Child Index Mapping, Prefix Rank
## Overview
Prefix Rank maps a logical child octant index to a compact payload index by counting the number of active children preceding the target in a bitmask [S1, unofficial]. It is used in sparse octrees to translate child indices into contiguous payload positions [S1, unofficial].
## How it works
**Inputs and outputs:**
- Input: `mask` (bitmask representing occupied children, 1 bit per child), `child_index` (target child index, 0–7 for 8-way, 0–63 for wide) [S1, unofficial].
- Output: `rank` (compact payload index).

**Data structures:**
- `mask`: Bitmask representing occupied children [S1, unofficial].
- `child_index`: Target child index [S1, unofficial].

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

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def prefix_rank(mask: int, child_index: int) -> int:
    if child_index <= 0:
        return 0
    lower_mask = (1 << child_index) - 1
    return bin(mask & lower_mask).count('1')
```
## Subtopics

### [Flat Rank](10397-flat-rank.md)
Flat Rank is a space-efficient approach for answering access and rank queries on bit vectors in constant time. It counts the number of set bits preceding a given index in a bitmask. It achieves this with a minimal additional space overhead of 3.51%.

## Operating characteristics
**Time and memory complexity:**
- Not given in the sources.

**Measured performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and limitations:**
- Not given in the sources.

**When to use it and when not:**
- Not given in the sources.
## Background
**Origin:**
- Not given in the sources.

**History and development:**
- Not given in the sources.

**Where it is used:**
- Sparse octrees [S1, unofficial].
## Sources
[S1] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)

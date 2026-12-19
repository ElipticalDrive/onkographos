# Finding Higher Resolution Levels

Also called: Choosing a higher resolution given a node’s bitmap

## Overview
This method determines the next finer (higher) resolution level in a residency octree hierarchy for which a specific spatial node is partially mapped, given the index of a previously tested resolution level [S1, unofficial]. It solves the problem of efficiently locating the next candidate for traversal when moving from coarser to finer levels in a multiresolution volume rendering pipeline [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `partiallyMapped`: An integer bitmask where the $j$-th bit is set if the node is partially mapped at resolution level $j$ [S1, unofficial].
*   **Input:** `resolution`: The integer index of the resolution level last tested [S1, unofficial].
*   **Output:** The integer index of the next higher resolution level, or `NONE` if no such level exists [S1, unofficial].

**Data Structures:**
Resolution levels are ordered from $0$ (highest resolution) to $k$ (lowest resolution) [S1, unofficial]. The `partiallyMapped` value is an integer bitmask corresponding to the hierarchy's resolution levels [S1, unofficial].

**Steps:**
1.  Compute a mask of resolution levels that are both partially mapped and strictly higher (finer) than the given `resolution` index by performing a bitwise AND between `partiallyMapped` and a mask with ones only at bit positions corresponding to indices $0$ through `resolution` $- 1$ [S1, unofficial].
2.  If the resulting mask is zero, return `NONE` [S1, unofficial].
3.  Otherwise, find the index of the first leading one-bit in the mask [S1, unofficial].
4.  Return this index [S1, unofficial].

**Formulas:**
Let $x$ be the intermediate mask computed in Step 1. If a hardware instruction `firstLeadingBit(x)` is unavailable, the index $i$ is computed as [S1, unofficial]:

$$ i = \text{BIT\_WIDTH} - 1 - \text{countLeadingZeros}(x) $$

where $i$ is the index of the first leading one-bit, $\text{BIT\_WIDTH}$ is the bit-width of $x$, and $\text{countLeadingZeros}(x)$ returns the number of zero bits preceding the most significant one bit in $x$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def find_higher_resolution(partially_mapped: int, resolution: int, bit_width: int) -> int:
    """Finds the next higher resolution level a node is partially mapped in."""
    # Step 1: Create mask for levels strictly higher than 'resolution'.
    # Levels are 0 (finest) to k (coarsest). Higher resolution means lower index.
    if resolution == 0:
        return None
    higher_mask = (1 << resolution) - 1
    candidate = partially_mapped & higher_mask

    # Step 2: Check if any candidate exists
    if candidate == 0:
        return None

    # Step 3: Find the index of the first leading one-bit.
    clz = count_leading_zeros(candidate, bit_width)
    index = bit_width - 1 - clz
    return index

def count_leading_zeros(x: int, bit_width: int) -> int:
    """Counts leading zeros in an integer of specified bit width."""
    if x == 0:
        return bit_width
    msb_pos = x.bit_length() - 1
    return bit_width - 1 - msb_pos
```

**Parameters:**
*   `bit_width`: The bit-width of the integer type used for the bitmask [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Resolution Input:** If `resolution` is $0$, there are no higher resolution levels, so the mask is zero and `NONE` is returned [S1, unofficial].
*   **No Partially Mapped Higher Levels:** If the node is not partially mapped in any resolution level finer than `resolution`, the mask is zero and `NONE` is returned [S1, unofficial].
*   **Hardware Support:** The efficiency of this method relies on `countLeadingZeros` or `firstLeadingBit` instructions [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ assuming hardware support for `countLeadingZeros` or `firstLeadingBit` [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Strengths:** Extremely fast bitwise operations suitable for real-time rendering loops without iterating through resolution levels [G].
*   **Limitations:** Requires the `partiallyMapped` bitmap to be correctly maintained and relies on specific CPU instructions for optimal performance [G].

## Background
This algorithm is presented as Algorithm 7.4 in the context of residency octree traversal for volume rendering [S1, unofficial]. It is similar to the algorithm for choosing a lower resolution level [S1, unofficial]. The approach leverages standard bitwise leading zero count instructions available on modern CPUs to accelerate traversal decisions [S1, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)

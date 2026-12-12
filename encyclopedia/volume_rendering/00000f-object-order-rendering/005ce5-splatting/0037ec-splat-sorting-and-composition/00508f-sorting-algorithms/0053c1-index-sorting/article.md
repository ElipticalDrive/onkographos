# Index Sorting

Also called: Key-index pair sorting

## Overview
Index sorting sorts indices (or data pointers) alongside keys, allowing related information to be traced back from the original array using the sorted index [S1, unofficial]. It differs from value sorting by requiring an additional shuffle step of the indices, which increases memory bandwidth requirements and exacerbates cache misses [S1, unofficial]. Unlike methods that combine value and index into the same sorting register, index sorting keeps key counting independent, preserving full precision and index range [S1, unofficial].

## How it works
**Inputs:** An array of keys $K$ of size $n$ [S1, unofficial].
**Outputs:** A permutation array $P$ of size $n$, where $P[i]$ is the index in the original array of the $i$-th smallest key [S1, unofficial].

**Data Structures:**
1. **Key Array ($K$):** The input values to be sorted [S1, unofficial].
2. **Index Array ($I$):** A companion array where $I[i] = i$ for $0 \le i < n$, indicating the position of the value in the original input array [S1, unofficial].
3. **Permutation Array ($P$):** The output array containing the sorted indices [S1, unofficial].

**Steps:**
1. **Generate Index Array:** Create an array $I$ of size $n$ such that $I[i] = i$ [S1, unofficial].
2. **Key Counting:** Perform the key counting process independently from the values of the related indices [S1, unofficial].
3. **Generate Permutation:** Use the results of the key counting to generate the permutation array $P$ [S1, unofficial].
4. **Shuffle Indices:** Shuffle the indices or data pointers using the permutation array $P$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def index_sort(keys):
    n = len(keys)
    # Step 1: Generate index array
    indices = list(range(n))
    
    # Step 2 & 3: Key counting and permutation generation
    # Perform key counting independently from indices to generate permutation P.
    # In practice, this is a radix/counting sort histogram pass over keys only.
    permutation = list(range(n))
    # Stable sort permutation based on keys without moving indices during counting
    for i in range(n):
        for j in range(i + 1, n):
            if keys[permutation[i]] > keys[permutation[j]]:
                permutation[i], permutation[j] = permutation[j], permutation[i]
    
    # Step 4: Shuffle indices with permutation
    sorted_indices = [permutation[i] for i in range(n)]
    
    return sorted_indices
```

**Parameters:**
*   **Radix Width:** 4-way radix is cited as optimal on the tested hardware (GTX 280), with 8-way being 5-10% slower [S1, unofficial].
*   **Coalescing:** Applying a coalesced radix index sorting scheme reduces the performance penalty of non-coalesced shuffling [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Cache Misses:** Index sorting exacerbates cache misses due to the non-coalesced shuffling pattern [S1, unofficial].
*   **Precision:** Combining value and index into the same register reduces precision and index range [S1, unofficial].
*   **Memory Bandwidth:** The additional shuffle step requires higher memory bandwidth [S1, unofficial].

## Subtopics

### Distance-Aware Index Sorting
Optimizes sorting by computing distance data once and using an auxiliary structure to avoid redundant calculations during comparison [S2, unofficial]. It computes the squared distance from the origin and the index for all blocks, sorts these pairs, and maps the sorted indices back to the original blocks [S2, unofficial]. The auxiliary structure is a `DistanceIndexPair` with fields `float m_distanceSquaredFromOrigin` and `int m_index` [S2, unofficial]. Radix sort is asymptotically faster and not comparison-based, potentially replacing a `BlockDistanceComparator` [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Time complexity is dominated by the radix sort steps and the final shuffle [S1, unofficial].
*   Memory complexity includes the storage for the key array, index array, and permutation array [S1, unofficial].

**Measured Performance:**
*   On a GTX 280, typical radix index sorting suffers a performance reduction by a factor of 1.5 to 1.8 compared to value sorting due to non-coalesced shuffling [S1, unofficial].
*   Applying the coalesced radix index sorting scheme reduces the performance penalty to a negligible factor of about 1.1 [S1, unofficial].
*   8-way radix GPU with value sorting is about 5-10% slower than 4-way radix [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Allows up to 4 billion key-index pairs on 32-bit GPUs by keeping key counting independent from index values [S1, unofficial].
*   **Limitations:** Higher memory bandwidth usage and cache misses due to the shuffle step [S1, unofficial].

**When to Use:**
*   Use when related data needs to be traced back from the original array using sorted indices [S1, unofficial].
*   Use when full record sorting is not required, but index tracking is [S1, unofficial].

**When Not to Use:**
*   Use value sorting if no index tracking is needed, as it is faster [S1, unofficial].
*   Avoid if memory bandwidth is a critical bottleneck and coalescing cannot be applied [S1, unofficial].

## Background
Index sorting was discussed in the context of GPU-based parallel sorting, specifically in the paper "Fast 4-way parallel radix sorting on GPUs" [S1, unofficial]. It addresses the need for sorted indices in real applications where the sorted value alone is insufficient [S1, unofficial]. The method was developed to extend value sorting frameworks to handle index sorting without the precision loss associated with combining values and indices in the same register [S1, unofficial].

## Sources
[S1] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
[S2] How can I improve rendering speeds of a Voxel/Minecraft type game?, https://gamedev.stackexchange.com/questions/22664/how-can-i-improve-rendering-speeds-of-a-voxel-minecraft-type-game, fetched 2026-10-27 (unofficial)

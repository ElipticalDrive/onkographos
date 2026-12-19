# Interval Collection Embedding

Also called: Integer Embedding of a Collection of Intervals

## Overview
Interval Collection Embedding maps a collection of $N$ intervals on the real line to a discrete integer grid while preserving the relative ordering of all interval endpoints [S1, unofficial]. It solves the problem of compressing sparse interval data into a bounded integer domain $[1, 2N]$ suitable for further algorithmic processing, such as covering problems [S1, unofficial]. It sets itself apart from general compression methods by providing a strict monotonic mapping that guarantees no endpoint collisions and exact order preservation, at the cost of requiring a sorted endpoint structure [S1, unofficial].

## How it works
**Inputs:** A collection $\mathcal{R} = \{[a_i, b_i] : i \in [N]\}$ of $N$ intervals on $\mathbb{R}$ [S1, unofficial].
**Outputs:** A map $\phi: \mathbb{R} \to [1, 2N]$ that is an interval collection embedding [S1, unofficial].

**Data Structures:**
1. **Set $S$**: A sorted list of unique endpoints.
   * Layout: Array of size $|S| \le 2N$.
   * Content: $c_1 < c_2 < \dots < c_{|S|}$, where $S \triangleq \bigcup_{[a_i, b_i] \in \mathcal{R}} \{a_i, b_i\}$ [S1, unofficial].
2. **Map $\phi$**: Defined by linear interpolation between consecutive elements of $S$ [S1, unofficial].

**Steps:**
1. **Collect Endpoints**: Extract all $a_i$ and $b_i$ from the input intervals to form $S$ [S1, unofficial].
2. **Sort and Deduplicate**: Sort the collected endpoints in ascending order and remove duplicates to form the sequence $c_1, c_2, \dots, c_{|S|}$ [S1, unofficial].
3. **Define Mapping**: Construct $\phi$ such that for any $j \in [|S|-1]$ and $t \in [0, 1]$:
   $$ \phi((1-t)c_j + t c_{j+1}) = t(j+1) + (1-t)j $$
   Specifically, the endpoints map to integers: $\phi(c_j) = j$ [S1, unofficial].

**Formula:**
The embedding preserves order:
$$ s_1 < s_2 \iff \phi(s_1) < \phi(s_2), \forall s_1, s_2 \in S $$
The range of $\phi$ is $[1, |S|] \subseteq [1, 2N]$ [S1, unofficial].

**Parameters:**
* $N$: Number of input intervals.
* Output range: $[1, 2N]$ [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Duplicate Endpoints**: If multiple intervals share endpoints, deduplication in Step 2 is critical to maintain the bijection between sorted unique endpoints and integer indices [S1, unofficial].
* **Boundary Values**: The interpolation formula is strictly defined on $[c_1, c_{|S|}]$; values outside this range must be clamped to $1$ or $|S|$ to remain within the valid output domain [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interval_collection_embedding(intervals):
    # Step 1: Collect all endpoints
    endpoints = set()
    for a, b in intervals:
        endpoints.add(a)
        endpoints.add(b)
    
    # Step 2: Sort and deduplicate to form c_1, ..., c_|S|
    sorted_endpoints = sorted(list(endpoints))
    n_unique = len(sorted_endpoints)
    
    # Step 3: Define linear interpolation map phi
    # Math definition uses 1-based indexing: phi(c_j) = j
    def phi(x):
        # Clamp to valid range [1, n_unique]
        if x <= sorted_endpoints[0]:
            return 1
        if x >= sorted_endpoints[-1]:
            return n_unique
        
        # Find interval index j (0-based) such that sorted_endpoints[j] <= x < sorted_endpoints[j+1]
        j = 0
        while j < n_unique - 1 and sorted_endpoints[j+1] < x:
            j += 1
        
        c_j = sorted_endpoints[j]
        c_j1 = sorted_endpoints[j+1]
        
        if c_j == c_j1:
            return j + 1  # Avoid division by zero; maps to integer index
        
        # Linear interpolation: t = (x - c_j) / (c_{j+1} - c_j)
        # phi(x) = t*(j+2) + (1-t)*(j+1) = j+1 + t  (using 1-based output)
        t = (x - c_j) / (c_j1 - c_j)
        return (j + 1) + t

    return phi
```

## Subtopics

### Box Collection Embedding
A generalization of Interval Collection Embedding to $k$ dimensions [S1, unofficial]. It projects $N$ boxes in $\mathbb{R}^k$ onto each dimension independently, computes a 1D interval collection embedding for each dimension's projections, and combines them to map boxes to $\mathbb{Z}^k$ within $[2N]^k$ [S1, unofficial]. It runs in $O(k N \log N)$ time [S1, unofficial].

## Operating characteristics
**Time Complexity:** $O(N \log N)$, dominated by the sorting of $2N$ endpoints [S1, unofficial]. The interpolation mapping construction is $O(N)$ [S1, unofficial].
**Memory Complexity:** $O(N)$ to store the sorted unique endpoints [S1, unofficial].
**Strengths:** Guarantees order preservation; simple linear interpolation; bounded output range $[1, 2N]$ [S1, unofficial].
**Limitations:** Requires sorting; output resolution depends on $N$; not directly applicable to non-interval data without projection [S1, unofficial].
**When to use:** When compressing sparse interval data for algorithms requiring integer coordinates (e.g., covering problems) [S1, unofficial].
**When not to use:** When preserving geometric distances is required (this preserves order, not metric distance) [S1, unofficial].

## Background
Originated in the context of hardness proofs for covering problems, specifically relating to the "Special Rectangle 3SC Problem" and "2-DimIntVGridBoxCover" [S1, unofficial]. It was introduced to embed range space instances into a bounded integer grid to facilitate complexity analysis [S1, unofficial].

## Sources
[S1] Compression of Voxelized Vector Field Data by Boxes is Hard, https://doi.org/10.48550/arxiv.2510.20801, fetched 2026-10-26 (unofficial)

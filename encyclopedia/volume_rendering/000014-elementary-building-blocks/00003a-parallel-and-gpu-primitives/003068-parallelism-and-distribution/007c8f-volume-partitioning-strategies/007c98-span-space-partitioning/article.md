# Span Space Partitioning


## Overview
Span Space Partitioning is a data distribution strategy for parallel volumetric rendering that distributes $N$ input metacells among $p$ processors to ensure active metacells for any isovalue are spread evenly, maintaining load balance without increasing total work relative to a sequential algorithm [S1, unofficial]. It sets itself apart from simple round-robin or value-based hashing by using a two-stage sorting process on the metacell's scalar value range ($[v_{min}, v_{max}]$) to group potentially active cells together before striping them, thereby reducing the variance in active cell counts across processors for arbitrary isovalue thresholds [S1, unofficial].

## How it works
**Inputs:**
- $N$: Total number of input metacells [S1, unofficial].
- $p$: Number of processors (and local disks) [S1, unofficial].
- For each metacell $i$: $v_{min}^{(i)}$ (minimum scalar value) and $v_{max}^{(i)}$ (maximum scalar value) [S1, unofficial].

**Outputs:**
- A mapping of each metacell to a processor ID $0 \dots p-1$ [S1, unofficial].

**Data Structures:**
- An array of $N$ metacell records, each containing fields `vmin` and `vmax` [S1, unofficial].

**Parameters:**
- $N$: Total metacells [S1, unofficial].
- $p$: Processor count [S1, unofficial].
- $\lambda$: Isovalue (used for analysis, not as an input to the partitioning algorithm itself) [S1, unofficial].

**Steps:**
1. **Sort by $v_{max}$:** Sort the $N$ metacells in decreasing order of their $v_{max}$ values [S1, unofficial].
2. **Divide into Sets:** Divide the sorted list into consecutive sets. The source text states the metacells are divided into $q N/p$ sets, each containing $\sqrt{pN}$ consecutive metacells, which contains a likely typographical inconsistency regarding the number of sets versus the set size [S1, unofficial]. The proof clarifies that the sets are of size $\sqrt{pN}$, implying the number of sets is $N / \sqrt{pN} = \sqrt{N/p}$ [S1, unofficial]. We follow the explicit instruction to divide into sets of size $\sqrt{pN}$ [S1, unofficial].
3. **Re-sort within Sets:** Within each set, re-sort the metacells in increasing order of their $v_{min}$ values [S1, unofficial].
4. **Stripe:** Stripe all $N$ metacells across the $p$ processors based on their final position in the combined sequence of re-sorted sets. The first metacell is stored on the disk of the first processor, the second on the second processor, and so on wrapping around as necessary [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def span_space_partitioning(metacells, p):
    """
    metacells: List of objects with attributes .vmin and .vmax.
    p: Number of processors.
    Returns: List of (metacell, processor_id) tuples.
    """
    n = len(metacells)
    
    # Step 1: Sort by vmax descending
    sorted_by_vmax = sorted(metacells, key=lambda m: m.vmax, reverse=True)
    
    # Step 2: Divide into sets of size ceil(sqrt(p*N))
    import math
    set_size = math.ceil(math.sqrt(p * n))
    
    sets = []
    for i in range(0, n, set_size):
        sets.append(sorted_by_vmax[i : i + set_size])
        
    # Step 3: Re-sort within each set by vmin ascending
    re_sorted_sets = []
    for s in sets:
        re_sorted_sets.append(sorted(s, key=lambda m: m.vmin))
        
    # Step 4: Flatten and stripe
    final_sequence = []
    for s in re_sorted_sets:
        final_sequence.extend(s)
        
    result = []
    for idx, metacell in enumerate(final_sequence):
        processor_id = idx % p
        result.append((metacell, processor_id))
        
    return result
```

**Edge Cases and Pitfalls:**
- **Set Size Calculation:** If $pN$ is not a perfect square, the last set may be smaller [S1, unofficial].
- **Degenerate Input:** If $N < p$, some processors will receive no metacells [G]. The load balancing guarantee $N/p + O(1)$ still holds [S1, unofficial]. If $v_{min} = v_{max}$ for all cells, the second sort is a no-op, and the distribution depends solely on the first sort [S1, unofficial].

## Subtopics

### Volume Partitioning Strategies
The parent category. Span Space Partitioning is a specific algorithm within this family that uses span-space properties ($v_{min}, v_{max}$) for load balancing [24857-volume-partitioning-strategies.md].

## Operating characteristics
**Time Complexity:**
- The algorithm maintains the same total amount of work as the sequential algorithm [S1, unofficial].

**Memory Complexity:**
- $O(N)$ to store the metacells and temporary sorted arrays [S1, unofficial].

**Measured Performance and Scaling:**
- The method guarantees that for any isovalue $\lambda$, each processor holds at most $N^*/p + 2\sqrt{N/p}$ active metacells, where $N^*$ is the total number of active metacells [S1, unofficial].
- This ensures that the load imbalance is bounded by $O(\sqrt{N/p})$, which is small relative to $N/p$ for large $N$ [S1, unofficial].
- The total amount of work remains the same as the sequential algorithm, as no extra metacells are processed [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Provable load balancing for any isovalue; simple implementation; no need for global histogram or pre-processing of isovalue distributions [S1, unofficial].
- **Limitations:** Requires two sorting passes; the load balance bound depends on $\sqrt{N/p}$, which may be significant for very small $N$ or very large $p$ [S1, unofficial].

**When to Use:**
- Use when the isovalue is unknown or varies frequently, and a static partitioning based on a single histogram is insufficient [S1, unofficial].
- Use when strict load balancing is required for parallel isosurface extraction [S1, unofficial].

**When Not to Use:**
- If $N$ is small, the overhead of sorting may outweigh the benefits [G].
- If the isovalue is known and fixed, a simpler histogram-based partitioning might be more efficient [G].

## Background
Span Space Partitioning was introduced in the context of large-scale volumetric data visualization on parallel architectures [S1, unofficial]. It is described in the work "New algorithmic techniques for large scale volumetric data visualization on parallel architectures" [S1, unofficial]. The method leverages the "span space" representation of metacells, where each metacell is a point $(v_{min}, v_{max})$, to partition the data such that active regions (defined by an isovalue $\lambda$) are distributed evenly [S1, unofficial].

## Sources
[S1] New algorithmic techniques for large scale volumetric data visualization on parallel architectures, http://hdl.handle.net/1903/8346, fetched 2026-11-04 (unofficial)

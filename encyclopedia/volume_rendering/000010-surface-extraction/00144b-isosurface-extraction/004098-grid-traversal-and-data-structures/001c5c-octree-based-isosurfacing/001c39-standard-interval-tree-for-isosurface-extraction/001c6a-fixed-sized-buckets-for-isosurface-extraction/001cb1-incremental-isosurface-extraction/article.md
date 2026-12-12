# Incremental Isosurface Extraction

Also called: Incremental extraction

## Overview
Incremental isosurface extraction is an optimization for isosurface extraction that reuses the state from a previous query (with isovalue $q$) to accelerate a new query (with isovalue $q'$) [S1]. It avoids full re-scanning of the data structure by tracking active/inactive cell boundaries via markers [S1]. Unlike the parent method, [Fixed-Sized Buckets for Isosurface Extraction](1252-fixed-sized-buckets-for-isosurface-extraction.md), which performs a full scan for each query, this method exploits temporal coherence between consecutive isovalue queries to reduce average-case search time [S1]. It is competitive with the interval tree method, an optimal technique, achieving $O(K)$ performance on average for real datasets [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field discretized into $N$ cells, organized into buckets of size $B$. The data structure includes $N$ cell records, $N/B + 1$ min-dictionary values (one per bucket), and $N/B + 1$ marker cells (if incremental extraction is active) [S1].
*   **Input:** Previous isovalue $q$ and the set of active buckets/cells from the previous extraction.
*   **Input:** New isovalue $q'$ [S1].
*   **Output:** The set of active cells for isovalue $q'$ [S1].

**Data Structures:**
*   **Cell Records:** $N$ records, one for each cell [S1].
*   **Min-Dictionary:** $N/B + 1$ values, storing the minimum value in each bucket [S1].
*   **Markers:** $N/B + 1$ marker cells, one per bucket, used to track active/inactive boundaries [S1].
*   **Memory Complexity:** $O(N + 2 \cdot N/B + 2) = O(N)$ [S1].

**Parameters:**
*   **Bucket Size ($B$):** The number of cells per bucket. Typical value is 4096 [S1]. Empirical results show average active cell lookup time decreases toward 4096 and increases past 8192 [S1]. The optimal choice is not related to input data size [S1].

**Algorithm Steps:**
The algorithm distinguishes between increasing isovalue ($q' > q$) and decreasing isovalue ($q' < q$) [S1].

1.  **Increasing Isovalue ($q' > q$):**
    Identify three categories of buckets to visit [S1]:
    1.  **Buckets $c^*_0 \dots c^*_{a-1}$:** These remain active [S1]. Markers are pushed upward to deactivate cells passed along the way [S1]. Only the max-criterion is checked in updating markers because the bucket satisfies the min-criterion [S1].
    2.  **Bucket $c^*_a$:** The former last active bucket [S1]. It now has a single contiguous block of active cells and a single contiguous block of inactive cells [S1]. Cells are traversed one by one to determine activation/deactivation [S1].
    3.  **Buckets $c^*_{a+1} \dots c^*_{a0}$:** These have just become active [S1]. The full extraction method is applied starting at bucket $c^*_{a+1}$ rather than $c^*_0$ [S1].

2.  **Decreasing Isovalue ($q' < q$):**
    Identify three categories of buckets to visit [S1]:
    1.  **Buckets $c^*_0 \dots c^*_{a0-1}$:** These remain active [S1]. Markers are pushed downward to activate cells passed along the way [S1]. Only the max-criterion is checked in updating markers [S1].
    2.  **Bucket $c^*_{a0}$:** The new last active bucket [S1]. It contains non-contiguous blocks of cells that must be activated and deactivated [S1]. Cells are traversed to determine status [S1].
    3.  **Buckets $c^*_{a0+1} \dots c^*_a$:** These have become inactive [S1]. The full extraction method is applied starting at bucket $c^*_{a0+1}$, but instead of activating cells, the visited cells are deactivated [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def incremental_extraction(prev_q, prev_active_buckets, prev_markers, new_q, cells, min_dict, bucket_size):
    N = len(cells)
    is_active = [False] * N
    num_buckets = (N + bucket_size - 1) // bucket_size

    if new_q > prev_q:
        # Increasing isovalue
        # 1. Buckets c*0...c*a-1 remain active. Markers pushed upward.
        for i in range(len(prev_active_buckets) - 1):
            b_idx = prev_active_buckets[i]
            start = b_idx * bucket_size
            end = min(start + bucket_size, N)
            # Only max-criterion checked; min-criterion already satisfied
            for j in range(start, end):
                if cells[j] <= new_q:
                    is_active[j] = True
                else:
                    is_active[j] = False
        # 2. Former last active bucket c*a
        last_b_idx = prev_active_buckets[-1]
        start = last_b_idx * bucket_size
        end = min(start + bucket_size, N)
        for j in range(start, end):
            if cells[j] <= new_q:
                is_active[j] = True
            else:
                is_active[j] = False
        # 3. Buckets c*a+1...c*a0 just became active. Full extraction from c*a+1.
        new_start_b = last_b_idx + 1
        for b_idx in range(new_start_b, num_buckets):
            if min_dict[b_idx] > new_q:
                break
            start = b_idx * bucket_size
            end = min(start + bucket_size, N)
            for j in range(start, end):
                if cells[j] <= new_q:
                    is_active[j] = True
    elif new_q < prev_q:
        # Decreasing isovalue
        # 1. Buckets c*0...c*a0-1 remain active. Markers pushed downward.
        for i in range(len(prev_active_buckets) - 1):
            b_idx = prev_active_buckets[i]
            start = b_idx * bucket_size
            end = min(start + bucket_size, N)
            for j in range(start, end):
                if cells[j] <= new_q:
                    is_active[j] = True
                else:
                    is_active[j] = False
        # 2. New last active bucket c*a0
        last_b_idx = prev_active_buckets[-1]
        start = last_b_idx * bucket_size
        end = min(start + bucket_size, N)
        for j in range(start, end):
            if cells[j] <= new_q:
                is_active[j] = True
            else:
                is_active[j] = False
        # 3. Buckets c*a0+1...c*a became inactive. Full extraction from c*a0+1, deactivate.
        new_start_b = last_b_idx + 1
        for b_idx in range(new_start_b, num_buckets):
            if min_dict[b_idx] > new_q:
                break
            start = b_idx * bucket_size
            end = min(start + bucket_size, N)
            for j in range(start, end):
                if cells[j] <= new_q:
                    is_active[j] = True
                else:
                    is_active[j] = False
    return [i for i, active in enumerate(is_active) if active]
```

**Edge Cases and Pitfalls:**
*   **Pathological Worst-Case:** If only one cell is active and located at the bottom of the last bucket, the algorithm traverses $N/B$ buckets and $B$ inactive cells [S1]. This is extremely rare in real application data [S1].
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.

## Subtopics

### [Incremental Surface Extraction](11196-incremental-surface-extraction.md)
An algorithm for extracting surfaces incrementally from the vertex hierarchy created by the Isosurface Compression Method (ICM) representation. It uses a timestamp field to unify vertex tree modification and view-dependent vertex refinement events. It operates on a pre-computed vertex tree, allowing for topology-preserving refinement and collapse.

## Operating characteristics
**Time Complexity:**
*   **Average-Case:** $O(K + B)$, where $K$ is the number of active cells and $B$ is the bucket size [S1]. This is derived from at most three comparisons per cell in a normal bucket (one max-criterion per active cell, one min-dictionary check, one failed max-criterion check per bucket) and at most two comparisons per cell in the last active bucket (bounded by $B$) [S1]. Total: $O(3 \cdot K + 2 \cdot B) = O(K + B)$ [S1].
*   **Worst-Case:** $O(N)$, occurring in pathological scenarios where only one cell is active and located at the bottom of the last bucket, requiring traversal of $N/B$ buckets and $B$ inactive cells [S1]. If $B = \sqrt{N}$, the average and worst case extraction is upper-bounded to $O(K + \sqrt{N})$, a near-optimal result [S1].

**Memory Complexity:**
*   $O(N)$, specifically $N$ records, $N/B + 1$ min-dictionary values, and $N/B + 1$ marker cells [S1].

**Measured Performance:**
*   **RockerArm Dataset:** Full extraction average search time 0.967 ms; Incremental extraction 0.444 ms; Coherence 63% [S1].
*   **Engine Dataset:** Full extraction average search time 2.285 ms; Incremental extraction 0.432 ms; Coherence 88% [S1].

**Strengths and Limitations:**
*   **Strengths:** Competitive with interval tree method, an optimal technique [S1]. Achieves $O(K)$ performance on average for real datasets [S1]. Uses relatively little memory, comparable to state-of-the-art techniques [S1].
*   **Limitations:** Performance depends on the coherence of the data [S1]. Pathological worst-case is rare but possible [S1].

**When to Use:**
*   When there is temporal coherence between consecutive isovalue queries [S1].

**When Not to Use:**
*   When isovalue queries are not coherent (e.g., random access) [S1].
*   When worst-case performance is critical and data distribution is unknown [S1].

## Background
**Origin:**
*   The method was proposed in "Isosurface Extraction Using Fixed-Sized Buckets" [S1].

**History and Development:**
*   It was compared against an interval tree implementation [S1].

**Where it is Used:**
*   Used in isosurface extraction for volume rendering [S1].

## Sources
[S1] Isosurface Extraction Using Fixed-Sized Buckets, https://doi.org/10.2312/vissym/eurovis05/207-214, fetched 2026-10-26

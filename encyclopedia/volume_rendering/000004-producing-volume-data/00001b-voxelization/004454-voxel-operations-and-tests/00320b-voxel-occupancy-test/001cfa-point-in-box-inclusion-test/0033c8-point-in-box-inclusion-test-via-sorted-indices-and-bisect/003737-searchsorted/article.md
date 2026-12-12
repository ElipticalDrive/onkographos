# Searchsorted
## Overview
Searchsorted finds the indices where query points `v` should be inserted into a sorted reference array `a` to maintain order [S1, unofficial]. It is used as a subroutine in step function utilities and adjacent neighbor searches for volume rendering contexts [S1, unofficial][S3, unofficial].
## How it works
**Inputs:**
- `a`: A 1D sorted array of reference points (keys) [S1, unofficial][S2, unofficial].
- `v`: A 1D array of query points (values) [S1, unofficial][S2, unofficial].

**Outputs:**
- `idx_lo`: Indices such that `a[idx_lo] <= v` [S1, unofficial].
- `idx_hi`: Indices such that `v < a[idx_hi]` [S1, unofficial].

**Data Structures:**
- `a`: Array of numeric values, sorted in ascending order [S1, unofficial].
- `v`: Array of numeric values, unsorted [S1, unofficial].
- `i`: Index tensor for the last dimension of `a` [S1, unofficial].

**Steps:**
1. Create an index tensor `i` corresponding to the positions in `a` [S1, unofficial].
2. Compute a boolean mask `v_ge_a` where `v >= a` [S1, unofficial].
3. Compute `idx_lo` as the maximum index where `v >= a`, handling out-of-range values [S1, unofficial].
4. Compute `idx_hi` as the minimum index where `v < a`, handling out-of-range values [S1, unofficial].
5. Handle out-of-range values: If `v` is outside the range `[a[0], a[-1]]`, clamp `idx_lo` and `idx_hi` to the first or last index of `a` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def searchsorted(a, v):
    """
    Finds indices where v should be inserted into sorted array a.
    
    Args:
        a: Sorted 1D array of reference points.
        v: 1D array of query points.
        
    Returns:
        idx_lo: Indices where a[idx_lo] <= v.
        idx_hi: Indices where v < a[idx_hi].
    """
    idx_lo = []
    idx_hi = []
    for val in v:
        # Step 1: Create index tensor i for the last dimension of a
        i = list(range(len(a)))
        # Step 2: Compute boolean mask v_ge_a where v >= a
        v_ge_a = [a[k] <= val for k in i]
        # Step 3: Compute idx_lo as max of indices where v >= a
        lo_candidates = [i[k] for k in range(len(i)) if v_ge_a[k]]
        lo = lo_candidates[-1] if lo_candidates else 0
        # Step 4: Compute idx_hi as min of indices where v < a
        v_lt_a = [a[k] < val for k in i]
        hi_candidates = [i[k] for k in range(len(i)) if v_lt_a[k]]
        hi = hi_candidates[0] if hi_candidates else len(a) - 1
        # Step 5: Handle out-of-range values
        if val < a[0]:
            lo = 0
            hi = 0
        elif val >= a[-1]:
            lo = len(a) - 1
            hi = len(a) - 1
        idx_lo.append(lo)
        idx_hi.append(hi)
    return idx_lo, idx_hi
```

**Parameters:**
- `query`: Query values `v` [S2, unofficial].
- `key`: Key values `a` [S2, unofficial].

**Edge Cases and Pitfalls:**
- If `v` is out of range `[a[0], a[-1]]`, `idx_lo` and `idx_hi` are set to the first or last index of `a` [S1, unofficial].
## Subtopics

### [Step Function Utilities](21375-step-function-utilities.md)
A set of utility functions for manipulating step functions (piecewise constant functions) defined by bin edges $t$ and values $y$, used for sampling, integration, and dilation in volume rendering contexts. It provides operations to query values, compute inner/outer measures for loss functions, and dilate weights, building on [Searchsorted](7938-searchsorted.md).

### [Adjacent Neighbors in Dimension 1](22143-adjacent-neighbors-in-dimension-1.md)
This method determines the empty integer intervals immediately adjacent to a query interval $I$ within a sorted collection of existing intervals $I_1$. It returns a pair $(C_l, C_r)$ representing the gap between $I$ and its nearest left neighbor, and the gap between $I$ and its nearest right neighbor, respectively. It is a subroutine for the Sweep-Line Algorithm 5.2 implementation.

#### Binary Search within Dimension 1
A binary search subroutine used by the Adjacent Neighbors Algorithm to find the interval $I_1[m_1]$ with an endpoint closest to a target integer $T_1$ in Dimension 1, searching in a specified direction (`sign`) [S3, unofficial].

**Inputs:**
- `a1`, `b1`: Natural numbers representing the search range endpoints, where $a_1 < b_1$ [S3, unofficial].
- `T1`: A target integer to search for [S3, unofficial].
- `I1`: A sorted array of intervals [S3, unofficial].
- `sign`: An integer in $\{-1, 1\}$ determining whether to search to the left (-1) or right (+1) of the target [S3, unofficial].

**Outputs:**
- `I`: The interval $I_1[m_1]$ with endpoint $x$ closest to $T_1$ searched for in the direction of `sign` [S3, unofficial].
- `signo`: An integer in $\{-1, 1\}$, where -1 indicates $x$ is a left endpoint and +1 indicates $x$ is a right endpoint [S3, unofficial].

**Steps:**
1. Initialize $m_1 = \lfloor (a_1 + b_1) / 2 \rfloor$ [S3, unofficial].
2. If `sign` is -1:
   - Initialize `signo` to -1 (defaulting to a Left Endpoint) [S3, unofficial].
   - While $a_1 < m_1$:
     - If $\max(I_1[m_1]) < T_1$, set $a_1 = m_1$ and `signo` = +1 [S3, unofficial].
     - Else if $\min(I_1[m_1]) < T_1$, set $a_1 = m_1$ and `signo` = -1 [S3, unofficial].
     - Else, set $b_1 = m_1$ [S3, unofficial].
     - Update $m_1 = \lfloor (a_1 + b_1) / 2 \rfloor$ [S3, unofficial].
3. Else if `sign` is 1:
   - Initialize `signo` to +1 (defaulting to a Right Endpoint) [S3, unofficial].
   - While $m_1 < b_1$:
     - If $T_1 < \min(I_1[m_1])$, set $b_1 = m_1$ and `signo` = -1 [S3, unofficial].
     - Else if $T_1 < \max(I_1[m_1])$, set $b_1 = m_1$ and `signo` = +1 [S3, unofficial].
     - Else, set $a_1 = m_1$ [S3, unofficial].
     - Update $m_1 = \lfloor (a_1 + b_1) / 2 \rfloor$ [S3, unofficial].
4. Return $(I_1[m_1], \text{signo})$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_search_dim1(a1, b1, T1, I1, sign):
    """
    Binary search within dimension 1 to find the interval with endpoint closest to T1.
    
    Args:
        a1: Start index of search range.
        b1: End index of search range.
        T1: Target integer.
        I1: Sorted array of intervals. Each interval I1[i] has min and max.
        sign: Direction of search (-1 for left, 1 for right).
        
    Returns:
        I: The interval I1[m1].
        signo: -1 if closest endpoint is left, +1 if right.
    """
    m1 = (a1 + b1) // 2
    
    if sign == -1:
        signo = -1  # Default to Left Endpoint
        while a1 < m1:
            if I1[m1].max() < T1:
                a1 = m1
                signo = 1
            elif I1[m1].min() < T1:
                a1 = m1
                signo = -1
            else:
                b1 = m1
            m1 = (a1 + b1) // 2
    elif sign == 1:
        signo = 1  # Default to Right Endpoint
        while m1 < b1:
            if T1 < I1[m1].min():
                b1 = m1
                signo = -1
            elif T1 < I1[m1].max():
                b1 = m1
                signo = 1
            else:
                a1 = m1
            m1 = (a1 + b1) // 2
            
    return I1[m1], signo
```

## Operating characteristics
Not given in the sources.
## Background
The method is described in the context of the InstantSplat project [S1, unofficial]. It is utilized in the compression of voxelized vector field data by boxes [S3, unofficial].
## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S3] Compression of Voxelized Vector Field Data by Boxes is Hard, https://doi.org/10.48550/arxiv.2510.20801, fetched 2026-10-26 (unofficial)

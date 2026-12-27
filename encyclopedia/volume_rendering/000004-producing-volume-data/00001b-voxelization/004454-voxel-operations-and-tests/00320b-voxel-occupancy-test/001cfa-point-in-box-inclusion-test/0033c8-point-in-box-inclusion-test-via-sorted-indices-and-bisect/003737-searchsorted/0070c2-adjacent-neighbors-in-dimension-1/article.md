# Adjacent Neighbors in Dimension 1

Also called: AdjacentNeighbors, Adjacent Neighbors in Dimension 1 of an Interval

## Overview
This method determines the empty integer intervals immediately adjacent to a query interval $I$ within a sorted collection of existing intervals $I_1$ [S1, unofficial]. It returns a pair $(C_l, C_r)$ representing the gap between $I$ and its nearest left neighbor, and the gap between $I$ and its nearest right neighbor, respectively [S1, unofficial]. It is a subroutine for the Sweep-Line Algorithm 5.2 implementation [S1, unofficial].

## How it works
**Inputs:**
*   $I$: The query interval, defined as $[a, b]$ where $a, b \in \mathbb{R}$ [S1, unofficial].
*   $I_1$: A sorted array of $N$ intervals $\{I_1[0], \dots, I_1[N-1]\}$ [S1, unofficial].

**Outputs:**
*   $C_l$: The interval adjacent to $I$ on the left, between $I$ and an interval from $I_1$, or the left endpoint of $I$ if no gap exists [S1, unofficial].
*   $C_r$: The interval adjacent to $I$ on the right, between $I$ and an interval from $I_1$, or the right endpoint of $I$ if no gap exists [S1, unofficial].

**Data Structures:**
*   $I_1$ is stored as a sorted array of intervals, each with minimum endpoint $\min(I_k)$ and maximum endpoint $\max(I_k)$ [S1, unofficial].
*   Access to $\min(I_k)$ and $\max(I_k)$ is $O(1)$ [G].
*   The binary search operates on array indices [S1, unofficial].

**Algorithm Steps:**
1. Initialize $imin = \min(I) - 1$ and $imax = \max(I) + 1$ [S1, unofficial].
2. Perform a binary search for the closest integer key to $imin$ in $I_1$, searching in the $-1$ direction, to obtain interval $I_l$ and $sign_l$ [S1, unofficial].
3. If $sign_l = +1$, set $C_l = [\max(I_l) + 1, imin]$ [S1, unofficial]. Else, set $C_l = [imin + 1, imin + 1]$ [S1, unofficial].
4. Perform a binary search for the closest integer key to $imax$ in $I_1$, searching in the $+1$ direction, to obtain interval $I_r$ and $sign_r$ [S1, unofficial].
5. If $sign_r = -1$, set $C_r = [imax, \min(I_r) - 1]$ [S1, unofficial]. Else, set $C_r = [imax - 1, imax - 1]$ [S1, unofficial].
6. Return the pair $(C_l, C_r)$ [S1, unofficial].

**Formulas:**
$$C_l = \begin{cases} [\max(I_l) + 1, \min(I) - 1] & \text{if } sign_l = +1 \\ [\min(I), \min(I)] & \text{otherwise} \end{cases}$$
$$C_r = \begin{cases} [\max(I), \min(I_r) - 1] & \text{if } sign_r = -1 \\ [\max(I), \max(I)] & \text{otherwise} \end{cases}$$
where $imin = \min(I) - 1$ and $imax = \max(I) + 1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adjacent_neighbors(I, I1):
    """
    Finds adjacent empty intervals around I in sorted I1.
    I: tuple (min_val, max_val)
    I1: list of tuples [(min1, max1), (min2, max2), ...], sorted by min_val
    Returns: (Cl, Cr) where Cl and Cr are tuples (start, end)
    """
    # Step 1: Initialize boundaries
    imin = I[0] - 1
    imax = I[1] + 1
    
    # Step 2: Find Left Neighbor
    Il, signl = binary_search_dim1(0, len(I1) - 1, imin, I1, -1)
    
    if signl == 1:
        # Gap exists between right endpoint of Il and left of I
        Cl = (Il[1] + 1, imin)
    else:
        # No gap, return left endpoint of I
        Cl = (imin + 1, imin + 1)
        
    # Step 3: Find Right Neighbor
    Ir, signr = binary_search_dim1(0, len(I1) - 1, imax, I1, 1)
    
    if signr == -1:
        # Gap exists between right of I and left endpoint of Ir
        Cr = (imax, Ir[0] - 1)
    else:
        # No gap, return right endpoint of I
        Cr = (imax - 1, imax - 1)
        
    return (Cl, Cr)

def binary_search_dim1(a1, b1, T1, I1, sign):
    """
    Binary search within dimension 1.
    a1, b1: search range indices [a1, b1]
    T1: target integer
    I1: sorted array of intervals
    sign: -1 (search left) or +1 (search right)
    Returns: (interval, signo)
    """
    m1 = (a1 + b1) // 2
    
    if sign == -1:
        signo = -1  # Default to Left Endpoint
        while a1 < m1:
            if I1[m1][1] < T1:
                a1 = m1
                signo = 1  # Found a right endpoint < T1
            elif I1[m1][0] < T1:
                a1 = m1
                signo = -1 # Found a left endpoint < T1
            else:
                b1 = m1
            m1 = (a1 + b1) // 2
    else:  # sign == 1
        # Completed from standard binary search logic [G]
        signo = 1  # Default to Right Endpoint
        while a1 < m1:
            if I1[m1][0] > T1:
                b1 = m1
                signo = -1 # Found a left endpoint > T1
            elif I1[m1][1] > T1:
                b1 = m1
                signo = 1  # Found a right endpoint > T1
            else:
                a1 = m1
            m1 = (a1 + b1) // 2
            
    return (I1[a1], signo)
```

**Parameters:**
*   $I$: Query interval.
*   $I_1$: Sorted collection of intervals.
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Empty $I_1$:** The source does not explicitly define the behavior for $N=0$, but the algorithm's `else` branches logically default $C_l$ and $C_r$ to the boundary points of $I$ [S1, unofficial].
*   **Precision:** The source defines $a, b \in \mathbb{R}$ but uses integer arithmetic for boundaries, implying the method operates on integer keys derived from the interval endpoints [S1, unofficial].
*   **Sign Logic:** $sign_l = +1$ indicates the closest interval to the left ends before $imin$, creating a gap. If the closest interval starts after $imin$, $sign_l = -1$, and $C_l$ collapses to a point [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(\log N)$ for the two binary searches, where $N$ is the number of intervals in $I_1$ [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space, assuming $I_1$ is provided [G].
*   **Strengths:** Efficiently identifies empty gaps for sweep-line processing without iterating through all intervals [G].
*   **Limitations:** Requires $I_1$ to be sorted and relies on discrete integer coordinate assumptions [S1, unofficial].

## Background
This method is described in the context of compressing voxelized vector field data [S1, unofficial]. It serves as a subroutine for the "Sweep-Line Algorithm 5.2" implementation [S1, unofficial].

## Sources
[S1] Compression of Voxelized Vector Field Data by Boxes is Hard, https://doi.org/10.48550/arxiv.2510.20801, fetched 2026-10-26 (unofficial)

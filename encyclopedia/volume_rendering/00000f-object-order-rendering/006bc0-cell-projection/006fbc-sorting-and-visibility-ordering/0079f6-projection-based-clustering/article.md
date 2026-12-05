# Projection-based Clustering

Also called: Clustering Objects of the Same Size, Divisive Clustering

## Overview
Projection-based Clustering is a divisive clustering algorithm that groups geometric objects into clusters based on spatial proximity to accelerate volume rendering and ray tracing [S1]. It identifies groups of objects close enough to be processed together by verifying $\delta$-connectivity along all three principal axes ($x, y, z$) [S1]. It distinguishes itself from sibling methods by enforcing a strict 3-axis projection check for cluster validity, ensuring only objects forming a connected component in every dimension are grouped, whereas [Topological Sort for Cell Projection](999-topological-sort-for-cell-projection.md) relies on topological constraints and [Parallelized Accurate Sorting for Projected Tetrahedra](1128-parallelized-accurate-sorting-for-projected-tetrahedra.md) focuses on parallel sorting primitives [S1].

## How it works
The algorithm operates in two phases: filtering objects by size to ensure comparable scales, and then iteratively isolating clusters using the `Isolate` and `Cluster3d` procedures [S1].

### Inputs and Outputs
*   **Input:** An array `dataSet` containing $n$ objects. Each object $o_i$ has a defined length $\text{length}(o_i)$ and geometric bounds (left/right points along axes) [S1].
*   **Output:** A stack `stackOfCPC` containing Cluster or Potential Cluster (CPC) structures [S1]. A CPC is a final cluster if it satisfies property $\pi_{xyz}$ (connected in all three axes); otherwise, it is a potential cluster to be subdivided [S1].

### Data Structures
**Filter $\mathcal{F}$:**
A strictly increasing sequence of positive real numbers $\{f_1, \dots, f_m\}$ used to group objects by size [S1].
*   $d_{inf} = \inf_i \text{length}_i$ and $d_{sup} = \sup_i \text{length}_i$ [S1].
*   The filter partitions the range $[d_{inf}, d_{sup})$ into intervals $[f_k, f_{k+1})$ [S1].
*   Level $k$ average length: $\widehat{f}_k = (f_k + f_{k+1})/2$ [S1].
*   $L_k$: Set of objects with lengths in $[f_k, f_{k+1})$ [S1].

**CPC Structure:**
Each entry in the stack is a CPC with the following fields [S1]:
1.  `index1`, `index2`: Integer indices defining the range $[index1, index2]$ in the `dataSet` array.
2.  `dir`: Integer flag indicating the last direction checked (1 for $x$, 2 for $y$, 3 for $z$).
3.  `stable`: Integer counter indicating how many directions have satisfied property $\pi$. A CPC is a final cluster if `stable` = 3 [S1].

### Parameters
*   **Connectivity Coefficient $\alpha$:** A small positive real number [S1].
*   **Connectivity Threshold $\delta_k$:** For objects in filter level $k$, $\delta_k = \alpha \widehat{f}_k$ [S1].
*   **Typical Value:** $\alpha = 0.01$. The algorithm is not sensitive to $\alpha$; values between 0.001 and 0.08 yield practically no change [S1].

### Definitions
*   **$\delta$-connected:** Two objects $o_i$ and $o_j$ are $\delta$-connected if their distance $d(o_i, o_j) < \delta$ [S1].
*   **$\delta$-cSet:** A set $\mathcal{O}$ is a $\delta$-cSet if $\forall i \in 1 \dots n$, there exists $j \neq i$ such that $d(o_i, o_j) < \delta$ [S1].
*   **Property $\pi_x$:** A set $\mathcal{O}$ has property $\pi_x$ if the projections of its objects along the $x$-axis form a $\delta$-cSet [S1].
*   **Cluster:** A set $\mathcal{O}$ is a cluster if it has property $\pi_{xyz}$ (i.e., $\pi_x$, $\pi_y$, and $\pi_z$ all hold) [S1].
*   **Potential Cluster (CPC):** A set with property $\pi$ along one or two axes [S1].

### Algorithm Steps

#### 1. Filtering
1.  Compute $d_{inf}$ and $d_{sup}$ from all object lengths [S1].
2.  Construct filter $\mathcal{F}$ such that $d_{inf} \in [f_1, f_2)$ and $d_{sup} \in [f_{m-1}, f_m)$ [S1].
3.  Assign each object $o_i$ to level $k$ if $\text{length}(o_i) \in [f_k, f_{k+1})$ [S1].
4.  Compute $\delta_k = \alpha \widehat{f}_k$ for each level [S1].

#### 2. Clustering (Cluster3d)
The main loop manages a "double stack" (`stackOfCPC`) which acts as both a bottom stack for potential clusters and a top stack for final clusters [S1].
1.  Initialize `pc` with `index1 = 1`, `index2 = n`, `dir = 0`, `stable = 0` [S1].
2.  Push `pc` onto the bottom of `stackOfCPC` [S1].
3.  While the bottom stack is not empty:
    a. Pop `pc` from the bottom stack.
    b. Determine next direction: `aDir = (pc.dir % 3) + 1` (cycles 1→2→3→1; the source uses `(pc.dir + 1)%3` with 0-based internal indexing, mapped here to 1-based axes) [S1].
    c. Call `Isolate(dataSet, pc.index1, pc.index2, aDir, stackOfCPC)`.
    d. Increment `stable` for the CPC returned by `Isolate` [S1].
    e. Check if the top cluster on the bottom stack is stable (`stable == 3`). If so, pop it from the bottom stack and push it to the top stack (final clusters) [S1].

#### 3. Isolation (Isolate)
`Isolate` processes a range of objects sorted along a specific direction `aDir` to find subsets that satisfy the $\delta$-connectivity condition along that axis [S1].
1.  Pop a CPC `pc` from `stackOfCPC` (used as a temporary buffer for splitting) [S1].
2.  Sort `dataSet[pc.index1 ... pc.index2]` by increasing leftmost point along `aDir` [S1].
3.  Initialize `pc.index1 = n1`, `pc.dir = aDir`, `pc.stable = 0` [S1].
4.  Iterate $i$ from $n1 + 1$ to $n2$:
    a. Calculate distance $d(s_i, s_{i-1})$ [S1].
    b. If $d(s_i, s_{i-1}) < \delta_k$ (where $k$ is the filter level of the objects):
        i. If $s_{i-1}.right > s_i.right$ (overlap inversion):
            Exchange $s_i$ and $s_{i-1}$ [S1].
        ii. Continue to next $i$.
    c. Else (gap is too large):
        i. Set `pc.index2 = i - 1`.
        ii. Push `pc` onto `stackOfCPC`.
        iii. Set `pc.index1 = i`.
        iv. Set `pc.dir = aDir`, `pc.stable = 0` [S1].
5.  After loop, set `pc.index2 = n2` and push `pc` onto `stackOfCPC` [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class CPC:
    def __init__(self):
        self.index1 = 0
        self.index2 = 0
        self.dir = 0
        self.stable = 0

def Isolate(dataSet, n1, n2, aDir, stackOfCPC, alpha, avg_length_k):
    """
    Isolates clusters along aDir within dataSet[n1...n2].
    aDir: 1 (x), 2 (y), 3 (z)
    """
    pc = stackOfCPC.pop()
    # Sort by leftmost point along aDir
    key_func = lambda o: (o.min_x if aDir == 1 else o.min_y if aDir == 2 else o.min_z)
    subset = sorted(dataSet[n1:n2+1], key=key_func)
    for i in range(n1, n2 + 1):
        dataSet[i] = subset[i - n1]

    pc.index1 = n1
    pc.dir = aDir
    pc.stable = 0
    delta = alpha * avg_length_k

    for i in range(n1 + 1, n2 + 1):
        si = dataSet[i]
        si_prev = dataSet[i-1]
        # Euclidean distance between object centers [G]
        d = math.sqrt((si.center_x - si_prev.center_x)**2 +
                      (si.center_y - si_prev.center_y)**2 +
                      (si.center_z - si_prev.center_z)**2)
        if d < delta:
            right_prev = si_prev.max_x if aDir == 1 else si_prev.max_y if aDir == 2 else si_prev.max_z
            right_curr = si.max_x if aDir == 1 else si.max_y if aDir == 2 else si.max_z
            if right_prev > right_curr:
                # Swap si and si_prev
                dataSet[i-1] = si
                dataSet[i] = si_prev
        else:
            pc.index2 = i - 1
            stackOfCPC.push(pc)
            pc = stackOfCPC.pop()
            pc.index1 = i
            pc.dir = aDir
            pc.stable = 0

    # Source pseudocode sets pc.index2 = i after loop; corrected to n2 for inclusive bounds [G]
    pc.index2 = n2
    stackOfCPC.push(pc)
    return pc

def Cluster3d(dataSet, n, alpha, avg_length_k):
    """
    Main clustering algorithm.
    avg_length_k: average length for the filter level of the objects
    """
    stackOfCPC = []
    final_stack = []

    pc = CPC()
    pc.index1 = 1
    pc.index2 = n
    pc.dir = 0
    pc.stable = 0
    stackOfCPC.append(pc)

    while stackOfCPC:
        pc = stackOfCPC.pop()
        # Cycle directions: 0->1, 1->2, 2->3, 3->1
        aDir = (pc.dir % 3) + 1
        last_pc = Isolate(dataSet, pc.index1, pc.index2, aDir, stackOfCPC, alpha, avg_length_k)
        
        # Increment stable count for the CPC that just passed the check [G]
        last_pc.stable += 1

        # Check if the top cluster on the bottom stack is stable
        if stackOfCPC and stackOfCPC[-1].stable == 3:
            final_stack.append(stackOfCPC.pop())
        elif last_pc.stable == 3:
            final_stack.append(last_pc)

    return final_stack
```

### Edge Cases and Pitfalls
*   **Precision:** Distance calculations must use sufficient precision to correctly evaluate $d(o_i, o_j) < \delta_k$ [S1].
*   **Boundaries:** The filter boundaries $f_k$ must strictly cover the range $[d_{inf}, d_{sup})$ [S1].
*   **Degenerate Input:** If all objects are identical in size and position, they form a single cluster. If all are far apart, each forms a cluster of size 1 [S1].
*   **Stability Counter:** The `stable` counter must be incremented correctly when a CPC passes the $\pi$ check for a direction. The source pseudocode does not explicitly show the increment logic, but the definition implies `stable` counts the number of axes satisfying $\pi$ [S1].

## Operating characteristics
*   **Time Complexity:** `Isolate` runs in $O(n \log n)$ due to the sort step, with $O(1)$ swap operations [S1]. `Cluster3d` has best case complexity $\Omega(n \log n)$ and worst case $O(n^2 \log n)$, where the worst case occurs when each application of `Isolate` removes one item from a cluster [S1]. In experiments, the ratio $\sum (N_i \log N_i) / n \log n$ (where $N_i$ is the cardinal of subsets treated by `Isolate`) was in the interval $[3.0, 5.0]$, indicating running time is close to the lower bound [S1].
*   **Memory Complexity:** $O(n)$ for storing the objects and the stack of CPCs. The double stack never overlaps and uses at most $n$ entries [S1].
*   **Strengths:** Efficient for scenes with objects of similar sizes; output-sensitive; simple implementation [S1].
*   **Limitations:** Worst-case quadratic behavior; requires pre-filtering by size [S1].

## Background
Projection-based Clustering was introduced in the paper "Filtering, Clustering and Hierarchy Construction: a New Solution for Ray-Tracing Complex Scenes" [S1]. It is used in volume rendering and ray tracing to accelerate visibility determination by grouping objects that are spatially close and of similar scale [S1].

## Sources
[S1] Filtering, Clustering and Hierarchy Construction: a New Solution for Ray-Tracing Complex Scenes, https://doi.org/10.1111/1467-8659.1430371, fetched 2026-10-26

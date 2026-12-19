# LOD Assignment Algorithm


## Overview
The LOD Assignment Algorithm is a greedy method for assigning levels of detail (LOD) to subvolumes in a volume rendering pipeline to minimize visual error density subject to a maximum working set size constraint ($S_{max}$) [S1]. It builds on [Error-based and Statistical Prediction](15224-error-based-and-statistical-prediction.md) by taking a pre-sorted list of potential LOD upgrades and deterministically selecting the highest possible LOD for each block until the memory budget is exhausted [S1]. It sets itself apart from sibling methods like [Level-of-Detail Selection](6114-level-of-detail-selection.md) by using a specific greedy heuristic based on error density rather than simple thresholding or histogram binning, and it avoids the exponential complexity of exact integer programming solvers [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sorted list $L$ of potential LOD assignments, where each entry contains a block index and a target LOD level [S1]. An array $B$ mapping each subvolume block index to its current assigned LOD level [S1]. The total number of subvolumes is denoted $N_{subvols}$ [S1]. The maximum allowed working set size is $S_{max}$ in bytes [S1].
*   **Output:** The updated array $B$ containing the final LOD assignment for each subvolume block [S1].

**Data Structures:**
*   $L$: A list of tuples or objects. Each element $L[i]$ has fields `block` (integer index) and `lod` (integer level) [S1]. The list is sorted such that the heuristic $A_{i,j}$ is non-decreasing [S1].
*   $B$: An array of integers, indexed by block ID. $B[k]$ stores the current LOD level for block $k$ [S1].
*   $S_{total}$: A scalar integer representing the current total memory size of the working set [S1].

**Algorithm Steps:**
1. Initialize the total working set size $S_{total}$ by assuming all subvolumes are at the lowest detail level (LOD 1) [S1]. This is calculated as the number of subvolumes multiplied by the size of LOD level 1 for a single subvolume:
   $$ S_{total} := N_{subvols} \times \text{getSubVolSizeForLOD}(1) $$ [S1]
2. Iterate through the sorted list $L$ with index $i$ from $1$ to $L.length$ [S1]. The loop continues only if the current total size exceeds the maximum allowed size ($S_{total} > S_{max}$) [S1].
3. For each entry $L[i]$, check if the current LOD assigned to the block $L[i].block$ is lower than the proposed LOD $L[i].lod$ [S1]. If $B[L[i].block] < L[i].lod$, proceed to update the assignment [S1].
4. Subtract the size of the current LOD for block $L[i].block$ from $S_{total}$:
   $$ S_{total} -= \text{getSubVolSizeForLOD}(B[L[i].block]) $$ [S1]
5. Update the assignment for block $L[i].block$ to the new LOD:
   $$ B[L[i].block] := L[i].lod $$ [S1]
6. Add the size of the new LOD for block $L[i].block$ to $S_{total}$:
   $$ S_{total} += \text{getSubVolSizeForLOD}(B[L[i].block]) $$ [S1]
7. Continue to the next entry in $L$ [S1]. If $S_{total} \le S_{max}$, the loop terminates, and the algorithm ends [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assign_lod(L, B, N_subvols, S_max, get_subvol_size_for_lod):
    """
    L: List of tuples (block_index, lod_level), sorted by ascending error density heuristic.
    B: Array mapping block_index -> current_lod_level.
    N_subvols: Integer, total number of subvolumes.
    S_max: Integer, maximum allowed working set size in bytes.
    get_subvol_size_for_lod: Function returning size in bytes for a given LOD level.
    Returns: Updated B array.
    """
    # Step 1: Initialize total size assuming all blocks are at LOD 1
    S_total = N_subvols * get_subvol_size_for_lod(1)
    
    # Step 2: Iterate through sorted list
    for i in range(len(L)):
        # Continue loop only if S_total > S_max
        if S_total <= S_max:
            break
            
        block_idx = L[i].block
        proposed_lod = L[i].lod
        current_lod = B[block_idx]
        
        # Step 3: Check if upgrade is needed
        if current_lod < proposed_lod:
            # Step 4: Remove old size
            S_total -= get_subvol_size_for_lod(current_lod)
            
            # Step 5: Update assignment
            B[block_idx] = proposed_lod
            
            # Step 6: Add new size
            S_total += get_subvol_size_for_lod(proposed_lod)
            
    return B
```

**Parameters:**
*   $L$: List produced by sorting potential LOD assignments in ascending order of heuristic $A_{i,j}$ (error density) [S1].
*   $B$: Array mapping each subvolume block index to its current assigned LOD level [S1].
*   $N_{subvols}$: Total number of subvolumes [S1].
*   $S_{max}$: Maximum allowed working set size in bytes [S1].

**Edge Cases and Pitfalls:**
*   When the $S_{max}$ constraint is too low for a feasible solution, the algorithm gracefully results in the lowest detail level being specified for all blocks [S1].

## Subtopics

### Greedy LOD Assignment
This is the primary implementation of the LOD Assignment Algorithm described above [S1]. It sorts potential LOD assignments by the error density heuristic and then greedily assigns levels of detail [S1]. The running time is unaffected by the target interval of interest because it simply sorts and assigns [S1]. Its computational complexity is $O(N \lg N)$, where $N$ is linearly proportional to the number of subvolumes [S1]. On the QVAPOR data set, it took 0.1s compared to GLPK's 7625.6s [S1]. On the MIXFRAC data set, it took 0.2s compared to GLPK's 142.1s [S1]. It substantially outperforms general integer programming methods (like GLPK) because those methods are exponential in the worst case, whereas this greedy approach is polynomial [S1]. The results are consistently very close to the optimal solution produced by direct integer programming [S1].

### Multivariate LOD Assignment
An extension of the LOD selection optimization to handle $C$ guiding variables simultaneously [S1]. The objective function is the sum of univariate objective functions, and constraints are the logical conjunction of univariate constraint sets [S1].
**Formulas:**
The constraint for the total size is:
$$ \sum_{k=1}^{C} \sum_{i=1}^{N_k} S_{k,i,L} \le S_{max} $$
where $S_{k,i,j}$ is the load size of LOD $j$ of block $i$ of variable $k$, $N_k$ is the number of subvolumes in variable $k$, $M$ is the number of levels of detail, and $C$ is the number of variables [S1].
The level constraint is:
$$ 1 \le L_{k,i} \le M; \quad L_{k,i} \in \mathbb{Z} $$
The binary linear integer programming formulation is:
$$ \argmin_H \left( \sum_{k=1}^{C} \sum_{i=1}^{N_k} \sum_{j=1}^{M} E_{k,i}(a_{k,j}) H_{k,i,j} \right) $$
with constraints:
$$ \sum_{k=1}^{C} \sum_{i=1}^{N_k} \sum_{j=1}^{M} H_{k,i,j} S_{k,i,j} \le S_{max} $$
$$ \sum_{j=1}^{M} H_{k,i,j} = 1; \quad 1 \le i \le N; \quad i \in \mathbb{Z}; \quad 1 \le k \le C; \quad k \in \mathbb{Z} $$
where $a_{k,j}$ is the sampling frequency for level of detail index $j$ of variable $k$ [S1].
**Pitfall:** If the $S_{max}$ constraint is too low for a feasible solution, the algorithm gracefully results in the lowest detail level being specified for all blocks [S1].

## Operating characteristics
*   **Time Complexity:** $O(N \lg N)$, where $N$ is linearly proportional to the number of subvolumes [S1]. This is dominated by the sorting step [S1].
*   **Memory Complexity:** Linear with respect to the number of subvolumes and LOD levels for storing the list $L$ and array $B$ [S1].
*   **Measured Performance:** On the QVAPOR data set, the greedy algorithm took 0.1s [S1]. On the MIXFRAC data set, it took 0.2s [S1]. In contrast, GLPK took 7625.6s and 142.1s respectively [S1].
*   **Scaling:** The running time is unaffected by the target interval of interest [S1].
*   **Strengths:** Substantially faster than general integer programming methods (e.g., GLPK) while producing results very close to the optimal solution [S1]. The pre-step of histogram spectra computation is embarrassingly parallel [S1].
*   **Limitations:** Greedy approach may not find the global optimum, though sources indicate it is "very close" [S1].
*   **When to use:** When real-time or near-real-time LOD assignment is required for large volumes with tight memory constraints [S1].
*   **When not to use:** When the absolute optimal solution is required and computational time is not a constraint, or when the problem size is small enough for integer programming solvers to be feasible [S1].

## Background
The LOD Assignment Algorithm was introduced in the context of multivariate time-varying volume LOD selection [S1]. It addresses the problem of selecting levels of detail for volume rendering to balance visual quality and memory usage [S1]. The method was developed to overcome the impractical computational complexity of solving the underlying NP-hard integer programming problem directly [S1]. It is used in visualization workflows involving multiple guiding variables, such as weather simulations with cloud and water vapor fields [S1].

## Sources
[S1] Histogram spectra for multivariate time-varying volume LOD selection, https://zenodo.org/records/1275223, fetched 2026-10-26

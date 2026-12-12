# Layered Splat Scheduling (Case I)

Also called: Layered splats with segmented objects scheduling, Problem 1

## Overview
Layered Splat Scheduling (Case I) is a scheduling method for delivering layered 3D Gaussian splats where objects are segmented, allowing the scheduler to select both specific objects and their quality layers [S1]. It solves the problem of maximizing total visual utility under variable bandwidth constraints by formulating the selection as a precedence-constrained generalized assignment problem [S1]. Unlike Case II, which lacks object segmentation and offers only coarse-grained layer control, Case I provides fine-grained control over which objects and layers to download, enabling selective rendering of specific scene components [S1].

## How it works
The method determines which splats to download in each time slot to maximize utility while respecting bandwidth limits and layer precedence constraints [S1].

**Inputs and Outputs:**
*   **Inputs:**
    *   $J$: Set of objects.
    *   $L_j$: Set of layers for object $j$.
    *   $\Delta U_{jl}[t]$: Utility gain of downloading layer $l$ of object $j$ at time $t$.
    *   $\Delta c_{jl}$: Cost (size) of downloading layer $l$ of object $j$.
    *   $B[t]$: Available predicted bandwidth at time $t$.
    *   $T$: Set of time slots.
*   **Outputs:**
    *   Binary decision variables $x_{jl}[t]$ indicating if layer $l$ of object $j$ is downloaded at time $t$ [S1].

**Data Structures:**
*   $x_{jl}[t]$: Binary variable, 1 if layer $l$ of object $j$ is downloaded in time slot $t$, 0 otherwise [S1].
*   $y_{jl}[t]$: Helper variable, 1 if layer $l$ of object $j$ has been downloaded before time slot $t$, 0 otherwise [S1].

**Formulas:**
The problem is defined as maximizing total utility subject to bandwidth, uniqueness, and precedence constraints [S1]:

$$
\max_{x,y} \sum_{t} \sum_{j} \sum_{l} \Delta U_{jl}[t] y_{jl}[t]
$$

Subject to:
1.  **Bandwidth Constraint:** The total size of downloaded splats in time slot $t$ must not exceed available bandwidth $B[t]$ [S1]:
    $$
    \sum_{j} \sum_{l} \Delta c_{jl} x_{jl}[t] \le B[t] \quad \forall t
    $$
2.  **Uniqueness Constraint:** Each layer of each object can be downloaded only once over the entire duration [S1]:
    $$
    \sum_{t} x_{jl}[t] \le 1 \quad \forall j, l
    $$
3.  **Precedence Constraint:** Layer $l$ can only be downloaded if the preceding layer $l-1$ has been downloaded in a previous time slot [S1]:
    $$
    x_{jl}[t] \le y_{j,l-1}[t] \quad \forall j, l, t
    $$
    where $y_{j,l-1}[t]$ is 1 if layer $l-1$ of object $j$ has been downloaded before $t$ [S1].
4.  **Helper Variable Definition:** Tracks previously downloaded splats [S1]:
    $$
    y_{jl}[t] = \sum_{t' < t} x_{jl}[t'] \quad \forall j, l, t
    $$
5.  **Binary Constraints:**
    $$
    x_{jl}[t], y_{jl}[t] \in \{0, 1\} \quad \forall j, t
    $$

**Algorithm:**
The full problem is NP-Hard [S1]. However, for a single time slot, it reduces to a Multiple Choice Knapsack Problem (MCKP) [S1].

1.  **Solve for a single time slot:** Reduce Problem 1 to an MCKP [S1].
2.  **Dynamic Programming:** Solve the MCKP using dynamic programming in pseudo-polynomial time [S1].
3.  **Iterate:** Repeat for each time slot $t$ using predicted bandwidth $B[t]$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_single_slot(objects, layers, utilities, costs, bandwidth, downloaded_history):
    """
    Solves the scheduling problem for a single time slot using dynamic programming.
    objects: list of object IDs
    layers: dict mapping object_id -> list of layer IDs (sorted ascending)
    utilities: dict mapping (obj_id, layer_id) -> utility value
    costs: dict mapping (obj_id, layer_id) -> cost size
    bandwidth: int, available bandwidth for this slot
    downloaded_history: dict mapping (obj_id, layer_id) -> bool, tracks prior downloads
    
    Returns: dict mapping (obj_id, layer_id) -> bool for selected splats
    """
    # Filter valid items based on precedence: layer l can be picked only if l-1 is already downloaded
    valid_items = []
    for obj in objects:
        for layer in layers[obj]:
            prev_layer = layer - 1
            if layer == 0 or downloaded_history.get((obj, prev_layer), False):
                valid_items.append({
                    'obj': obj,
                    'layer': layer,
                    'value': utilities[(obj, layer)],
                    'weight': costs[(obj, layer)]
                })
    
    n = len(valid_items)
    # dp[w] = max utility with capacity w
    dp = [0] * (bandwidth + 1)
    # Track which items are selected for each capacity to reconstruct solution
    selected_items = [[False] * n for _ in range(bandwidth + 1)]
    
    for i in range(n):
        item = valid_items[i]
        for w in range(bandwidth, item['weight'] - 1, -1):
            if dp[w - item['weight']] + item['value'] > dp[w]:
                dp[w] = dp[w - item['weight']] + item['value']
                selected_items[w] = selected_items[w - item['weight']][:]
                selected_items[w][i] = True
    
    # Reconstruct solution
    selected = {}
    for i, is_selected in enumerate(selected_items[bandwidth]):
        if is_selected:
            selected[(valid_items[i]['obj'], valid_items[i]['layer'])] = True
    return selected
```

**Edge Cases and Pitfalls:**
*   **NP-Hardness:** The general problem is NP-Hard, so exact solutions for multiple time slots with complex dependencies are intractable [S1].
*   **Prediction Errors:** Bandwidth and viewport predictions are imperfect, which affects the optimality of the single-slot greedy approach [S1].
*   **Partial Downloads:** Layers can be partially downloaded across time slots, but within a single slot, precedence must be respected relative to previous slots [S1].

## Subtopics

### L3GS with Object Segmentation
A configuration where the scheduler has flexibility to choose both objects and layers, resulting in a larger selection space compared to non-segmented layered splats (Case II) [S1]. The scheduler can selectively render specific objects by excluding others, such as excluding a truck to render only the background or rendering only the truck splats [S1]. Rendering only the truck splats takes 25.9% of the total splats [S1]. This approach enables more efficient rendering based on user preferences, such as prioritizing foreground objects [S1].

## Operating characteristics
*   **Complexity:** The general problem is NP-Hard [S1]. The single-time-slot reduction is solvable in pseudo-polynomial time via dynamic programming [S1].
*   **Performance:** Incorporating object-level decisions enhances performance compared to non-segmented layered splats (Case II) [S1].
*   **Strengths:** Fine-grained control over scene content; allows selective rendering of specific objects [S1].
*   **Limitations:** Relies on accurate bandwidth and viewport predictions, which are difficult to obtain far into the future [S1].

## Background
The method is part of the L3GS (Layered 3D Gaussian Splats) system, introduced by Yi-Zhen Tsai, Xuechen Zhang, Zheng Li, and Jiasi Chen in 2025 [S1]. It addresses the challenge of delivering 3D Gaussian splats over variable network conditions by leveraging semantic segmentation of 3D scenes into objects and layers [S1].

## Sources
[S1] L3GS: Layered 3D Gaussian Splats for Efficient 3D Scene Delivery, https://doi.org/10.1145/3680207.3723485, fetched 2026-10-27

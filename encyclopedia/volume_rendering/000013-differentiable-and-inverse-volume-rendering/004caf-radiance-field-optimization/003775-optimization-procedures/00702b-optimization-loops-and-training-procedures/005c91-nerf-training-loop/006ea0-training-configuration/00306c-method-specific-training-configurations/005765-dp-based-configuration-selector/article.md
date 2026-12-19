# DP-based Configuration Selector

Also called: Multiple-Choice Knapsack Configuration Selection, Dynamic-programming-based configuration selection, MCK-based configuration selection, NeRFlex configuration selector

## Overview
The DP-based Configuration Selector is a method for selecting optimal neural radiance field (NeRF) configurations for multiple segmented objects under a strict global memory constraint $H$ [S1]. It solves the configuration selection problem by formulating it as a Multiple-Choice Knapsack (MCK) problem, which is NP-hard [S1]. Unlike greedy approaches that require a feasibility condition often violated in multi-knob NeRF scenarios, this method uses dynamic programming to guarantee an optimal solution within the memory limit [S1]. It sets itself apart from sibling methods like [NeRF Hyperparameters](3065-nerf-hyperparameters.md) by explicitly optimizing the trade-off between rendering quality and memory footprint across a multi-object scene rather than tuning a single network's static hyperparameters [S1].

## How it works
**Problem Formulation:**
Given $n$ segmented objects, the goal is to maximize total rendering quality subject to a memory constraint $H$ [S1]:
$$
\text{maximize} \quad \sum_{i=1}^{n} \sum_{\theta_j \in C_i} f_{qi}(\theta_j) x_{ij}
$$
$$
\text{subject to} \quad \sum_{i=1}^{n} \sum_{\theta_j \in C_i} f_{si}(\theta_j) x_{ij} \le H, \quad \sum_{\theta_j \in C_i} x_{ij} = 1, \quad x_{ij} \in \{0, 1\}
$$
where $C_i$ is the configuration space for object $i$, $f_{si}(\theta)$ and $f_{qi}(\theta)$ are the size and quality prediction functions, and $x_{ij}$ indicates whether configuration $\theta_j$ is selected for object $i$ [S1].

**Inputs and Outputs:**
*   **Input:** A set of segmented objects $I = \{1, \dots, n\}$; prediction models $f_{si}(\theta)$ for size and $f_{qi}(\theta)$ for quality for each object $i \in I$; a configuration space $C_i$ for each object containing candidate configuration pairs $\theta$; and a global memory constraint $H$ [S1].
*   **Output:** A list `configs` containing the selected configuration pair $\theta_i^*$ for each object $i$ [S1].

**Data Structures:**
1.  `q`: A 1D array of size $H+1$ storing the maximum achievable quality for each capacity $j \in [0, H]$ [S1].
2.  `choices`: A 2D array of dimensions $n \times (H+1)$ where `choices[i][j]` stores the configuration pair $\theta$ selected for object $i$ at capacity $j$ [S1].
3.  `configs`: An empty list to store the final output pairs $(i, \theta_i^*)$ [S1].

**Definitions:**
*   $\theta_i = (g_i, p_i)$: The configuration pair for object $i$, consisting of geometry knob $g_i$ (grid resolution) and texture knob $p_i$ (plane parameters) [S1].
*   $f_{si}(\theta)$: The function predicting the memory size of object $i$'s NeRF representation given configuration $\theta$ [S1].
*   $f_{qi}(\theta)$: The function predicting the rendering quality of object $i$'s NeRF representation given configuration $\theta$ [S1].
*   $C_i$: The set of all candidate configuration pairs for object $i$ [S1].

**Algorithm Steps:**
1.  **Initialization:** For each object $i$, initialize the minimum configuration $\theta_i^* \leftarrow \min(C_i) = (\min(g_i), \min(p_i))$ [S1]. Initialize `q` as an array of zeros. Initialize `choices` as an empty 2D array. Initialize `configs` as an empty list [S1].
2.  **DP Table Construction:** Iterate through each object $i$ in $I$ [S1]. For each object, iterate through the capacity $j$ from $H$ down to 0 [S1]. For each configuration $\theta \in C_i$:
    a. Calculate the threshold size $r_i = H - \sum_{h=1, h \neq i}^{n} \min_{\theta_t \in C_h} f_{sh}(\theta_t)$ [S1]. This represents the maximum space available for object $i$ if all other objects take their minimum size [S1].
    b. **Feasibility Check:** If $f_{si}(\theta) \ge r_i$, skip this configuration [S1]. This ensures the solution satisfies the condition that the total size does not exceed $H$ when combined with the minimum sizes of other objects [S1].
    c. **State Transition:** If $j \ge f_{si}(\theta)$, check if selecting $\theta$ improves the quality at capacity $j$ [S1]. If $q[j] < q[j - f_{si}(\theta)] + f_{qi}(\theta)$, update $q[j] \leftarrow q[j - f_{si}(\theta)] + f_{qi}(\theta)$ and record the choice `choices[i][j]` $\leftarrow \theta$ [S1].
3.  **Backtracking:** Iterate from the last object index $m = n-1$ down to 0 [S1]. If `choices[m][H]` is not null, add the pair $(m, \text{choices}[m][H])$ to `configs` [S1].
4.  **Return:** Return `configs` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dp_configuration_selector(objects, size_func, quality_func, config_spaces, H):
    """
    Selects optimal NeRF configurations for multiple objects under memory constraint H.
    
    Args:
        objects: List of object indices [0, ..., n-1]
        size_func: Function f_si(theta) returning size for object i and config theta
        quality_func: Function f_qi(theta) returning quality for object i and config theta
        config_spaces: Dict mapping object index to list of config pairs C_i
        H: Integer, maximum allowed memory size
        
    Returns:
        configs: List of tuples (object_index, selected_config_pair)
    """
    n = len(objects)
    
    # Initialize DP table and choice tracker
    # q[j] stores max quality for capacity j
    q = [0] * (H + 1)
    
    # choices[i][j] stores the config selected for object i at capacity j
    # Dimensions: n x (H + 1)
    choices = [[None] * (H + 1) for _ in range(n)]
    
    # Pre-calculate minimum configurations and sizes for all objects
    # min(Ci) = (min(gi), min(pi)) per source definition
    min_sizes = {}
    for i in objects:
        min_g = min(t[0] for t in config_spaces[i])
        min_p = min(t[1] for t in config_spaces[i])
        min_theta = (min_g, min_p)
        min_sizes[i] = size_func(i, min_theta)
        
    # DP Iteration
    for i in objects:
        # Calculate threshold once per object: remaining space if all OTHER objects take min size
        other_min_size_sum = sum(min_sizes[h] for h in objects if h != i)
        r_i = H - other_min_size_sum
        
        # Iterate capacity downwards to avoid using same object multiple times for same capacity slot
        for j in range(H, -1, -1):
            for theta in config_spaces[i]:
                size = size_func(i, theta)
                
                # Feasibility check: config must fit within the threshold
                if size >= r_i:
                    continue
                
                # State transition: if current capacity j is sufficient
                if j >= size:
                    new_quality = q[j - size] + quality_func(i, theta)
                    if new_quality > q[j]:
                        q[j] = new_quality
                        choices[i][j] = theta
                        
    # Backtracking to retrieve selected configurations
    configs = []
    for i in reversed(objects):
        selected_theta = choices[i][H]
        if selected_theta is not None:
            configs.append((i, selected_theta))
            
    return configs
```

**Parameters:**
*   **Memory Constraint $H$:** The maximum allowed size for the multi-modal NeRF representation data. Typical values are 240MB for iPhone 13 and 150MB for Pixel 4 [S1].
*   **Configuration Pair $\theta_i = (g_i, p_i)$:** Represents the grid resolution $g_i$ and plane parameters $p_i$ for the NeRF [S1]. For baselines like Single NeRF and Block-NeRF, the recommended pair is $(128, 17)$ [S1].

**Edge Cases and Pitfalls:**
*   **Memory Limits:** On iPhone 13, exceeding 240MB causes the local WebGL rendering engine to fail to load data. On Pixel 4, exceeding 150MB causes average FPS to drop by ~15, leading to stuttering [S1].
*   **Feasibility Condition:** Greedy algorithms rely on the condition $\sum_{\theta_j \in C_i} f_{si}(\theta_j) + \min_{h \neq i} \min_{\theta_t \in C_h} f_{sh}(\theta_t) \le H$, which is often not met in NeRFlex due to multiple control knobs, leading to sub-optimal solutions or infeasibility [S1]. The DP approach avoids this by explicitly checking feasibility during the transition [S1].

## Operating characteristics
*   **Time Complexity:** $O(nhc)$, where $n$ is the number of objects, $h$ is the memory constraint $H$, and $c$ is the size of the configuration space $C$ for an object [S1]. The threshold calculation takes $O(n)$ per object, and the DP process takes $O(hc)$ per object [S1].
*   **Memory Complexity:** $O(nh)$ for the `choices` array and $O(h)$ for the `q` array [S1].
*   **Strengths:** Guarantees an optimal solution for the MCK problem within the memory constraint, unlike greedy methods which may fail due to violated feasibility conditions [S1].
*   **Limitations:** The problem is NP-hard, and the pseudo-polynomial time complexity depends on the magnitude of $H$ and the size of the configuration space [S1].
*   **When to use:** When rendering multiple NeRF objects on devices with strict memory constraints (e.g., mobile devices) and high-quality profiling models for size and quality are available [S1].
*   **When not to use:** When real-time configuration selection is required and $H$ or $c$ are too large for the available compute, or when profiling models are not available [S1].

## Background
The DP-based Configuration Selector was introduced in the NeRFlex paper [S1]. It addresses the challenge of resource-aware real-time high-quality rendering of complex scenes on mobile devices [S1]. The method formulates the configuration selection as a Multiple-Choice Knapsack (MCK) problem, which is known to be NP-hard [S1]. Previous approaches for baked NeRFs focused on single-object representation or compression algorithms, differing from the multi-knob configuration optimization required for mesh-assisted NeRFs [S1]. The method was evaluated on iPhone 13 and Pixel 4 devices, demonstrating its effectiveness in maintaining rendering quality within strict memory limits (240MB and 150MB respectively) [S1].

## Sources
[S1] NeRFlex: Resource-aware Real-time High-quality Rendering of Complex Scenes on Mobile Devices, https://doi.org/10.1109/icdcs63083.2025.00067, fetched 2026-10-29

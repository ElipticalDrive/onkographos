# Lipschitz Pruning

Also called: Hierarchical Simplification of Primitive-Based SDFs, Hierarchical pruning with Lipschitz criteria, Smooth CSG Tree Pruning

## Overview
Lipschitz Pruning is a hierarchical algorithm that reduces the number of active nodes in a smooth Constructive Solid Geometry (CSG) tree for a specific region of space, outputting a pruned tree equivalent to the full tree within that region [S1]. It relies on the 1-Lipschitz property of the distance function to determine if binary operators can be replaced by a single operand without affecting the result [S1]. Unlike naive sphere tracing or range arithmetic which evaluates bounds globally or per-node, Lipschitz pruning uses a single local evaluation to prune sub-trees, significantly reducing computational cost while preserving exact distance values near surfaces [S1].

## How it works
**Inputs:**
1. A smooth CSG tree $T$ composed of primitives and binary operators (UNION, INTER, SUB) [S1].
2. A spatial region defined by a closed ball $B$ with center $p$ and radius $R$ [S1].
3. A hierarchical grid structure (optional, for multi-resolution application) [S1].

**Outputs:**
A pruned tree $T'$ containing only the nodes necessary to evaluate the SDF exactly within region $B$ [S1].

**Data Structures:**
The implementation uses three arrays [S1]:
1. **Immutable Node Array:** Stores the original CSG tree. Each node contains:
    * Type bit (primitive or operator).
    * For primitives: shape type, parameters, modifiers, transformation matrix [S1].
    * For operators: operator type (UNION, INTER, SUB), blending radius $k$ [S1].
    * Derived fields: sign $s$, complementary flags $c_a, c_b$ (deduced from operator type) [S1].
2. **Mutable Node Array:** Stores the pruned tree data. Each element contains:
    * `ancestor_index`: Index of the closest non-skipped ancestor.
    * `cFlag`: Complementary flag for the node.
    * `global_index`: Index referencing the node in the Immutable Node Array.
3. **Cell Array:** Stores the start index and length of the mutable node slice for each grid cell. Indexed by Morton order for spatial locality [S1].

**Parameters:**
* $k$: Blending radius for smooth CSG operators. Determines the distance at which an operator reduces to one operand [S1].
* $R$: Radius of the spatial region (cell) being pruned.
* $p$: Center of the spatial region.

**Algorithm Steps:**

1. **Constraint Definition:**
   For a binary operator with operands $a, b$, define transformed values $a' = c_a \cdot a$ and $b' = c_b \cdot b$ [S1]. The operator reduces to one operand if:
   $$ \text{if } |a' - b'| > k, \quad \text{OP}(a, b) = \begin{cases} a' & \text{if } s \cdot a' \leq s \cdot b' \\ b' & \text{otherwise} \end{cases} \quad (1) $$
   Where $s, c_a, c_b$ are defined per operator type [S1]:
   * UNION: $c_a=+1, c_b=+1, s=+1$
   * INTER: $c_a=+1, c_b=+1, s=-1$
   * SUB: $c_a=+1, c_b=-1, s=-1$

2. **Pruning Condition (Lipschitz Bound):**
   For a binary operator with children $f_1, f_2$ and region $B(p, R)$, the operator can be skipped (replaced by a child) if:
   $$ |f_1(p) - f_2(p)| \geq k + 2R \quad (2) $$
   This holds because $f_1, f_2$ are 1-Lipschitz ($\|\nabla f\| \leq 1$), implying $|f_1(q) - f_2(q)| \geq |f_1(p) - f_2(p)| - 2R \geq k$ for all $q \in B$ [S1].

3. **Traversal #1 (Post-Order): Compute Local State:**
   Iterate through nodes in post-order (children before parents) [S1]. For each node:
   * **Inactive:** If the node does not contribute to its parent's value (e.g., parent is skipped and selects the other child, or parent is inactive) [S1]. Mark as `INACTIVE`.
   * **Skipped:** If the node is a binary operator and satisfies Condition (2) [S1]. Evaluate $f_1(p)$ and $f_2(p)$. If $|f_1(p) - f_2(p)| \geq k + 2R$, mark operator `SKIPPED` [S1]. Determine which child is kept based on Eq. (1) [S1]. Mark the *other* child as `INACTIVE`.
   * **Active:** Otherwise, mark as `ACTIVE`.

4. **Traversal #2 (Pre-Order): Compute Global State and Rewire:**
   Iterate through nodes in pre-order (parents before children) [S1].
   * **Global Activity:** A node is `GLOBALLY_ACTIVE` if it is `ACTIVE` and no ancestor is `INACTIVE` [S1].
   * **Parent Rewiring:** If a node's parent is `SKIPPED`, update the node's parent to the closest ancestor that is not `SKIPPED` [S1].
   * **Flag Propagation:** Propagate the complementary flag (`cFlag`) of `SKIPPED` nodes to their children [S1].
   * **Counting:** Count the number of `GLOBALLY_ACTIVE` nodes to determine the size of the pruned tree.

5. **Hierarchical Application:**
   * Start with a coarse grid.
   * For each cell, input is the pruned tree of its parent cell [S1].
   * Apply Traversals 1 and 2 to generate the pruned tree for the current cell [S1].
   * Subdivide cells and repeat until target resolution is reached [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lipschitz_prune(nodes, p, R, k):
    """
    Prunes a CSG tree for a spatial region B(p, R).
    nodes: list of dicts in post-order with keys: type, children, k, s, ca, cb, parent_index, cFlag.
    Returns: list of pruned node dicts.
    """
    n = len(nodes)
    local_state = ['ACTIVE'] * n
    global_state = [False] * n
    new_parent = [-1] * n
    c_flag = [1] * n
    
    # Pass 1: Post-order (forward iteration)
    for i in range(n):
        node = nodes[i]
        if node['type'] == 'PRIMITIVE':
            local_state[i] = 'ACTIVE'
            continue
        
        left, right = node['children']
        f1 = evaluate_sdf(nodes, left, p)
        f2 = evaluate_sdf(nodes, right, p)
        
        a_prime = node['ca'] * f1
        b_prime = node['cb'] * f2
        
        if abs(a_prime - b_prime) >= k + 2 * R:
            local_state[i] = 'SKIPPED'
            if node['s'] * a_prime <= node['s'] * b_prime:
                kept, discarded = left, right
            else:
                kept, discarded = right, left
            local_state[discarded] = 'INACTIVE'
        else:
            local_state[i] = 'ACTIVE'
            
    # Pass 2: Pre-order (backward iteration)
    for i in range(n - 1, -1, -1):
        node = nodes[i]
        is_locally_active = (local_state[i] == 'ACTIVE')
        parent_idx = node['parent_index']
        
        has_inactive_ancestor = False
        anc = parent_idx
        while anc != -1:
            if local_state[anc] == 'INACTIVE':
                has_inactive_ancestor = True
                break
            anc = nodes[anc]['parent_index']
            
        global_state[i] = is_locally_active and not has_inactive_ancestor
        
        if local_state[i] == 'SKIPPED':
            anc = parent_idx
            while anc != -1 and local_state[anc] == 'SKIPPED':
                anc = nodes[anc]['parent_index']
            new_parent[i] = anc
        else:
            new_parent[i] = parent_idx
            
        if local_state[i] == 'SKIPPED':
            for child_idx in node['children']:
                c_flag[child_idx] *= node['cFlag']
                
    active_count = sum(global_state)
    output_nodes = []
    output_map = [-1] * n
    out_idx = 0
    
    for i in range(n):
        if global_state[i]:
            anc = new_parent[i]
            translated_anc = output_map[anc] if anc != -1 else -1
            output_nodes.append({
                'global_index': i,
                'ancestor_index': translated_anc,
                'cFlag': c_flag[i]
            })
            output_map[i] = out_idx
            out_idx += 1
            
    return output_nodes

def evaluate_sdf(nodes, idx, p):
    node = nodes[idx]
    if node['type'] == 'PRIMITIVE':
        # Not given in the sources.
        return 0.0
    left, right = node['children']
    f1 = evaluate_sdf(nodes, left, p)
    f2 = evaluate_sdf(nodes, right, p)
    k_val = node['k']
    phi = lambda d: (1.0 / (4 * k_val)) * max(k_val - d, 0)**2
    if node['type'] == 'UNION':
        return min(f1, f2) - phi(abs(f1 - f2))
    elif node['type'] == 'INTER':
        return max(f1, f2) + phi(abs(f1 - f2))
    elif node['type'] == 'SUB':
        return max(f1, -f2) + phi(abs(f1 + f2))
```

## Subtopics

### [Far-field Culling](8625-far-field-culling.md)
Far-field culling is an optimization for Signed Distance Field (SDF) evaluation that replaces sub-trees in cells sufficiently far from the 0-isosurface with a single constant node providing a conservative lower-bound distance. It builds on [Lipschitz Pruning](8623-lipschitz-pruning.md) by further reducing the number of active nodes during sphere tracing or contouring tasks, where exact differentiability is not required. Unlike the baseline hierarchical pruning which preserves the full tree structure within active regions, far-field culling aggressively simplifies the geometry representation in empty space, improving tracing performance by up to a factor of 2 on complex scenes.

### [ComputeLocalState](9386-computelocalstate.md)
ComputeLocalState is a procedure that determines the local state (ACTIVE, INACTIVE, or SKIPPED) of nodes in a hierarchical Signed Distance Field (SDF) tree relative to a specific spatial cell. It utilizes Lipschitz pruning to identify and ignore primitives that are provably too far from the cell's surface to affect the local distance field, thereby optimizing subsequent ray marching or evaluation steps. It differs from standard tree traversal by combining post-order evaluation with immediate state-based culling, building on the hierarchical CSG pruning framework described in [GPU Implementation of Hierarchical CSG Pruning](8626-gpu-implementation-of-hierarchical-csg-pruning.md) [G].

### [1-Lipschitz Proxy Node Construction](20195-1-lipschitz-proxy-node-construction.md)
1-Lipschitz Proxy Node Construction replaces a computationally intensive sub-tree of a Signed Distance Field (SDF) with a simpler proxy volume $V$ and a proxy field $v$, ensuring the resulting composite field $f_e$ is globally 1-Lipschitz continuous. Unlike standard proxy nodes which may yield discontinuous fields incompatible with smooth Boolean operators, this method maintains continuity, allowing the pruned tree to be used below smooth unions and other operators requiring Lipschitz continuity. It builds on [Lipschitz Pruning](8623-lipschitz-pruning.md) by providing the specific mechanism for substituting tree branches while preserving the mathematical properties required for safe hierarchical evaluation.

## Operating characteristics
**Time Complexity:**
The pruning procedure evaluates each node once per region, with hierarchical application reducing the tree size at finer grid levels [S1]. For static scenes, the pruning procedure is executed once, while for dynamic scenes it is executed every frame due to its low runtime overhead [S1].

**Memory Complexity:**
Memory usage is proportional to the sum of pruned tree sizes across all cells [S1]. The hierarchical approach prevents the explosion of memory that would occur if full trees were stored for every cell in a dense grid [S1]. The three-array structure (Cell, Mutable Node, Immutable Node) allows efficient double-buffering [S1].

**Performance:**
On an RTX 4060 laptop:
*   Pruning time $T_p$ ranges from 0.72 ms (Gameboy, 65 nodes) to 125.54 ms (Fluid, 27,977 nodes) [S1].
*   Sphere tracing time $T_s$ ranges from 1.17 ms to 78.52 ms [S1].
*   Discretization time $T_d$ over a $256^3$ grid ranges from 0.19 ms to 6.99 ms [S1].
*   Speedups over naive sphere tracing reach two orders of magnitude on City and Crowd scenes at 1920×1080 resolution [S1].
*   Far-field culling improves tracing performance by up to a factor of 2 [S1].

**Strengths:**
*   Reduces evaluation cost significantly for complex scenes [S1].
*   Preserves exact distance values near surfaces [S1].
*   Compatible with smooth CSG operators [S1].
*   Efficient on GPU via compute shaders [S1].

**Limitations:**
*   Restricted to 1-Lipschitz functions ($\|\nabla f\| \leq 1$) [S1].
*   Efficiency drops for densely packed primitives (e.g., fluid particles) where pruning potential is low [S1].
*   High blending radius $k$ negatively affects runtime by reducing the range of effective pruning [S1].
*   Requires affine transformations to be composed down to leaves as a pre-processing step [S1].

## Background
Lipschitz Pruning was introduced in the paper "Lipschitz Pruning: Hierarchical Simplification of Primitive-Based SDFs" [S1]. It addresses the computational bottleneck of evaluating smooth CSG trees for Signed Distance Fields [S1]. The method leverages the 1-Lipschitz property of SDFs to bound the influence of operators, allowing for aggressive tree simplification [S1]. It builds upon earlier work on hierarchical CSG pruning and GPU-based implicit surface rendering [S1].

## Sources
[S1] Lipschitz Pruning: Hierarchical Simplification of Primitive‐Based SDFs, https://doi.org/10.1111/cgf.70057, fetched 2026-10-26

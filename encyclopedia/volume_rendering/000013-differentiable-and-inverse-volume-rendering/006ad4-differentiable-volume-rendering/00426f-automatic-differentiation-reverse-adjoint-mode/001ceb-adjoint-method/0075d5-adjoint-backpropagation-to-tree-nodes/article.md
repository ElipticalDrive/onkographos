# Adjoint Backpropagation to Tree Nodes

Also called: Adjoint query to tree nodes, Backpropagation to Nodes

## Overview
This method computes the gradients of a rendering loss with respect to moment attributes stored in a spatial tree by backpropagating derivatives from the differentiable rendering stage to all tree nodes that contributed to the primal query [S1]. It sets itself apart from naive automatic differentiation by decoupling gradient accumulation from gradient propagation, allowing the primal query's spatial pruning to apply to the adjoint computation and avoiding the need to visit all leaves when the primal query terminates early at a cluster node [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The derivative $db_\varepsilon(x)$ provided by the differentiable rendering stage, where $x$ is the query point and $\varepsilon$ is the smoothing parameter [S1].
*   **Output:** Updated vector-valued gradient attributes $db_t$ for all tree nodes $t$ that contributed to the dipole sum during the corresponding primal query [S1].

**Data Structures:**
*   **Tree Nodes ($t$):** Each node stores a moment attribute $b$ (geometry $f$ or appearance $\ell^k$) and its accumulated gradient $db_t$ [S1].
*   **Node Properties:**
    *   $\widehat{A}_t$: The aggregated attribute value (mass/weight) of node $t$ [S1].
    *   $\widehat{p}_t$: The node position vector [S1].

**Parameters:**
*   $\varepsilon$: The smoothing parameter used in the primal query [S1].
*   $b$: A stand-in variable for any moment attribute stored in the tree $\mathcal{P}$, specifically the geometry attribute $f$ and appearance attributes $\ell^k$ for $k = 1, \dots, K$ [S1].

**Steps:**
1.  Identify the set of tree nodes $\mathcal{T}_{contrib}$ that contributed to the dipole sum during the primal query for point $x$ [S1].
2.  For each node $t \in \mathcal{T}_{contrib}$:
    a. Compute the displacement vector $\Delta_t = \widehat{p}_t - x$ [S1].
    b. Compute the distance $r_t = \|\Delta_t\|$ [G].
    c. Evaluate the smoothing term $S\left(\frac{r_t}{\varepsilon}\right)$ [S1].
    d. Compute the gradient increment using the differentiated formula:
       $$ \Delta (db_t) = \widehat{A}_t S\left(\frac{r_t}{\varepsilon}\right) \frac{\Delta_t}{r_t^3} \cdot db_\varepsilon(x) \quad (53) $$
       [S1]
    e. Update the node's gradient attribute:
       $$ db_t \leftarrow db_t + \Delta (db_t) $$
       [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def adjoint_backprop_to_tree_nodes(contributing_nodes, x, epsilon, db_epsilon):
    """
    Backpropagates derivative db_epsilon(x) to all contributing tree nodes.
    
    Args:
        contributing_nodes: List of tree nodes that contributed to the primal query.
        x: Query point (numpy array, shape (3,)).
        epsilon: Smoothing parameter (scalar).
        db_epsilon: Derivative provided by differentiable rendering (scalar or vector).
        
    Returns:
        Updated tree nodes with modified gradient attributes db_t.
    """
    for node in contributing_nodes:
        A_hat = node.accumulated_attribute
        p_hat = node.position
        
        delta = p_hat - x
        dist = np.linalg.norm(delta)
        
        # Guard against division by zero for degenerate cases [G]
        if dist < 1e-9:
            continue
            
        # S is the smoothing kernel defined in the primal query [S1]
        s_val = smoothing_kernel(dist / epsilon)
        
        # Compute directional term: delta / ||delta||^3
        direction_term = delta / (dist ** 3)
        
        # Apply source formula (53): A_t * S(...) * (delta / ||delta||^3) . db_epsilon
        # The dot product contracts the directional term with the rendering derivative [S1]
        if np.isscalar(db_epsilon):
            increment = A_hat * s_val * direction_term * db_epsilon
        else:
            scalar_factor = np.dot(direction_term, db_epsilon)
            increment = A_hat * s_val * direction_term * scalar_factor
            
        node.gradient_attribute += increment
```

**Edge Cases and Pitfalls:**
*   **Zero Distance:** If $\|\widehat{p}_t - x\| \approx 0$, the term $\frac{\widehat{p}_t - x}{\|\widehat{p}_t - x\|^3}$ becomes undefined. A numerical guard is required [G].
*   **Smoothing Function:** The function $S(\cdot)$ must be differentiable and consistent with the primal query's kernel definition [S1].

## Subtopics

### [Accelerated Adjoint Queries for Barnes-Hut](23359-accelerated-adjoint-queries-for-barnes-hut.md)
This method computes the derivatives of per-point attributes through a Barnes-Hut tree with logarithmic complexity, avoiding the linear complexity of naive automatic differentiation. It solves the problem where backpropagating gradients to leaf nodes would normally require visiting all leaves, even if the primal query terminated early at a cluster node. It sets itself apart from naive AD by decoupling the gradient accumulation from the gradient propagation, allowing the primal query's spatial pruning to apply to the adjoint computation as well.

## Operating characteristics
*   **Time Complexity:** Linear in the number of contributing nodes to the primal query [S1].
*   **Memory Complexity:** Requires storing gradient attributes $db_t$ for all nodes in the tree [S1].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.

## Background
This method is part of the backpropagation details for 3D reconstruction using fast dipole sums [S1]. It is used in differentiable rendering pipelines that utilize Barnes-Hut trees for efficient approximation of volume or field queries [S1].

## Sources
[S1] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28

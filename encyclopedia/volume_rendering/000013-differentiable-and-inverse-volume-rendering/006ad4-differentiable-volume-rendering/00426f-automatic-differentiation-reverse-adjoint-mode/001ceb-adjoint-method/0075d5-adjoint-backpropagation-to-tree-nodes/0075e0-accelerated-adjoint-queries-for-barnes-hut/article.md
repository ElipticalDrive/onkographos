# Accelerated Adjoint Queries for Barnes-Hut
Also called: Adjoint dipole sum queries, Two-stage backpropagation

## Overview
This method computes the derivatives of per-point attributes through a Barnes-Hut tree with logarithmic complexity, avoiding the linear complexity of naive automatic differentiation [S1]. It solves the problem where backpropagating gradients to leaf nodes would normally require visiting all leaves, even if the primal query terminated early at a cluster node [S1]. It sets itself apart from naive AD by decoupling gradient accumulation from gradient propagation, allowing the primal query's spatial pruning to apply to the adjoint computation as well [S1].

## How it works
The method uses a two-stage backpropagation scheme [S1]. It relies on the Barnes-Hut tree structure where each node $t$ stores centroidal radius $\widehat{r}_t$, centroid $\widehat{p}_t$, area $\widehat{A}_t$, and moment attributes $\widehat{b}_t$ [S1].

### Inputs and Outputs
*   **Inputs**:
    *   $\widetilde{db}_\varepsilon(x)$: The derivative provided by differentiable rendering for a specific query point $x$ and regularization parameter $\varepsilon$ [S1].
    *   $x$: The query point location [S1].
    *   $\text{node}$: The current node in the tree traversal [S1].
    *   $\varepsilon$: The regularization parameter [S1].
    *   $\beta$: The Barnes-Hut threshold parameter [S1].
*   **Outputs**:
    *   Updated point cloud attributes after the full traversal [S1].

### Data Structures
Each tree node $t$ stores mutable gradient attributes $\widetilde{db}_t$ (one for each geometry and appearance attribute) to accumulate backpropagated gradients [S1]. The node attributes are defined as:
$$\widehat{A}_t \equiv \sum_{m \in \mathcal{L}(t)} A_m, \quad \widehat{p}_t \equiv \frac{1}{\widehat{A}_t} \sum_{m \in \mathcal{L}(t)} A_m \, p_m, \quad \widehat{r}_t \equiv \max_{m \in \mathcal{L}(t)} \|p_m - \widehat{p}_t\|,$$
$$\widehat{b}_t \equiv \frac{1}{\widehat{A}_t} \sum_{m \in \mathcal{L}(t)} A_m n_m b_m,$$
where $\mathcal{L}(t)$ is the set of leaf nodes that are successors of $t$ [S1].

### Steps
**Stage 1: Local Gradient Accumulation**
At the start of the iteration, after tree updates, detach node attributes from leaf node attributes [S1]. During inverse rendering, for each primal query, an adjoint query is performed [S1]. This query backpropagates gradients only to nodes visited by the corresponding primal query, accumulating gradients locally in $\widetilde{db}_t$ [S1].

1.  **Pruning Check**: In `ADJOINTQUERY`, check if the current node is sufficiently far from the query point $x$. The condition is $\|x - \text{node}.\widehat{p}\| > \beta \cdot \text{node}.\widehat{r}$ [S1]. If this condition holds, the node's contribution to the gradient is computed and accumulated, and the node's children are not visited [S1].
2.  **Leaf Handling**: If the node is a leaf (has no children), its contribution is computed and accumulated [S1].
3.  **Recursive Descent**: If the node is not a leaf and does not satisfy the pruning condition, recursively call `ADJOINTQUERY` on all children [S1].

**Stage 2: Global Gradient Propagation**
After inverse rendering concludes, a single full tree traversal is performed [S1].

1.  **Traverse Tree**: Propagate accumulated gradients from all nodes to the leaf nodes [S1].
2.  **Update Attributes**: The resulting gradients at the leaf nodes are used to update the point cloud attributes [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def norm(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def ADJOINTQUERY(gradient_input, query_point, node, epsilon, beta):
    # Pruning condition: if node is sufficiently far from query point
    if norm(query_point - node.centroid) > beta * node.radius:
        node.mutable_gradient += gradient_input
        return
    children = node.get_children()
    if len(children) == 0:
        # Leaf node: accumulate gradient directly
        node.mutable_gradient += gradient_input
        return
    for child in children:
        ADJOINTQUERY(gradient_input, query_point, child, epsilon, beta)

def PROPAGATE_GRADIENTS(node, accumulated_gradient):
    # Stage 2: top-down propagation from nodes to leaves
    current_gradient = accumulated_gradient + node.mutable_gradient
    children = node.get_children()
    if len(children) == 0:
        node.point_attribute_gradient = current_gradient
    else:
        for child in children:
            PROPAGATE_GRADIENTS(child, current_gradient)
```

### Parameters
*   $\beta$: Barnes-Hut threshold. Not given in the sources. [S1]
*   $\varepsilon$: Regularization parameter. Not given in the sources. [S1]

### Edge Cases and Pitfalls
*   **Naive AD Complexity**: Naive automatic differentiation results in linear complexity $O(N)$ because even if the primal query stops at a node, the node's attributes are functions of all successor leaf nodes, forcing the adjoint query to visit all leaves [S1]. This method avoids that by accumulating gradients at the node level and propagating them later [S1].
*   **Precision**: Not given in the sources. [S1]
*   **Boundaries**: The algorithm uses a user-defined threshold $\beta$ to determine the boundary for spatial pruning: $\|x - \text{node}.\widehat{p}\| > \beta \cdot \text{node}.\widehat{r}$ [S1].

## Operating characteristics
*   **Time Complexity**: $O(Q \log N + Q \log N) = O(Q \log N)$ total per iteration, where $Q$ is the number of queries and $N$ is the number of points [S1]. This is $O(Q \log N)$ for adjoint queries in Stage 1 and $O(Q \log N)$ for the full traversal in Stage 2 (updating $N$ leaf nodes, each with $O(\log N)$ ancestors) [S1].
*   **Memory Complexity**: Not given in the sources. [S1]
*   **Measured Performance**: Enables inverse rendering at speeds competitive with rasterization methods [S1].
*   **Strengths**: Logarithmic complexity for both primal and adjoint queries, making it scalable for large point clouds [S1].
*   **Limitations**: Requires a two-stage process, which may complicate implementation compared to naive AD [S1].
*   **When to use**: When differentiating through Barnes-Hut based dipole sums for large point clouds [S1].

## Background
The method is based on the work of Barill et al. [2018] who showed how to perform primal queries for the winding number with logarithmic complexity using the classical Barnes-Hut fast summation method [Barnes and Hut 1986] [S1]. The authors of [S1] adapt this approach to regularized dipole sums and extend it to adjoint queries [S1]. The paper is "3D Reconstruction with Fast Dipole Sums" [S1].

## Sources
[S1] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28

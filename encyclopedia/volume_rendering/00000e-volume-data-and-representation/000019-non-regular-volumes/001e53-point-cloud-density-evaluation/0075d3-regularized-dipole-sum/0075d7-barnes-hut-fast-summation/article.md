# Barnes-Hut Fast Summation

Also called: Accelerated primal queries, Barnes-Hut Fast Summation for Primal Queries, Barnes-Hut approximation

## Overview
Barnes-Hut Fast Summation accelerates the evaluation of dipole sums for geometry and radiance fields by approximating the contribution of distant point clusters with a single centroid [S1]. It replaces naive point-by-point summation with hierarchical cluster approximations, enabling efficient inverse rendering on dense point clouds [S1].

## How it works
**Inputs:** A point cloud $P$ with $N$ points, where each point $m$ has a location $p_m$, area weight $A_m$, normal $n_m$, and moment attribute $b_m$; a query point $x$; a regularization parameter $\varepsilon$; and a separation criterion $\beta$ [S1].
**Outputs:** The approximated dipole sum value for primal queries, or the gradient contribution for adjoint queries [S1].

**Data Structures:**
The method uses a hierarchical tree data structure (e.g., an octree) where leaf nodes correspond to individual points and internal nodes represent clusters of points [S1]. Each node $t$ stores aggregated attributes: total area weight $\widehat{A}_t$, centroid location $\widehat{p}_t$, maximum cluster radius $\widehat{r}_t$, and weighted average moment attribute $\widehat{b}_t$ [S1].

**Formulas:**
Node attributes are computed recursively from children or directly from leaf points [S1]:
$$ \widehat{A}_t \equiv \sum_{m \in \mathcal{L}(t)} A_m $$
$$ \widehat{p}_t \equiv \frac{1}{\widehat{A}_t} \sum_{m \in \mathcal{L}(t)} A_m \, p_m $$
$$ \widehat{r}_t \equiv \max_{m \in \mathcal{L}(t)} \|p_m - \widehat{p}_t\| $$
$$ \widehat{b}_t \equiv \frac{1}{\widehat{A}_t} \sum_{m \in \mathcal{L}(t)} A_m n_m b_m $$
Here $\mathcal{L}(t)$ is the set of leaf nodes that are successors of node $t$ [S1].

The dipole sum contribution of a distant cluster is approximated by [S1]:
$$ \sum_{m \in \mathcal{L}(t)} A_m P_\varepsilon(x, p_m) b_m \approx \widehat{A}_t S \left( \frac{\|\widehat{p}_t - x\|}{\varepsilon} \right) \frac{\widehat{b}_t \cdot (\widehat{p}_t - x)}{\|\widehat{p}_t - x\|^3} $$
Here $P_\varepsilon$ is the dipole kernel, $S$ is a scaling function, and $\widehat{b}_t$ is a vector derived from the normal and moment attributes [S1].

**Algorithm Steps:**
1. **Build Tree:** Construct the hierarchical tree where leaf nodes correspond to individual points and internal nodes subdivide the point cloud $P$ into clusters [S1].
2. **Compute Attributes:** Calculate $\widehat{A}_t, \widehat{p}_t, \widehat{r}_t, \widehat{b}_t$ for all nodes, starting from leaves and moving up to the root [S1].
3. **Query (Primal/Adjoint):** For a query point $x$, traverse the tree starting from the root [S1]. For each node $t$, check if it is far from $x$ using the condition $\|x - \widehat{p}_t\| > \beta \cdot \widehat{r}_t$ [S1]. If the condition is true, apply the approximation formula using the node's aggregated attributes and return the result for this branch [S1]. If the condition is false, recursively visit the children of node $t$ [S1]. If the node is a leaf, compute the exact contribution of the single point [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_dipole_sum(node, x, epsilon, beta):
    # x and node.p_hat are 3D vectors (lists or tuples of floats)
    dist_vec = [x[i] - node.p_hat[i] for i in range(3)]
    dist_norm = (dist_vec[0]**2 + dist_vec[1]**2 + dist_vec[2]**2)**0.5
    
    # Check separation criterion
    if dist_norm > beta * node.r_hat:
        # S is defined in the parent Regularized Dipole Sum article [S1]
        scaling_factor = S(dist_norm / epsilon)
        dot_product = sum(b * d for b, d in zip(node.b_hat, dist_vec))
        term = scaling_factor * dot_product / (dist_norm ** 3)
        return node.A_hat * term
    else:
        if node.is_leaf:
            point = node.point_data
            dist_vec_exact = [x[i] - point.p[i] for i in range(3)]
            dist_norm_exact = (dist_vec_exact[0]**2 + dist_vec_exact[1]**2 + dist_vec_exact[2]**2)**0.5
            # evaluate_dipole_kernel is defined in the parent Regularized Dipole Sum article [S1]
            exact_kernel = evaluate_dipole_kernel(point, x, epsilon)
            return point.A * exact_kernel * point.b
        else:
            total = 0.0
            for child in node.children:
                total += compute_dipole_sum(child, x, epsilon, beta)
            return total
```

**Parameters:**
* $\beta$: Separation criterion controlling the approximation threshold in the distance check [S1]. Typical values are not given in the sources.
* $\varepsilon$: Regularization parameter [S1].

**Edge Cases and Pitfalls:**
* Precision: The approximation assumes the distance is significantly larger than the cluster radius [S1].
* Boundaries: The method assumes a hierarchical subdivision; degenerate cases may require special handling during tree construction [S1].
* Adjoint Queries: The adjoint query follows the same traversal logic, terminating early for distant clusters and backpropagating through the approximation formula [S1].

## Operating characteristics
* Time Complexity: $O(\log N)$ relative to point cloud size $N$, compared to $O(N)$ for naive summation [S1].
* Memory Complexity: $O(N)$ to store the tree structure and point attributes [S1].
* Performance: Enables inverse rendering at speeds competitive with rasterization methods, particularly beneficial for dense point clouds from structure-from-motion [S1].
* Strengths: Dramatic acceleration of both primal and adjoint queries, making large-scale point cloud rendering feasible [S1].
* Limitations: Approximation error depends on $\beta$ and point distribution [S1].

## Background
The method is based on the classical Barnes-Hut fast summation algorithm, originally applied to the winding number by Barill et al. [2018] [S1]. It was adapted for dipole sums in the context of 3D reconstruction with fast dipole sums [S1]. The approach allows for efficient evaluation of geometry and radiance fields in point-based representations, facilitating inverse rendering [S1].

## Sources
[S1] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28

# Filtering Intersection Result
Also called: Duplicate Removal

## Overview
Filtering Intersection Result is a post-processing step that removes duplicate or spurious solutions from the superset $\mathcal{S}^S$ of approximate parameter values, yielding the final set $\mathcal{S}$ of valid intersections [S1]. It solves the problem of numerical ambiguity introduced by approximate inclusion tests using Oriented Bounding Boxes (OBBs), which may report multiple approximate roots for a single true intersection or fail to distinguish between distinct but numerically close intersections [S1]. It sets itself apart from sibling methods by relying on the alternation of the derivative sign $f'(t)$ to validate the physical entry and exit of a ray through the isosurface, rather than purely geometric proximity checks [S1].

## How it works
**Inputs:**
*   $\mathcal{S}^S$: A superset of approximate geometric patches $\mathbf{u}_i$ found by the preceding search phase [S1].
*   $\mathbf{r}(t)$: The ray function $\mathbf{o} + t\mathbf{d}$ [S1].
*   $\mathcal{V}$: The volume mapping function from patch parameters to world space [S1].
*   $\mathcal{A}$: The attribute mapping function [S1].

**Outputs:**
*   $\mathcal{S}$: The filtered set of valid intersection parameters $t$ [S1].

**Data Structures:**
*   List of tuples $L = [(t_i, \text{sign}_i)]$, where $t_i$ is the refined parameter and $\text{sign}_i \in \{-1, 0, 1\}$ is the sign of the derivative at that point [S1].

**Steps:**
1.  **Refine Parameters:** For every $\mathbf{u}_i \in \mathcal{S}^S$, determine the corresponding ray parameter $t_i$ by solving the linear equation $t_i = \mathbf{r}^{-1}(\mathcal{V}(\mathbf{u}_i))$ [S1].
2.  **Evaluate Derivative:** Compute the derivative $f'(t_i)$ for each $t_i$ using the chain rule formula [S1].
3.  **Determine Signs:** Assign a sign $\text{sign}_i$ to each $t_i$ based on the geometric relationship: positive for entry, negative for exit, and zero for tangential contact [S1].
4.  **Sort:** Sort the list of $t$-values in increasing order to reflect the ray's travel direction through the volume [S1].
5.  **Handle Pathological Intervals:** Detect cases where a whole interval of $\mathbf{r}(t)$ lies on the isosurface by clustering intersections within an $\epsilon$-length of $t$ [S1]. If the number of intersections in a cluster exceeds a heuristic threshold, replace the cluster with only the smallest and largest $t$ values [S1].
6.  **Filter Duplicates:** Traverse the sorted list and remove elements that violate the rule of alternation of the signs of $f'(t_i)$ [S1]. Discard tangential solutions where $f'(t) \approx 0$ (Case II) and discard duplicate solutions where two numerically different values represent the same true solution but have opposite derivative signs (Case III) [S1]. Case I (closely spaced surfaces) is distinguished by the alternation rule, as the distinct intersections yield opposite derivative signs [S1].

**Formula:**
The derivative used for validation is computed as:
$$f'(t) = \left\langle \frac{\partial \mathbf{r}(t)}{\partial t}, J^{-1} \circ \nabla \mathcal{A}(\mathcal{V}^{-1}(\mathbf{r}(t))) \right\rangle$$
where $J^{-1}$ is the Jacobian of $\mathcal{V}^{-1}(\mathbf{r}(t))$, $\circ$ denotes the matrix/vector product, and $\langle \cdot, \cdot \rangle$ is the dot product [S1]. Entering the isosurface corresponds to a positive derivative, while exiting corresponds to a negative derivative [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def filter_intersection_result(S_superset, ray_o, ray_d, V, A, epsilon=1e-6, max_per_eps=5):
    """
    Filters duplicate and invalid intersections from S_superset.
    Args:
        S_superset: List of approximate geometric patches u_i.
        ray_o: Ray origin.
        ray_d: Ray direction.
        V: Volume mapping function u -> p.
        A: Attribute mapping function u -> scalar.
        epsilon: Length threshold for pathological interval detection.
        max_per_eps: Heuristic threshold for pathological cases.
    Returns:
        List of valid t values.
    """
    intersections = []
    for u in S_superset:
        # Step 1: Refine t
        p = V(u)
        t = dot(p - ray_o, ray_d) / dot(ray_d, ray_d)
        
        # Step 2: Evaluate derivative f'(t)
        grad_A = finite_diff_gradient(A, u) # [G]
        J_inv = finite_diff_jacobian_inverse(V, u) # [G]
        grad_mapped = matrix_vector_product(J_inv, grad_A)
        f_prime = dot(ray_d, grad_mapped)
        
        # Step 3: Determine signs
        if f_prime > 1e-8:
            sign = 1
        elif f_prime < -1e-8:
            sign = -1
        else:
            sign = 0
        intersections.append((t, sign))
        
    # Step 4: Sort
    intersections.sort(key=lambda x: x[0])
    
    # Step 5: Handle Pathological Intervals
    clusters = []
    if not intersections:
        return []
    current_cluster = [intersections[0]]
    for i in range(1, len(intersections)):
        if intersections[i][0] - current_cluster[-1][0] < epsilon:
            current_cluster.append(intersections[i])
        else:
            clusters.append(current_cluster)
            current_cluster = [intersections[i]]
    clusters.append(current_cluster)
    
    filtered = []
    for cluster in clusters:
        if len(cluster) > max_per_eps:
            cluster.sort(key=lambda x: x[0])
            filtered.append(cluster[0])
            filtered.append(cluster[-1])
        else:
            # Step 6: Filter Duplicates via alternation
            valid_cluster = []
            last_sign = None
            for t, s in cluster:
                if s == 0:
                    continue
                if last_sign is None or s != last_sign:
                    valid_cluster.append((t, s))
                    last_sign = s
            filtered.extend(valid_cluster)
            
    return [t for t, _ in filtered]

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def matrix_vector_product(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

def finite_diff_gradient(func, u, h=1e-5): # [G]
    grad = []
    for i in range(len(u)):
        u_plus = list(u); u_plus[i] += h
        u_minus = list(u); u_minus[i] -= h
        grad.append((func(u_plus) - func(u_minus)) / (2 * h))
    return grad

def finite_diff_jacobian_inverse(V, u, h=1e-5): # [G]
    n = len(u)
    J = [[0.0] * n for _ in range(n)]
    for i in range(n):
        u_plus = list(u); u_plus[i] += h
        u_minus = list(u); u_minus[i] -= h
        dp = [V(u_plus)[j] - V(u_minus)[j] for j in range(len(V(u_plus)))]
        for j in range(n):
            J[j][i] = dp[j] / (2 * h)
    return invert_matrix(J)

def invert_matrix(M): # [G]
    n = len(M)
    aug = [M[i] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i in range(n):
        pivot = aug[i][i]
        for j in range(2 * n): aug[i][j] /= pivot
        for k in range(n):
            if k != i:
                factor = aug[k][i]
                for j in range(2 * n): aug[k][j] -= factor * aug[i][j]
    return [row[n:] for row in aug]
```

**Edge Cases and Pitfalls:**
*   **Incorrect Ordering:** In rare subpixel cases, incorrect ordering of intersections can occur, leading to incorrect transparency results [S1]. This is resolved by further subdividing the pixel, although no visual artifacts were found in practice [S1].
*   **Pathological Intervals:** If a ray lies entirely on the isosurface, the numerical method may return many discrete $t$ values [S1]. A heuristic threshold on the number of intersections per $\epsilon$-length is required to collapse these into the minimum and maximum bounds [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Robustly handles numerical duplicates arising from OBB-based inclusion tests by enforcing physical entry/exit sign alternation [S1].
*   **Limitations:** Requires computation of derivatives and Jacobians for every candidate patch [S1]. Relies on heuristic thresholds for pathological cases [S1].
*   **When to use:** When using numerical methods with approximate inclusion tests (like OBBs) that may produce multiple approximate roots for a single intersection [S1].

## Background
The method originates from the work on direct isosurface visualization of hex-based high-order geometry and attribute representations [S1]. It addresses the specific challenges of numerical methods where Oriented Bounding Boxes (OBBs) are used to determine if a ray intersects a geometric patch, leading to a superset of solutions that requires post-processing [S1].

## Sources
[S1] Direct Isosurface Visualization of Hex-Based High-Order Geometry and Attribute Representations, https://doi.org/10.1109/tvcg.2011.103, fetched 2026-10-27

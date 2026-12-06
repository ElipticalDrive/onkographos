# Error-constrained k-d tree grid simplification

Also called: In-metric, K-d Tree Error Metrics, On-metric, Out-metric, Simplification error metrics, k-d tree simplification via error metrics

## Overview
Error-constrained k-d tree grid simplification reduces the complexity of k-d tree isosurface representations by iteratively removing partitioning faces while constraining geometric deviation within user-defined bounds [S1]. Unlike QEF-based minimization which computes an optimal vertex position, this method evaluates error metrics based on the positional distance of points relative to the simplified object's surface, interior, and exterior [S1]. It is distinguished from sibling methods like [Tiny LOD](6968-tiny-lod.md) and [Voxel Simplification for LOD](9737-voxel-simplification-for-lod.md) by its specific use of on-metric, in-metric, and out-metric thresholds to constrain topological modifications during k-d tree grid simplification [S1].

## How it works
The method simplifies a k-d tree grid by iteratively removing the partitioning face that introduces the minimal error, stopping when any error metric exceeds a specified threshold [S1].

### Inputs and Outputs
*   **Input:** A k-d tree grid representing an isosurface, defined by intersection points and normals on grid edges [S1].
*   **Input:** User-defined error thresholds $\theta_{on}, \theta_{in}, \theta_{out}$ for the on-metric, in-metric, and out-metric respectively [S1].
*   **Output:** A simplified k-d tree grid with fewer partitioning faces, satisfying $E_{on} \leq \theta_{on}$, $E_{in} \leq \theta_{in}$, and $E_{out} \leq \theta_{out}$ [S1].

### Data Structures
The method relies on the **dual quadric** $P = (A, b, c)$ to efficiently compute error metrics [S1].
*   $A$: A symmetric $3 \times 3$ matrix representing the sum of outer products of points [S1].
*   $b$: A 3-vector representing the sum of points [S1].
*   $c$: A scalar representing the count of points [S1].
For optimization, $A$ and $b$ may be stored as 10 floats rather than separate matrices [S1].

### Steps
1.  **Initialization:** Identify the set of planes $S$ representing the primitive shape of the isosurface, derived from intersection points and normals of the k-d tree's working grid edges [S1].
2.  **Iteration:**
    a. Identify the minimal partitioning face in the current grid [S1].
    b. Remove this face to create a simplified representation [S1].
    c. Compute the error metrics $E_{on}, E_{in}, E_{out}$ for the simplified representation [S1].
    d. If any metric exceeds its respective threshold ($\theta_{on}, \theta_{in}, \theta_{out}$), terminate the process and revert the removal [S1].
    e. Otherwise, accept the simplification and repeat from step 2a [S1].

### Formulas
The error metrics are defined as follows [S1]:

**On-metric ($E_{on}$):**
Measures the distance between the original and simplified isosurface representations [S1]. It is the maximum average squared distance of points $v \in P_s$ (points nearest to plane $s$) from their closest plane $s \in S$ [S1].

$$ E_{on} = \max_{s \in S} \frac{1}{|P_s|} \sum_{v \in P_s} d_S(v)^2 $$

where $d_S(v)$ is the distance of point $v$ from plane $s$ [S1].

**In-metric ($E_{in}$) and Out-metric ($E_{out}$):**
Originally defined by distances to the exit of the inside ($I$) and exterior ($O$) [S1]:

$$ E_{in} = \max_{p_{in} \in P_{in}} d_I(p_{in}) $$
$$ E_{out} = \max_{p_{out} \in P_{out}} d_O(p_{out}) $$

Since $d_I$ and $d_O$ correlate with the distance to the surface planes $S$ when points are inside or outside, these are rewritten as [S1]:

$$ E_{in} = \max_{p_{in} \in IP_{in}} d_S(p_{in}) $$
$$ E_{out} = \max_{p_{out} \in OP_{out}} d_S(p_{out}) $$

where $IP_{in}$ is the set of interior points and $OP_{out}$ is the set of exterior points [S1].

**Computing $E(n, d)$ via Dual Quadric:**
The summation of squared distances $E(n, d)$ for a plane defined by normal $n$ and scalar $d$ is computed efficiently using the dual quadric coefficients [S1]:

$$ E(n, d) = \frac{1}{k} \sum_{i=1}^k (n^T v_i + d)^2 $$

Substituting the coefficients $A = \sum_{i=1}^k v_i v_i^T$, $b = \sum_{i=1}^k v_i$, and $c = k$:

$$ E(n, d) = \frac{1}{k}(n^T A n - 2dn^T b + d^2 c) $$

**Covariance Matrix:**
To find the optimal plane orientation (normal $n$) passing through the mean of points, the covariance matrix $Z$ is computed [S1]:

$$ Z = \frac{1}{k-1} \left( A - \frac{bb^T}{c} \right) $$

The normal $n$ corresponds to the eigenvector of $Z$ associated with the least eigenvalue [S1]. If the plane passes through the mean, the scalar $d$ is given by $d = -\frac{n^T b}{c}$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simplify_kd_tree_grid(grid, theta_on, theta_in, theta_out):
    """
    Simplifies a k-d tree grid by removing partitioning faces 
    until error metrics exceed thresholds.
    
    Args:
        grid: The k-d tree grid structure containing planes S, 
              interior points, and exterior points.
        theta_on: Threshold for on-metric error.
        theta_in: Threshold for in-metric error.
        theta_out: Threshold for out-metric error.
        
    Returns:
        Simplified k-d tree grid.
    """
    while True:
        # Select the face whose removal minimizes the error increase
        face_to_remove = select_minimal_error_face(grid)
        if face_to_remove is None:
            break
            
        # Temporarily remove the face to evaluate error
        grid.remove_face(face_to_remove)
        
        # Compute On-metric: max average squared distance of surface points to planes
        e_on = compute_on_metric(grid)
        
        # Compute In-metric: max distance of interior points to surface planes
        e_in = compute_in_metric(grid)
        
        # Compute Out-metric: max distance of exterior points to surface planes
        e_out = compute_out_metric(grid)
        
        # Check thresholds
        if e_on > theta_on or e_in > theta_in or e_out > theta_out:
            # Error exceeds threshold, revert removal
            grid.add_face(face_to_remove)
            break
        else:
            # Accept simplification
            pass
            
    return grid

def plane_distance(point, plane):
    """Euclidean distance from point to plane defined by normal n and scalar d."""
    n = plane.normal
    d = plane.scalar
    return abs(n[0]*point[0] + n[1]*point[1] + n[2]*point[2] + d) / (n[0]**2 + n[1]**2 + n[2]**2)**0.5

def compute_on_metric(grid):
    max_e = 0.0
    for s in grid.planes_S:
        Ps = get_nearest_points(grid, s)
        if not Ps:
            continue
        sum_sq = sum(plane_distance(v, s)**2 for v in Ps)
        avg_sq = sum_sq / len(Ps)
        if avg_sq > max_e:
            max_e = avg_sq
    return max_e

def compute_in_metric(grid):
    max_e = 0.0
    for p in grid.interior_points:
        dist = min(plane_distance(p, s) for s in grid.planes_S)
        if dist > max_e:
            max_e = dist
    return max_e

def compute_out_metric(grid):
    max_e = 0.0
    for p in grid.exterior_points:
        dist = min(plane_distance(p, s) for s in grid.planes_S)
        if dist > max_e:
            max_e = dist
    return max_e

def select_minimal_error_face(grid):
    # The sources do not specify the exact selection algorithm for the minimal partitioning face [S1].
    # Implementation typically evaluates the error increase for each candidate face removal [G].
    return None
```

### Parameters
*   $\theta_{on}$: User-specified threshold for the on-metric [S1].
*   $\theta_{in}$: User-specified threshold for the in-metric [S1].
*   $\theta_{out}$: User-specified threshold for the out-metric [S1].

### Edge Cases and Pitfalls
*   **Precision:** The computation of the covariance matrix $Z$ involves division by $k-1$. If $k=1$, this is undefined [S1].
*   **Metric Correlation:** The simplification assumes that $d_I$ and $d_O$ correlate with $d_S$ [S1].

## Subtopics

### QEF-based Octree Simplification
Uses Dual Contouring QEFs to minimize vertex position error [S1]. Differs from k-d tree error metrics by focusing on a minimization value rather than point-to-object distance [S1]. [QEF-based Octree Simplification](link)

### Manifold Vertex Clustering
Simplifies via clustering vertices [S1]. [Manifold Vertex Clustering](link)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Requires storage of the dual quadric coefficients $(A, b, c)$ for efficient error computation [S1]. Optimization stores these as 10 floats [S1].
*   **Strengths:** Provides explicit control over geometric fidelity via three distinct error metrics (on, in, out) [S1]. Efficient computation using dual quadrics [S1].
*   **Limitations:** Relies on the correlation between exit distances and surface plane distances [S1].
*   **When to use:** When explicit control over the deviation of the simplified isosurface from the original is required, and the data is represented in a k-d tree structure [S1].

## Background
The method was introduced in the context of evaluating manifold dual contouring algorithms based on k-d tree and octree data structures [S1]. It is part of a broader effort to improve isosurface extraction and simplification, contrasting with QEF-based and vertex clustering approaches [S1].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26

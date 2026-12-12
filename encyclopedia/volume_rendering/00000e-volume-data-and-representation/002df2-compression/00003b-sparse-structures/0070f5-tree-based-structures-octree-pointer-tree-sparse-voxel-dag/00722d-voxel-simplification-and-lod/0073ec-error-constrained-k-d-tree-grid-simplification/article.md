# Error-constrained k-d tree grid simplification

Also called: In-metric, K-d Tree Error Metrics, On-metric, Out-metric, Simplification error metrics, k-d tree simplification via error metrics

## Overview
Error-constrained k-d tree grid simplification reduces the complexity of k-d tree representations of isosurfaces by removing partitioning faces while strictly bounding the geometric deviation from the original surface [S1]. It differs from QEF-based simplification by measuring error based on the positional distance of points relative to the simplified object's geometry, rather than minimizing a residual value for vertex positions [S1].

## How it works
**Inputs:**
*   A k-d tree grid representing an isosurface [S1].
*   A set of planes $S$ derived from intersection points and normals of the grid edges, defining the primitive shape of the isosurface [S1].
*   Three user-defined error thresholds: $\theta_{on}$, $\theta_{in}$, and $\theta_{out}$ [S1].

**Outputs:**
*   A simplified k-d tree grid where partitioning faces have been removed, subject to the error constraints [S1].

**Data Structures:**
*   **Planes ($S$):** A set of planes representing the isosurface primitives. Each plane is defined by a normal vector $n$ and a scalar $d$ [S1].
*   **Point Sets:**
    *   $P_{on}$: Points sampled from the surface representation of the simplified isosurface [S1].
    *   $P_{in}$: Points located in the interior of the object [S1].
    *   $P_{out}$: Points located in the exterior of the object [S1].
*   **Dual Quadric ($P$):** A compact representation of a set of points used for efficient error calculation, defined by coefficients $(A, b, c)$ [S1].
    *   $A$: A symmetric $3 \times 3$ matrix [S1].
    *   $b$: A 3-vector [S1].
    *   $c$: A scalar [S1].

**Algorithm Steps:**

1.  **Initialization:** Begin with the full k-d tree grid. Identify the set of planes $S$ representing the primitive shape of the isosurface from the intersection points and normals [S1].
2.  **Iterative Simplification:** Successively remove the minimal partitioning faces from the grid [S1].
3.  **Error Calculation:** For each candidate removal or after a batch of removals, compute the error metrics $E_{on}$, $E_{in}$, and $E_{out}$ using the dual quadric representation [S1].
    *   **On-metric ($E_{on}$):** Measures the distance between the original and simplified isosurface representations [S1]. It is defined as the maximum average squared distance of points $v \in P_s$ (points nearest to plane $s$) from their closest plane $s \in S$ [S1].
        $$E_{on} = \max_{s \in S} \frac{1}{|P_s|} \sum_{v \in P_s} d_S(v)^2$$
        where $d_S(v)$ is the distance of point $v$ from plane $s$ [S1].
    *   **In-metric ($E_{in}$):** Measures the deviation of interior points [S1]. It is defined as the maximum distance from any point $p_{in} \in P_{in}$ to the exit of the inside $I$ [S1]. This can be rewritten using the distance to the surface planes $S$ ($d_S$) when the distance to the interior exit correlates with the distance to the surface edge [S1]:
        $$E_{in} = \max_{p_{in} \in IP_{in}} d_S(p_{in})$$
        where $IP_{in}$ is the set of interior points [S1].
    *   **Out-metric ($E_{out}$):** Measures the deviation of exterior points [S1]. It is defined as the maximum distance from any point $p_{out} \in P_{out}$ to the exit of the exterior $O$ [S1]. Similarly rewritten using surface plane distances [S1]:
        $$E_{out} = \max_{p_{out} \in OP_{out}} d_S(p_{out})$$
        where $OP_{out}$ is the set of exterior points [S1].
4.  **Dual Quadric Computation:** To efficiently compute the summation of squared distances required for $E_{on}$, use the dual quadric coefficients [S1].
    *   Compute coefficients for a set of $k$ points $v_1, \dots, v_k$:
        $$A = \sum_{i=1}^k v_i v_i^T, \quad b = \sum_{i=1}^k v_i, \quad c = k$$
    *   The error function $E(n, d)$ for a plane with normal $n$ and scalar $d$ is:
        $$E(n, d) = \frac{1}{k}(n^T A n - 2dn^T b + d^2 c)$$
    *   The covariance matrix $Z$ of the points, used to determine the normal $n$ (associated with the eigenvector of the least eigenvalue) and the scalar $d$ (where $d = -\frac{n^T b}{c}$ if the plane passes through the mean), is computed as:
        $$Z = \frac{1}{k-1} \left( A - \frac{bb^T}{c} \right)$$
5.  **Termination:** Terminate the simplification process if any computed error metric exceeds its respective user-defined threshold ($E_{on} > \theta_{on}$, $E_{in} > \theta_{in}$, or $E_{out} > \theta_{out}$) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def outer(a, b):
    return [[x * y for y in b] for x in a]

def add_mat(A, B):
    return [[A[i][j] + B[i][j] for j in range(3)] for i in range(3)]

def scale_mat(A, s):
    return [[A[i][j] * s for j in range(3)] for i in range(3)]

def distance_point_to_plane(v, n, d):
    # Assumes n is a unit normal vector
    return abs(dot(v, n) + d)

def compute_dual_quadric(points):
    k = len(points)
    if k == 0:
        return None, None, 0
    A = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    b = [0.0, 0.0, 0.0]
    for v in points:
        A = add_mat(A, outer(v, v))
        b = [b[i] + v[i] for i in range(3)]
    c = k
    return A, b, c

def compute_error_from_quadric(A, b, c, n, d):
    # E(n, d) = 1/k * (n^T A n - 2d n^T b + d^2 c)
    nTAn = dot(n, [sum(A[i][j] * n[j] for j in range(3)) for i in range(3)])
    nTb = dot(n, b)
    return (nTAn - 2.0 * d * nTb + d * d * c) / c

def compute_on_metric(planes_S, points_on):
    max_error = 0.0
    for plane in planes_S:
        n, d = plane
        # Identify points Ps nearest to this plane
        Ps = [v for v in points_on if distance_point_to_plane(v, n, d) < 1e-6]
        if not Ps:
            continue
        A, b, c = compute_dual_quadric(Ps)
        if A is None:
            continue
        avg_sq_dist = compute_error_from_quadric(A, b, c, n, d)
        if avg_sq_dist > max_error:
            max_error = avg_sq_dist
    return max_error

def compute_in_metric(planes_S, points_in):
    max_error = 0.0
    for p in points_in:
        min_dist = min(distance_point_to_plane(p, n, d) for n, d in planes_S)
        if min_dist > max_error:
            max_error = min_dist
    return max_error

def compute_out_metric(planes_S, points_out):
    max_error = 0.0
    for p in points_out:
        min_dist = min(distance_point_to_plane(p, n, d) for n, d in planes_S)
        if min_dist > max_error:
            max_error = min_dist
    return max_error

def compute_covariance_matrix(A, b, c):
    if c <= 1:
        return None
    bb_T = outer(b, b)
    term = scale_mat(bb_T, 1.0 / c)
    diff = add_mat(A, scale_mat(term, -1.0))
    Z = scale_mat(diff, 1.0 / (c - 1))
    return Z

def error_constrained_kd_tree_simplification(kd_tree, thresholds):
    # Derive planes_S from intersection points and normals of grid edges [S1]
    planes_S = []
    # Sample points from surface, interior, and exterior representations [S1]
    points_on = []
    points_in = []
    points_out = []

    while True:
        # Identify minimal partitioning faces to remove [S1]
        # Face selection algorithm not specified in sources [G]
        candidate_faces = []
        if not candidate_faces:
            break

        # Remove candidate_faces[0] from kd_tree [S1]
        simplified_tree = [] # Logic to update tree structure
        planes_S = [] # Recompute or update planes_S after modification [S1]
        points_on = [] # Recompute or update points_on [S1]
        points_in = [] # Recompute or update points_in [S1]
        points_out = [] # Recompute or update points_out [S1]

        E_on = compute_on_metric(planes_S, points_on)
        E_in = compute_in_metric(planes_S, points_in)
        E_out = compute_out_metric(planes_S, points_out)

        if E_on > thresholds[0] or E_in > thresholds[1] or E_out > thresholds[2]:
            break
        else:
            kd_tree = simplified_tree

    return kd_tree
```

## Operating characteristics
The method involves iterative removal of faces and recalculation of error metrics [S1]. The cost of error calculation depends on the number of points and planes [S1]. The dual quadric allows for efficient aggregation of point data, requiring $O(k)$ to build coefficients and $O(1)$ to evaluate error for a given plane normal and distance if coefficients are precomputed [S1]. The sources do not provide specific measured performance numbers, hardware configurations, or resolution scaling data [S1]. It provides explicit geometric error bounds (on, in, out) rather than implicit minimization residuals [S1]. It is tailored for k-d tree structures [S1]. The simplification is constrained by the user-defined thresholds, which may lead to over-simplification if thresholds are too loose or under-simplification if too tight [S1]. The method relies on the accurate identification of interior and exterior point sets [S1]. It should be used when a k-d tree representation of an isosurface is required and strict geometric error bounds are necessary [S1]. It should not be used when QEF-based simplification is more appropriate, as that method minimizes a residual value rather than measuring positional distance [S1].

## Background
This method was introduced in the context of evaluating manifold dual contouring algorithms based on k-d tree and octree data structures [S1]. It is presented as one of three approaches for simplifying isosurface representations, alongside octree-based simplification using QEFs and octree-based simplification through manifold vertex clustering [S1]. The approach utilizes the dual quadric representation, a technique also found in QEF minimization, but applies it differently to measure simplification error [S1].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26

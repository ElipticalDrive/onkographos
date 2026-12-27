# Error-constrained k-d tree grid simplification

Also called: In-metric, K-d Tree Error Metrics, On-metric, Out-metric, Simplification error metrics, k-d tree simplification via error metrics

## Overview
Error-constrained k-d tree grid simplification reduces k-d tree complexity for isosurfaces by iteratively removing partitioning faces while keeping geometric deviation within user-defined limits [S1]. Unlike QEF-based simplification that minimizes vertex position error, this method measures error based on the positional distance of points relative to the simplified object, categorized into on-metric, in-metric, and out-metric [S1].

## How it works
The method simplifies a k-d tree grid by removing partitioning faces that contribute least to the geometric fidelity, as measured by specific error metrics, until a global error threshold is exceeded [S1].

### Inputs and Outputs
*   **Input:** A k-d tree grid representing an isosurface, defined by intersection points and normals on grid edges [S1].
*   **Input:** User-defined error thresholds $\epsilon_{\text{on}}, \epsilon_{\text{in}}, \epsilon_{\text{out}}$ [S1].
*   **Output:** A simplified k-d tree grid with fewer partitioning faces [S1].

### Data Structures
The method represents the isosurface as a set of planes $S$ derived from intersection points and normals [S1]. To compute error metrics efficiently, it uses the dual quadric $P = (A, b, c)$ [S1].

**Dual Quadric Layout:**
*   $A$: Symmetric $3 \times 3$ matrix.
*   $b$: $3$-vector.
*   $c$: Scalar.

These coefficients are computed from a set of $k$ points $v_1, \dots, v_k$ belonging to a plane segment:
$$ A = \sum_{i=1}^k v_i v_i^T $$
$$ b = \sum_{i=1}^k v_i $$
$$ c = k $$

### Numbered Steps

1.  **Initialization:** Identify the set of planes $S$ representing the primitive shape of the isosurface from the intersection points and normals of the k-d tree's working grid edges [S1].
2.  **Simplification Loop:**
    a. Identify the partitioning face in the current grid that results in the minimal increase in error metrics upon removal [S1].
    b. Remove the identified partitioning face [S1].
    c. Update the geometric representation (planes $S$ and associated point sets) [S1].
    d. Compute the error metrics $E_{\text{on}}, E_{\text{in}}, E_{\text{out}}$ for the simplified grid [S1].
    e. If any computed error exceeds its respective threshold ($\epsilon_{\text{on}}, \epsilon_{\text{in}}, \epsilon_{\text{out}}$), terminate the process [S1].
    f. Otherwise, repeat from step 2a [S1].

### Formulas

**On-Metric ($E_{\text{on}}$):**
Measures the distance between the original and simplified isosurface representations [S1]. It is defined as the maximum over all planes $s \in S$ of the average squared distance of points $v \in P_s$ from plane $s$ [S1]:
$$ E_{\text{on}} = \max_{s \in S} \frac{1}{|P_s|} \sum_{v \in P_s} d_S(v)^2 $$
where $d_S(v)$ is the distance of point $v$ from plane $s$ [S1].

**In-Metric ($E_{\text{in}}$) and Out-Metric ($E_{\text{out}}$):**
Originally defined as the maximum distance from interior points $p_{\text{in}} \in P_{\text{in}}$ to the exit of the inside $I$, and exterior points $p_{\text{out}} \in P_{\text{out}}$ to the exit of the exterior $O$ [S1]:
$$ E_{\text{in}} = \max_{p_{\text{in}} \in P_{\text{in}}} d_I(p_{\text{in}}) $$
$$ E_{\text{out}} = \max_{p_{\text{out}} \in P_{\text{out}}} d_O(p_{\text{out}}) $$

Since the distance $d_I$ and $d_O$ correlate with the distance to the surface plane $S$ when points are near the surface edge, these are rewritten using $d_S$ [S1]:
$$ E_{\text{in}} = \max_{p_{\text{in}} \in IP_{\text{in}}} d_S(p_{\text{in}}) $$
$$ E_{\text{out}} = \max_{p_{\text{out}} \in OP_{\text{out}}} d_S(p_{\text{out}}) $$
where $IP_{\text{in}}$ is the set of interior points and $OP_{\text{out}}$ is the set of exterior points [S1].

**Efficient Computation of Squared Distance Sum:**
To compute the summation of squared distances $E(n, d)$ for a plane defined by normal $n$ and scalar $d$ for points $v_1, \dots, v_k$, the method uses the dual quadric coefficients [S1]:
$$ E(n, d) = \frac{1}{k} \sum_{i=1}^k (n^T v_i + d)^2 $$
Substituting the dual quadric coefficients yields:
$$ E(n, d) = \frac{1}{k}(n^T A n - 2dn^T b + d^2 c) $$

**Covariance Matrix for Plane Fitting:**
When determining the optimal plane for a set of points, the normal $n$ is associated with the eigenvector of the covariance matrix $Z$ corresponding to the least eigenvalue [S1]. The covariance matrix is computed as:
$$ Z = \frac{1}{k-1} \left( A - \frac{bb^T}{c} \right) $$
where $A, b, c$ are the dual quadric coefficients [S1].

### Parameters
*   $\epsilon_{\text{on}}$: Threshold for on-metric error [S1].
*   $\epsilon_{\text{in}}$: Threshold for in-metric error [S1].
*   $\epsilon_{\text{out}}$: Threshold for out-metric error [S1].

### Edge Cases and Pitfalls
*   **Precision:** The computation involves matrix operations ($A, b, c$) and eigenvalue decomposition for $Z$, requiring numerical stability considerations when $k$ is small or points are degenerate [S1].
*   **Boundary Conditions:** The definition of "inside" and "outside" exits ($I$ and $O$) relies on the k-d tree grid representation, requiring careful handling when topology is ambiguous [S1].
*   **Metric Selection:** The method distinguishes itself from QEF minimization by not solving for a vertex position $\hat{x}$ via normal equations ($A^T A \hat{x} = A^T b$), but rather evaluating error based on point positions relative to the simplified object [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Provides explicit geometric error control via distinct on, in, and out metrics, and enables efficient error sum evaluation using dual quadrics [S1].
*   **Limitations:** Requires maintaining and updating the plane set $S$ and point sets $P_s, IP_{\text{in}}, OP_{\text{out}}$ throughout the simplification process [S1].
*   **When to use:** When explicit geometric error bounds are required for isosurface simplification in k-d tree representations [S1].
*   **When not:** When QEF-based vertex minimization or topology-preserving clustering is preferred [S1].

## Background
This method is evaluated alongside manifold dual contouring algorithms using k-d tree and octree data structures [S1]. It is contrasted with octree-based simplification using QEFs and manifold vertex clustering [S1]. The approach was developed to offer an alternative error measurement strategy compared to standard QEF minimization in dual contouring [S1].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26

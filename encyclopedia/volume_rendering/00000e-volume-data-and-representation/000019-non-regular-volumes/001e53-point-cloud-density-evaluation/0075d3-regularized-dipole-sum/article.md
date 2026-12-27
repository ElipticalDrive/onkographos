# Regularized Dipole Sum

Also called: dipole sum, regularized Poisson kernel sum

## Overview
The Regularized Dipole Sum is a scalar field representation for geometry and radiance defined as a weighted sum of regularized Poisson kernels centered at oriented point cloud locations [S1]. It solves the problem of robust geometry representation in inverse rendering by allowing learnable per-point attributes to model noise and outliers, unlike the standard winding number which uses fixed unit weights [S1]. It sets itself apart from its siblings by explicitly decoupling geometry modification from point location updates, enabling the suppression of outliers without moving the underlying points [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An oriented point cloud $\mathbf{P} = \{(\mathbf{p}_m, \mathbf{n}_m, A_m)\}_{m=1}^M$, where $\mathbf{p}_m$ is the position, $\mathbf{n}_m$ is the normal, and $A_m$ is the area weight for point $m$ [S1]. A regularization parameter $\varepsilon \ge 0$ [S1]. A moment function with per-point samples $f_m$ for $m=1, \dots, M$ [S1].
*   **Output:** A scalar field $\widetilde{f}_\varepsilon(x)$ and the derived geometry field $F(x)$ [S1].

**Data Structures:**
*   **Point Cloud:** A list of $M$ points. Each point stores: $\mathbf{p}_m \in \mathbb{R}^3$ (Position), $\mathbf{n}_m \in \mathbb{R}^3$ (Normal vector), and $A_m \in \mathbb{R}$ (Area weight) [S1]. The learnable geometry attribute $f_m \in \mathbb{R}$ is stored separately per point [S1].
*   **Regularization Parameter:** $\varepsilon \in \mathbb{R}_{\ge 0}$ [S1].

**Formulas:**
The regularized Poisson kernel $\mathbf{p}_\varepsilon(x, \mathbf{p}_m)$ is defined in the parent context (Equation 14 of [S1]). The Regularized Dipole Sum $\widetilde{f}_\varepsilon(x)$ is calculated as:

$$
\widetilde{f}_\varepsilon(x) \equiv \sum_{m=1}^M A_m \mathbf{p}_\varepsilon(x, \mathbf{p}_m) f_m \quad (17)
$$

The geometry field $F(x)$ is derived from the dipole sum:

$$
F(x) \equiv \frac{1}{2} - \widetilde{f}_\varepsilon(x) \quad (18)
$$

**Parameters:**
*   $f_m$: Learnable per-point geometry attribute. Initialization sets $f_m = 1$ for all $m$, which initializes the field to equal the regularized winding number [S1]. Optimization during inverse rendering decreases $f_m$ towards $0$ to diminish outlier influence or adjusts it to correct noisy locations and holes without moving $\mathbf{p}_m$ [S1].
*   $\varepsilon$: Regularization parameter. $\varepsilon \ge 0$ [S1].

**Steps:**
1. Initialize all geometry attributes $f_m = 1$ for $m=1, \dots, M$ [S1].
2. For a query point $x$, compute the regularized Poisson kernel $\mathbf{p}_\varepsilon(x, \mathbf{p}_m)$ for each point $m$ in the cloud [S1].
3. Compute the weighted sum: $\widetilde{f}_\varepsilon(x) = \sum_{m=1}^M A_m \mathbf{p}_\varepsilon(x, \mathbf{p}_m) f_m$ [S1].
4. Compute the geometry field: $F(x) = \frac{1}{2} - \widetilde{f}_\varepsilon(x)$ [S1].
5. Convert $F(x)$ to vacancy $v$ and attenuation coefficient $\alpha$ using the methods defined in the parent context (Equations 3 and 4 of [S1]).
6. During inverse rendering, optimize $f_m$ to update scene geometry, where decreasing $f_m$ reduces outlier influence and adjusting $f_m$ allows geometry correction without moving $\mathbf{p}_m$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def regularized_poisson_kernel(x, p, epsilon):
    # [G] Defined in parent article Equation 14. Not given in the sources.
    raise NotImplementedError("Kernel definition not provided in sources.")

def compute_regularized_dipole_sum(x, points, epsilon):
    f_tilde = 0.0
    for point in points:
        p_m = point['p']
        A_m = point['A']
        f_m = point['f']
        kernel_val = regularized_poisson_kernel(x, p_m, epsilon)
        f_tilde += A_m * kernel_val * f_m
    return f_tilde

def compute_geometry_field(x, points, epsilon):
    f_tilde = compute_regularized_dipole_sum(x, points, epsilon)
    F = 0.5 - f_tilde
    return F
```

**Edge Cases and Pitfalls:**
*   **Outliers:** If $f_m$ is not optimized, outliers contribute fully to the field [S1]. The method relies on optimization to set $f_m \approx 0$ for outliers [S1].
*   **Initialization:** Setting $f_m \neq 1$ initially deviates from the regularized winding number baseline [S1].

## Subtopics

### [Barnes-Hut Fast Summation](23364-barnes-hut-fast-summation.md)
An algorithm that accelerates the evaluation of dipole sums for geometry and radiance fields by approximating the contribution of distant clusters of points using a single centroid, enabling efficient inverse rendering on dense point clouds. Choose this when dealing with dense point clouds where naive summation is too slow.

### Multi-moment dipole sum query
A query technique that retrieves all moment attributes (geometry and appearance) stored in a point cloud for a given ray location $x$ in a single traversal, avoiding redundant tree traversals for each attribute [S1]. For a sampled ray location $x$, it performs a single primal tree traversal to compute dipole sums for all moment attributes $b$, including the geometry attribute $f$ and appearance attributes $\ell_m$ for $m = 1, \dots, M$, followed by a single adjoint query using the same traversal pattern to retrieve adjoint attributes for all moment attributes [S1]. When computing dipole sums for appearance attributes, the foreshortening term should be skipped to improve training stability [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Measured Performance:** Not given in the sources. [S1]
*   **Scaling:** Not given in the sources. [S1]
*   **Strengths:** Allows diminishing outlier influence by optimizing $f_m$; enables geometry modification (e.g., correcting holes) without moving points, which facilitates faster inverse rendering [S1].
*   **Limitations:** Requires optimization of $f_m$ during inverse rendering to achieve robustness against outliers [S1].
*   **When to use:** When robust geometry representation is needed in the presence of noisy or outlier point clouds, and when inverse rendering performance can benefit from fixed point locations [S1].
*   **When not to use:** Not given in the sources. [S1]

## Background
The Regularized Dipole Sum was introduced in "3D Reconstruction with Fast Dipole Sums" [S1]. It generalizes the point-cloud winding number by allowing non-unit weights $f_m$, addressing shortcomings of the standard winding number in handling noise and outliers [S1]. It is used in inverse rendering pipelines to define point-based geometry fields [S1].

## Sources
[S1] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28

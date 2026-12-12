# NURBS Spline Representation for Measurement Coordinates

Also called: NURBS spline representation, NURBS surface for measurement coordinates, NURBS surface optimization for measurement coordinates, Rational B-spline optimization for view angles

## Overview
This method represents uncertain measurement coordinates (such as view angles, tilt angles, or detector locations) as a NURBS surface whose control points and weights are optimized alongside a volume reconstruction network [S1, unofficial]. It differs from implicit neural representations by using fixed-degree spline basis functions with explicitly optimized control points [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Nominal measurement coordinates $\mathbf{m} = [\theta', t']^T$ (e.g., view angle and detector location) [S1, unofficial]. Degrees of the NURBS surface for each dimension: $d_\Theta, d_T \in \mathbb{Z}^+$ [S1, unofficial]. Number of segments per dimension: $J$ (for $\theta$) and $K$ (for $t$) [S1, unofficial].
*   **Outputs:** Corrected measurement coordinates $\mathbf{m}_{corr}$ mapped through the NURBS surface [S1, unofficial]. Rational basis weights $b_{j,k}$ used to interpolate control point corrections [S1, unofficial].

**Data Structures:**
1.  **Knot Vector:** A 1D array of size $N_{knot} = J + d + 1$ for each dimension [S1, unofficial]. Elements $k_u$ for $0 \le u < d + 1$ are set to $0$ [S1, unofficial]. Elements $k_u$ for $d + 1 \le u \le J$ are uniformly spaced between $0$ and $1$ [S1, unofficial]. Elements $k_u$ for $J < u \le J + d$ are set to $1$ [S1, unofficial].
2.  **Control Points:** A grid of learnable vectors $\mathbf{Q}_{u,v}$ of size $J \times K$ [S1, unofficial].
3.  **Weights:** A grid of learnable scalar weights $w_{u,v}$ of size $J \times K$ [S1, unofficial].

**Steps:**
1.  **Construct Knot Vectors:** Generate the knot vector for the view angle dimension with $J + d_\Theta + 1$ elements and the detector location dimension with $J + d_T + 1$ elements using the distribution rule above [S1, unofficial].
2.  **Compute 1D B-Spline Basis Functions:** For a given coordinate value $\xi$ (either $\theta'$ or $t'$), compute the B-spline basis functions $Q_{u,d}(\xi)$ for all $u$ using the Cox-de Boor recursion [S1, unofficial].
3.  **Form Tensor Product Surface:** Combine the 1D basis functions into 2D rational basis functions $b_{j,k}([\theta', t']^T)$ [S1, unofficial].
4.  **Interpolate Correction:** Apply the rational basis functions to the learnable control points and weights to determine the final coordinate mapping [S1, unofficial].

**Formulas:**
The rational basis function $b_{j,k}$ for indices $j \in [0, J-1]$ and $k \in [0, K-1]$ is defined as [G]:

$$
b_{j,k}([\theta', t']^T) = \frac{w_{j,k} Q_{j,d_\Theta}(\theta') Q_{k,d_T}(t')}{\sum_{u=0}^{J-1} \sum_{v=0}^{K-1} w_{u,v} Q_{u,d_\Theta}(\theta') Q_{v,d_T}(t')}
$$

where:
*   $w_{u,v}$ are the learnable weights [S1, unofficial].
*   $Q_{u,d_\Theta}(\theta')$ is the $u$-th B-spline basis function of degree $d_\Theta$ evaluated at $\theta'$ [S1, unofficial].
*   $Q_{v,d_T}(t')$ is the $v$-th B-spline basis function of degree $d_T$ evaluated at $t'$ [S1, unofficial].

The B-spline basis functions $Q_{u,d}(\xi)$ are computed using the Cox-de Boor recursion [S1, unofficial]:

$$
Q_{u,0}(\xi) = \begin{cases} 
1 & \text{if } k_u \le \xi < k_{u+1} \\
0 & \text{otherwise}
\end{cases}
$$

$$
Q_{u,d}(\xi) = \frac{\xi - k_u}{k_{u+d} - k_u} Q_{u,d-1}(\xi) + \frac{k_{u+d+1} - \xi}{k_{u+d+1} - k_{u+1}} Q_{u+1,d-1}(\xi)
$$

**Parameters:**
*   $d_\Theta, d_T$: Degrees of the spline in each dimension [S1, unofficial].
*   $J, K$: Number of segments per dimension [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Denominators:** In the Cox-de Boor recursion, if a denominator ($k_{u+d} - k_u$ or $k_{u+d+1} - k_{u+1}$) is zero, the entire term is set to zero [S1, unofficial].
*   **Boundary Conditions:** The knot vector construction ensures that the basis functions cover the interval $[0, 1]$ continuously, with clamping at the boundaries [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_knot_vector(num_segments, degree):
    size = num_segments + degree + 1
    knots = [0.0] * size
    for u in range(size):
        if u < degree + 1:
            knots[u] = 0.0
        elif u > num_segments:
            knots[u] = 1.0
        else:
            knots[u] = (u - (degree + 1)) / (num_segments - degree)
    return knots

def cox_de_boor(u, degree, xi, knots):
    if degree == 0:
        return 1.0 if knots[u] <= xi < knots[u + 1] else 0.0
    term1 = 0.0
    denom1 = knots[u + degree] - knots[u]
    if denom1 != 0:
        term1 = ((xi - knots[u]) / denom1) * cox_de_boor(u, degree - 1, xi, knots)
    term2 = 0.0
    denom2 = knots[u + degree + 1] - knots[u + 1]
    if denom2 != 0:
        term2 = ((knots[u + degree + 1] - xi) / denom2) * cox_de_boor(u + 1, degree - 1, xi, knots)
    return term1 + term2

def nurbs_basis(theta_prime, t_prime, J, K, d_theta, d_t, weights, knots_theta, knots_t):
    Q_theta = [cox_de_boor(u, d_theta, theta_prime, knots_theta) for u in range(J)]
    Q_t = [cox_de_boor(v, d_t, t_prime, knots_t) for v in range(K)]
    denom = sum(weights[u][v] * Q_theta[u] * Q_t[v] for u in range(J) for v in range(K))
    basis = [[0.0] * K for _ in range(J)]
    for j in range(J):
        for k in range(K):
            if denom == 0:
                basis[j][k] = 0.0
            else:
                basis[j][k] = (weights[j][k] * Q_theta[j] * Q_t[k]) / denom
    return basis
```

## Subtopics

### [NURBS-based Uncalibrated Imaging Reconstruction](16412-nurbs-based-uncalibrated-imaging-reconstruction.md)
Reconstructs CT volumes from projections with uncertain measurement coordinates by modeling the coordinates as a NURBS surface. It differs by explicitly optimizing control points alongside a U-Net network.

## Operating characteristics

## Background
The method originates from differentiable imaging frameworks that integrate geometric calibration into the reconstruction process [S1, unofficial]. It builds on the NURBS-Diff module [S1, unofficial], which provides differentiable NURBS evaluation [S1, unofficial]. The specific application to uncalibrated imaging reconstruction was proposed in "Differentiable Uncalibrated Imaging" [S1, unofficial], addressing the problem of view angle and detector position uncertainty in CT reconstruction [S1, unofficial].

## Sources
[S1] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)

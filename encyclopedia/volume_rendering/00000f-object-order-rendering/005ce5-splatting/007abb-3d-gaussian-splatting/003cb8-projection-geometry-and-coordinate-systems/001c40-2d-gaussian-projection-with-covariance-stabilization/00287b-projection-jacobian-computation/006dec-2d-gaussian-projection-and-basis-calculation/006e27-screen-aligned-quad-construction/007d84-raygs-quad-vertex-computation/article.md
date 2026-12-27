# RayGS Quad Vertex Computation
Also called: RayGS quad construction, RayGS vertex generation

## Overview
RayGS Quad Vertex Computation generates the 3D vertices of a quad surface that approximates the support of a 3D Gaussian primitive for hardware rasterization [S1]. It ensures consistent orientation and preserves camera ray support [S1]. It differs from screen-aligned approaches by constructing a quad in 3D space that aligns with the Gaussian's projected ellipse, enabling stable ray-based opacity evaluation [S1].

## How it works
**Inputs:**
*   $\mathbf{Q}_{0:2} \in \mathbb{R}^{3 \times 2}$: The first two columns of the projection matrix $\mathbf{Q}$ [S1].
*   $\mu \in \mathbb{R}^3$: The 3D center of the Gaussian [S1].
*   $b, c, \kappa$: Scalar parameters used in scaling and vertex computation [S1].

**Outputs:**
*   $V_{\text{ray}}$: The set of 3D vertices for the quad [S1].

**Data Structures:**
*   $U_{\text{ray}} \in \mathbb{R}^{2 \times 2}$: Rotation matrix formed by stacking eigenvectors [S1].
*   $T_{\text{ray}} \in \mathbb{R}^{3 \times 3}$: Transformation matrix $[\mathbf{Q}_{0:2} U_{\text{ray}} \quad \mu]$ [S1].
*   $Z_{\text{ray}} \in \mathbb{R}^{3 \times 4}$: Canonical quad vertices scaled by $\frac{\sqrt{\kappa}}{b}$ [S1].

**Steps:**
1.  **Construct Matrix B:** Compute $B := \mathbf{Q}_{0:2}^\top \mathbf{Q}_{0:2}$ [S1].
2.  **Compute Major Axis Vector ($u_1$):** Find the eigenvector of $B$ corresponding to the maximum eigenvalue, solving $\max_{u \in \mathbb{S}_1} u^\top B u$ [S1].
3.  **Compute Minor Axis Vector ($u_0$):** Compute $u_0$ by rotating $u_1$ by 90 degrees anticlockwise in 2D, which corresponds to the minimum eigenvalue eigenvector and ensures consistent quad orientation [S1].
4.  **Form Rotation Matrix:** Stack $u_0$ and $u_1$ as columns: $U_{\text{ray}} := (u_0, u_1)$ [S1].
5.  **Compute Transformation Matrix:** Construct $T_{\text{ray}} := [\mathbf{Q}_{0:2} U_{\text{ray}} \quad \mu]$ [S1].
6.  **Compute Canonical Vertices:** Define canonical quad vertices $\mathbf{0}$ (corners of a unit square in 2D) and compute $Z_{\text{ray}} := \frac{\sqrt{\kappa}}{b} \mathbf{0}$ [S1].
7.  **Compute Final Vertices:** Calculate $V_{\text{ray}} := T_{\text{ray}} \mathcal{H}(Z_{\text{ray}})$, where $\mathcal{H}$ maps the canonical coordinates to 3D space [S1].

**Formulas:**
*   Quadratic form: $u_1 \in \arg \max_{u \in \mathbb{S}_1} u^\top B u$, where $B := \mathbf{Q}_{0:2}^\top \mathbf{Q}_{0:2}$ [S1].
*   Rotation matrix: $U_{\text{ray}} := (u_0, u_1)$ [S1].
*   Transformation matrix: $T_{\text{ray}} := [\mathbf{Q}_{0:2} U_{\text{ray}} \quad \mu]$ [S1].
*   Scaled canonical vertices: $Z_{\text{ray}} := \frac{\sqrt{\kappa}}{b} \mathbf{0}$ [S1].
*   Final vertices: $V_{\text{ray}} := T_{\text{ray}} \mathcal{H}(Z_{\text{ray}})$ [S1].
*   The method also applies a scaling factor of $\frac{c^2}{c^2 - \kappa}$ to preserve camera ray support and enable stable computation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_raygs_quad_vertices(Q_02, mu, b, kappa):
    # Q_02: list of 3 lists of 2 floats, mu: list of 3 floats
    # 1. B = Q_02^T @ Q_02
    B = [[sum(Q_02[i][k] * Q_02[j][k] for k in range(3)) for j in range(2)] for i in range(2)]
    # 2. Max eigenvector u1 of B (closed-form for 2x2 symmetric)
    a, b_mat, c = B[0][0], B[0][1], B[1][1]
    lam_max = (a + c + ((a - c)**2 + 4 * b_mat**2)**0.5) / 2
    u1 = [lam_max - c, b_mat] if abs(lam_max - c) > 1e-9 else [1.0, 0.0]
    norm = (u1[0]**2 + u1[1]**2)**0.5
    u1 = [x / norm for x in u1]
    # 3. u0 rotated 90 deg anticlockwise
    u0 = [-u1[1], u1[0]]
    # 4. U_ray = (u0, u1)
    U_ray = [u0, u1]
    # 5. T_ray = [Q_02 @ U_ray | mu]
    Q_U = [[sum(Q_02[i][k] * U_ray[k][j] for k in range(2)) for j in range(2)] for i in range(3)]
    T_ray = [[Q_U[i][0], Q_U[i][1], mu[i]] for i in range(3)]
    # 6. Canonical vertices scaled
    canonical = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]
    scale = (kappa**0.5) / b
    Z_ray = [[v[0] * scale, v[1] * scale, v[2]] for v in canonical]
    # 7. V_ray = T_ray @ Z_ray^T
    V_ray = []
    for v in Z_ray:
        V_ray.append([sum(T_ray[i][j] * v[j] for j in range(3)) for i in range(3)])
    return V_ray
```

**Parameters:**
*   $b, c, \kappa$: Not given in the sources.

**Edge Cases and Pitfalls:**
*   Near plane clipping causes visible discontinuities if a quad intersects the clipping plane [S1]. The method assumes near plane clipping is disabled [S1]. Frustum culling based on a near plane is still applicable [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by the closed-form eigendecomposition of a $2 \times 2$ matrix [S1].
*   **Strengths:** Preserves camera ray support, enabling stable and efficient ray-based opacity evaluation [S1]. Consistent quad orientation [S1].
*   **Limitations:** Requires near plane clipping to be disabled to avoid artifacts [S1].

## Background
Originated in "Hardware-Rasterized Ray-Based Gaussian Splatting" [S1]. It addresses the need for stable and efficient rendering of 3D Gaussians using hardware rasterization by constructing quads that align with the Gaussian's projected ellipse [S1].

## Sources
[S1] Hardware-Rasterized Ray-Based Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.00054, fetched 2026-11-04

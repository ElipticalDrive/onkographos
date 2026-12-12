# Hermite Interpolation of Scalar Fields

Also called: C1-continuous Hermite Interpolation, Hermite Interpolation

## Overview
Hermite interpolation of scalar fields renders scalar-valued functions (such as height fields and signed distance fields) by storing partial derivatives alongside function values on a regular grid [S1, unofficial]. Unlike bilinear or trilinear filtering which yield $C^0$ approximations, this method guarantees a globally $C^1$-continuous result by using Hermite basis functions to interpolate between samples [S1, unofficial]. It serves as a storage-efficient replacement for normal mapping, as surface normals can be derived analytically from the stored gradient data without requiring additional texture storage [S1, unofficial].

## How it works
**Inputs:** A regular grid where each node stores a scalar value $f$ and its gradient vector $\nabla f = (\partial_x f, \partial_y f, \partial_z f)$ [S1, unofficial].
**Outputs:** An interpolated scalar value $u(\mathbf{p})$ and its gradient $\nabla u(\mathbf{p})$ at any query point $\mathbf{p}$ [G].

**Data Structures:**
Each grid node stores the scalar value, three first-order partial derivatives, and three mixed partial derivatives ($\partial_{xy} f, \partial_{xz} f, \partial_{yz} f$) required for the 3D tensor-product construction [S1, unofficial].

**Algorithm:**
1. **Locate Cell:** Given query point $\mathbf{p} = (x, y, z)$, determine integer grid coordinates $(i, j, k)$ such that $i \le x < i+1$, etc. Compute local fractional coordinates $\alpha = x - i$, $\beta = y - j$, $\gamma = z - k$ [G].
2. **Retrieve Hermite Data:** Fetch the 8 corner values and derivative vectors of the unit cube defined by $(i,j,k)$ to $(i+1,j+1,k+1)$ [G].
3. **Approximate Mixed Derivatives:** If mixed partial derivatives are not explicitly computed, derive an approximation for three-dimensional first-order fields akin to Adini's method for parametric surface patches [S1, unofficial].
4. **Tensor-Product Interpolation:** Compute $u(\mathbf{p})$ by applying 1D cubic Hermite interpolation sequentially along each axis using the stored derivatives [S1, unofficial].
   - Define the 1D Hermite basis functions for parameter $t \in [0, 1]$:
     $$ h_{00}(t) = 2t^3 - 3t^2 + 1 $$
     $$ h_{10}(t) = t^3 - 2t^2 + t $$
     $$ h_{01}(t) = -2t^3 + 3t^2 $$
     $$ h_{11}(t) = t^3 - t^2 $$
   - These satisfy: $h_{00}(0)=1, h'_{00}(0)=0, h_{00}(1)=0, h'_{00}(1)=0$, etc. [G]
   - The value is computed as:
     $$ u(\mathbf{p}) = \sum_{a,b,c \in \{0,1\}} \left( h_{a0}(\alpha)h_{b0}(\beta)h_{c0}(\gamma)f_{i+a,j+b,k+c} + h_{a1}(\alpha)h_{b0}(\beta)h_{c0}(\gamma)\partial_x f_{i+a,j+b,k+c} + \dots \right) $$
     where the expansion includes terms for values, first-order derivatives, and mixed derivatives weighted by the corresponding basis functions [S1, G, unofficial].
5. **Compute Gradient:** Derive $\nabla u(\mathbf{p})$ analytically by differentiating the basis functions with respect to $\alpha, \beta, \gamma$ and scaling by the grid spacing (assumed 1.0 for local coordinates) [G].
6. **Shading:** Use the exact normals of the reconstructed cubic Hermite surface, $\mathbf{n} = -\nabla u(\mathbf{p}) / \|\nabla u(\mathbf{p})\|$, as shading normals [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interpolate_3d_hermite(corners, alpha, beta, gamma):
    """
    Interpolate scalar field value and gradient at local coordinates (alpha, beta, gamma).
    corners: list of 8 tuples (val, gx, gy, gz, gxy, gxz, gyz, gxyz) ordered by (a,b,c) in {0,1}^3.
    Returns (value, (gx, gy, gz)).
    """
    val = 0.0
    gx = 0.0
    gy = 0.0
    gz = 0.0

    for a in range(2):
        for b in range(2):
            for c in range(2):
                idx = a * 4 + b * 2 + c
                v, gx_c, gy_c, gz_c, gxy_c, gxz_c, gyz_c, gxyz_c = corners[idx]

                # Basis functions and their derivatives for each axis
                if a == 0:
                    ha, dha = 2 * alpha**3 - 3 * alpha**2 + 1, 6 * alpha**2 - 6 * alpha
                    hda, ddha = alpha**3 - 2 * alpha**2 + alpha, 3 * alpha**2 - 4 * alpha + 1
                else:
                    ha, dha = -2 * alpha**3 + 3 * alpha**2, -6 * alpha**2 + 6 * alpha
                    hda, ddha = alpha**3 - alpha**2, 3 * alpha**2 - 2 * alpha

                if b == 0:
                    hb, dhb = 2 * beta**3 - 3 * beta**2 + 1, 6 * beta**2 - 6 * beta
                    hdb, ddhb = beta**3 - 2 * beta**2 + beta, 3 * beta**2 - 4 * beta + 1
                else:
                    hb, dhb = -2 * beta**3 + 3 * beta**2, -6 * beta**2 + 6 * beta
                    hdb, ddhb = beta**3 - beta**2, 3 * beta**2 - 2 * beta

                if c == 0:
                    hc, dhc = 2 * gamma**3 - 3 * gamma**2 + 1, 6 * gamma**2 - 6 * gamma
                    hdc, ddhc = gamma**3 - 2 * gamma**2 + gamma, 3 * gamma**2 - 4 * gamma + 1
                else:
                    hc, dhc = -2 * gamma**3 + 3 * gamma**2, -6 * gamma**2 + 6 * gamma
                    hdc, ddhc = gamma**3 - gamma**2, 3 * gamma**2 - 2 * gamma

                # Tensor product weights for value and derivatives
                w_val = ha * hb * hc
                w_gx = dha * hb * hc
                w_gy = ha * dhb * hc
                w_gz = ha * hb * dhc

                # Weights for derivative contributions (using derivative basis derivatives)
                w_gx_gx = ddha * hb * hc
                w_gy_gy = ha * ddhb * hc
                w_gz_gz = ha * hb * ddhc

                # Mixed derivative weights for gradient
                w_gx_gxy = ddha * hdb * hc
                w_gx_gxz = ddha * hb * hdc
                w_gx_gxyz = ddha * hdb * hdc

                w_gy_gxy = ha * ddhb * hc
                w_gy_gyz = ha * hb * ddhc
                w_gy_gxyz = ha * ddhb * hdc

                w_gz_gxz = ha * hb * ddhc
                w_gz_gyz = ha * ddhc * hb
                w_gz_gxyz = ha * ddhc * hdb

                # Accumulate value
                val += w_val * v

                # Accumulate gradient
                gx += w_gx * v + w_gx_gx * gx_c + w_gx_gxy * gxy_c + w_gx_gxz * gxz_c + w_gx_gxyz * gxyz_c
                gy += w_gy * v + w_gy_gy * gy_c + w_gy_gxy * gxy_c + w_gy_gyz * gyz_c + w_gy_gxyz * gxyz_c
                gz += w_gz * v + w_gz_gz * gz_c + w_gz_gxz * gxz_c + w_gz_gyz * gyz_c + w_gz_gxyz * gxyz_c

    return val, (gx, gy, gz)
```

**Edge Cases:**
- **Boundary Conditions:** At grid boundaries, derivatives must be handled carefully (e.g., one-sided differences or clamping) to maintain $C^1$ continuity if the field extends beyond the grid [G].
- **Mixed Derivative Approximation:** If mixed derivatives are not stored, the approximation quality affects the smoothness. Adini's method is suggested as a robust approach [S1, unofficial].

## Subtopics

### Floating Scale Surface Reconstruction (FSSR) Integration
In the context of Floating Scale Surface Reconstruction (FSSR), Hermite interpolation is used to improve the accuracy of isosurface extraction [S2]. The original FSSR weighting function is not $C^1$-continuous; it is replaced with $w(r) = \frac{1}{12} (r - 3)^{12} (r + 1)^4$ to ensure $C^1$ continuity [S2]. In FSSR, using cubic Hermite interpolation improves mean and RMS error and visual appearance compared to quadratic methods, although maximum error can remain large [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point, as it involves a fixed number of arithmetic operations (tensor product of 8 corners) [G].
- **Memory Complexity:** $O(N)$ where $N$ is the number of grid points, but with a higher constant factor than linear interpolation due to storing gradients and mixed derivatives (7 floats per voxel vs 1) [G].
- **Strengths:** Provides $C^1$ continuity, allowing for exact analytical normals which result in richer visual appearance and smoother shading compared to $C^0$ methods [S1, unofficial]. It can replace normal mapping if gradients are already available, saving texture memory [S1, unofficial].
- **Limitations:** Requires more storage than linear interpolation. Mixed partial derivatives must be derived if not explicitly computed, which requires additional implementation effort [S1, unofficial].
- **When to use:** Real-time rendering of height fields and signed distance fields where smooth shading is critical [S1, unofficial].

## Background
Hermite interpolation of scalar fields was proposed as a technique for accelerating sphere tracing and rendering scalar-valued functions in real-time computer graphics [S1, unofficial]. It generalizes the concept of storing normals to storing full gradient information within the scalar field samples themselves. The method is applicable to arbitrary orders and dimensions [S1, unofficial]. It has been implemented in surface reconstruction algorithms like Poisson Surface Reconstruction (PSR) and FSSR to analyze the impact of Hermite interpolation on real surface reconstruction [S2].

## Sources
[S1] Accelerating Sphere Tracing, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S2] Accurate Isosurface Interpolation with Hermite Data, https://ieeexplore.ieee.org/document/7335492/, fetched 2026-11-05

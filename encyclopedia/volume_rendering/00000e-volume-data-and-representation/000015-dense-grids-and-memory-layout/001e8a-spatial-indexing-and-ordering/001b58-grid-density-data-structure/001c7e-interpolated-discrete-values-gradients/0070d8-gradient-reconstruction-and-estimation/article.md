# Gradient Reconstruction and Estimation
## Overview
Gradient reconstruction computes the first-order spatial derivatives of a scalar field $f(\mathbf{v})$ at continuous positions from discrete voxel data, producing a vector field $\nabla f(\mathbf{v}) = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})^T$ that indicates the direction and magnitude of the steepest ascent [S1]. This family handles the reconstruction of the gradient field from an uncertain scalar field, resulting in a trivariate random vector representing the uncertainties of partial derivatives [S1].
## Shared principles
All methods in this family share the fundamental goal of approximating the continuous gradient $\nabla f(\mathbf{v})$ from discrete samples [G]. The core mechanism involves combining scalar field values from neighboring voxels using a basis function or difference kernel to produce a vector output [G].
1. **Linear Combination of Neighbors**: The gradient at a query point $\mathbf{v}$ is computed as a linear combination of values from neighboring voxels $\mathbf{v}_i$ [S1].
   $$ \begin{bmatrix} Y_x \\ Y_y \\ Y_z \end{bmatrix} = \sum_i \begin{bmatrix} \alpha_i \\ \beta_i \\ \gamma_i \end{bmatrix} X_i $$
   where the weights $\begin{bmatrix} \alpha_i \\ \beta_i \\ \gamma_i \end{bmatrix} = \rho(\mathbf{v} - \mathbf{v}_i)$ are derived from the basis function $\rho$ [S1].
2. **Basis Function Derivation**: The basis function $\rho$ is a derivative reconstruction filter obtained by convolving a continuous interpolation filter with a digital derivative filter [S1]. In volume rendering, the most common choice is the combination of linear interpolation and central difference [S1].
3. **Support Limitation**: For voxels falling out of the support of $\rho$, zero weights are assigned, so only $M$ neighbors are involved in the estimation [S1].
4. **Uncertainty Propagation**: When data uncertainties are modeled as (scaled) uniform distributions, the distribution of each partial derivative is a box spline [S1]. The joint distribution of the uncertain gradient $\mathbf{Y}$ is a trivariate box spline whose direction vectors are the weights $[\alpha_i, \beta_i, \gamma_i]^T$ [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_gradient_uncertain(neighbors, query_point):
    """
    Estimates the uncertain gradient at query_point using linear combinations of neighbors.
    neighbors: list of tuples (pos, value) where pos is v_i and value is X_i.
    query_point: coordinates v.
    """
    grad = [0.0, 0.0, 0.0]
    for pos, val in neighbors:
        dx = query_point[0] - pos[0]
        dy = query_point[1] - pos[1]
        dz = query_point[2] - pos[2]
        # Basis function rho: combination of linear interpolation and central difference
        wx = 0.5 * (1.0 - abs(dx))
        wy = 0.5 * (1.0 - abs(dy))
        wz = 0.5 * (1.0 - abs(dz))
        weight = wx * wy * wz
        if weight > 0.0:
            grad[0] += weight * val
            grad[1] += weight * val
            grad[2] += weight * val
    return grad
```
## Subtopics

### [Interpolated SDF Gradient Calculation](12389-interpolated-sdf-gradient-calculation.md)
computes the gradient of a Signed Distance Field at a continuous position by interpolating gradients computed at the corners of a fixed $4 \times 4 \times 4$ voxel block. It differs from nearest-neighbor gradient lookup by providing smooth, continuous derivatives essential for stable ray marching and normal estimation, operating on a fixed local block size rather than a single voxel. It is chosen when high-quality normals are required for SDF-based rendering.

### [Gradient Estimation on BCC Grids](21755-gradient-estimation-on-bcc-grids.md)
provides algorithms for approximating volume gradients on a Body-Centered Cubic (BCC) grid. It addresses the problem of computing accurate surface normals from discrete scalar field samples on non-Cartesian lattices. It is distinguished by its adaptation to BCC topology, evaluating specialized estimators against standard Cartesian central differences. It is chosen when the underlying data structure is a BCC lattice.

### [Regression Methods](23533-regression-methods.md)
approximate the continuous gradient $\nabla f(\mathbf{v})$ by fitting a local polynomial model (typically a plane) to the scalar values of neighboring voxels. Unlike averaging methods, regression methods are chosen for their adaptability to low-quality, irregular, or adaptive meshes where uniform weighting fails.

### [Linear Gradient Reconstruction](23541-linear-gradient-reconstruction.md)
estimates the gradient $\nabla f(\mathbf{x}_0)$ of a scalar field $f$ discretized on an unstructured mesh by enforcing a first-order Taylor expansion at a query point $\mathbf{x}_0$. It differs from higher-order methods by assuming linear elements, which remain the standard for hardware-accelerated rendering due to interactive rate requirements. Unlike averaging-based siblings, regression-based variants explicitly minimize the residual error of the linear approximation, providing superior estimates on irregular elements.

### Uncertain Gradient Field Interpolation
Reconstruction of the gradient field from an uncertain scalar field, resulting in a trivariate random vector $\mathbf{Y}$ representing the uncertainties of partial derivatives along $x, y,$ and $z$ [S1].
- **Step**: For voxels falling out of the support of the basis function $\rho$, assign zero weights. Only $M$ neighbors are involved in gradient estimation [S1].
- **Formula**: The uncertain gradient is obtained from linear combinations of random variables $X_i$ at neighboring voxels $\mathbf{v}_i$:
  $$ \begin{bmatrix} Y_x \\ Y_y \\ Y_z \end{bmatrix} = \sum_i \begin{bmatrix} \alpha_i \\ \beta_i \\ \gamma_i \end{bmatrix} X_i \quad \text{with weights} \quad \begin{bmatrix} \alpha_i \\ \beta_i \\ \gamma_i \end{bmatrix} = \rho(\mathbf{v} - \mathbf{v}_i) \quad (6) $$
  where $\rho: \mathbb{R}^3 \to \mathbb{R}^3$ is the basis function (derivative reconstruction filter) [S1]. When data uncertainties are modeled as (scaled) uniform distributions, the distribution of each partial derivative is a box spline. The joint distribution of $\mathbf{Y}$ is a trivariate box spline whose direction vectors are the weights $[\alpha_i, \beta_i, \gamma_i]^T$ [S1].
- **Parameter**: $\rho$ is the basis function determining the contribution of each neighboring random variable. The most common choice in volume rendering is the combination of linear interpolation and central difference [S1].

## Background
The gradient is mathematically defined as the first-order derivative of the scalar field $f(\mathbf{v})$ [S1]. The reconstruction of the gradient field at an arbitrary position in an uncertain scalar field results in a trivariate random vector where components denote uncertainties of partial derivatives [S1]. The basis function $\rho$ can be represented as a derivative reconstruction filter obtained by convolving a continuous interpolation filter with a digital derivative filter [S1].
## Sources
[S1] Direct Volume Rendering with Nonparametric Models of Uncertainty, https://doi.org/10.1109/tvcg.2020.3030394, fetched 2026-10-26

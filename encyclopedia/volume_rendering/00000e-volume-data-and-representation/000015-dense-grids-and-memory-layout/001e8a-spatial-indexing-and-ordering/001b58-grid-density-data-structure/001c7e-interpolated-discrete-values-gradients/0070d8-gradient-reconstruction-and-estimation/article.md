# Gradient Reconstruction and Estimation


## Overview
Gradient reconstruction computes the first-order spatial derivatives of a scalar field $f(\mathbf{v})$ at continuous positions from discrete voxel data, producing a vector field $\nabla f(\mathbf{v}) = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})^T$ that indicates the direction and magnitude of the steepest ascent [S1]. This family focuses on estimating the rate of change from discrete samples, which is critical for lighting calculations, normal estimation in ray casting, and uncertainty propagation in volume rendering [S1].

## Shared principles
All methods in this family share the fundamental goal of approximating the continuous gradient $\nabla f(\mathbf{v})$ from discrete samples [G]. The core mechanism involves combining scalar field values from neighboring voxels using a basis function or difference kernel to produce a vector output [G].

1. **Linear Combination of Neighbors**: The gradient at a query point $\mathbf{v}$ is computed as a linear combination of scalar values from neighboring voxels $\mathbf{v}_i$ [S1].
   $$ \nabla f(\mathbf{v}) \approx \sum_i \mathbf{w}_i f(\mathbf{v}_i) $$
   where $\mathbf{w}_i$ are weight vectors derived from the derivative of the interpolation basis function [S1].

2. **Basis Function Derivation**: The weights are often derived from a derivative reconstruction filter $\rho$, obtained by convolving a continuous interpolation filter with a digital derivative filter [S1]. For example, in standard Cartesian grids, this results in central difference schemes [G].

3. **Support Limitation**: Only neighbors within the support of the basis function $\rho$ contribute to the gradient; voxels outside this support are assigned zero weights [S1].

4. **Uncertainty Propagation**: When the input scalar field is uncertain (modeled as random variables $X_i$), the output gradient is a trivariate random vector $\mathbf{Y} = (Y_x, Y_y, Y_z)^T$ [S1]. When data uncertainties are modeled as (scaled) uniform distributions, the distribution of each partial derivative is a box spline [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_gradient(values, positions, query_point, basis_filter):
    """
    Estimates gradient at query_point using linear combination of neighbors.
    values: list of scalar values f(v_i)
    positions: list of coordinates v_i
    query_point: coordinates v
    basis_filter: function returning weight vector w_i for each neighbor
    """
    grad = [0.0, 0.0, 0.0]
    for val, pos in zip(values, positions):
        w = basis_filter(pos, query_point)
        if w != [0.0, 0.0, 0.0]:
            grad[0] += w[0] * val
            grad[1] += w[1] * val
            grad[2] += w[2] * val
    return grad
```

## Subtopics

### [Interpolated SDF Gradient Calculation](12389-interpolated-sdf-gradient-calculation.md)
[Interpolated SDF Gradient Calculation](12389-interpolated-sdf-gradient-calculation.md) calculates the gradient of a Signed Distance Field (SDF) at a continuous position by interpolating gradients computed at the corners of a fixed $4 \times 4 \times 4$ voxel block. It differs from nearest-neighbor gradient lookup by providing smooth, continuous derivatives essential for stable ray marching and normal estimation, operating on a fixed local block size rather than a single voxel. It is chosen when high-quality normals are required for SDF-based rendering.

### [Gradient Estimation on BCC Grids](21755-gradient-estimation-on-bcc-grids.md)
[Gradient Estimation on BCC Grids](21755-gradient-estimation-on-bcc-grids.md) provides algorithms for approximating volume gradients on a Body-Centered Cubic (BCC) grid. It addresses the problem of computing accurate surface normals from discrete scalar field samples on non-Cartesian lattices. It is distinguished by its adaptation to BCC topology, evaluating specialized estimators against standard Cartesian central differences. It is chosen when the underlying data structure is a BCC lattice.

### [Regression Methods](23533-regression-methods.md)
[Regression Methods](23533-regression-methods.md) approximate the continuous gradient $\nabla f(\mathbf{v})$ by fitting a local polynomial model (typically a plane) to the scalar values of neighboring voxels. Unlike averaging methods, regression methods are chosen for their adaptability to low-quality, irregular, or adaptive meshes where uniform weighting fails.

### [Linear Gradient Reconstruction](23541-linear-gradient-reconstruction.md)
[Linear Gradient Reconstruction](23541-linear-gradient-reconstruction.md) estimates the gradient $\nabla f(\mathbf{x}_0)$ of a scalar field $f$ discretized on an unstructured mesh by enforcing a first-order Taylor expansion at a query point $\mathbf{x}_0$. It differs from higher-order methods by assuming linear elements, which remain the standard for hardware-accelerated rendering due to interactive rate requirements. Unlike averaging-based siblings, regression-based variants explicitly minimize the residual error of the linear approximation, providing superior estimates on irregular elements.

### Uncertain Gradient Field Interpolation
Reconstruction of the gradient field from an uncertain scalar field, resulting in a trivariate random vector $\mathbf{Y}$ representing the uncertainties of partial derivatives along $x, y,$ and $z$ [S1].
- **Step**: For voxels falling out of the support of the basis function $\rho$, assign zero weights. Only $M$ neighbors are involved in gradient estimation [S1].
- **Formula**: The uncertain gradient is obtained from linear combinations of random variables $X_i$ at neighboring voxels $\mathbf{v}_i$:
  $$ \begin{bmatrix} Y_x \\ Y_y \\ Y_z \end{bmatrix} = \sum_i \begin{bmatrix} \alpha_i \\ \beta_i \\ \gamma_i \end{bmatrix} X_i \quad \text{with weights} \quad \begin{bmatrix} \alpha_i \\ \beta_i \\ \gamma_i \end{bmatrix} = \rho(\mathbf{v} - \mathbf{v}_i) \quad (6) $$
  where $\rho: \mathbb{R}^3 \to \mathbb{R}^3$ is the basis function (derivative reconstruction filter) [S1]. When data uncertainties are modeled as (scaled) uniform distributions, the distribution of each partial derivative is a box spline. The joint distribution of $\mathbf{Y}$ is a trivariate box spline whose direction vectors are the weights $[\alpha_i, \beta_i, \gamma_i]^T$ [S1].
- **Parameter**: $\rho$ is the basis function determining the contribution of each neighboring random variable. The most common choice in volume rendering is the combination of linear interpolation and central difference [S1].

## Background
The gradient is mathematically defined as the first-order derivative of the scalar field $f(\mathbf{v})$ [S1]. The reconstruction of the gradient field at an arbitrary position in an uncertain scalar field results in a trivariate random vector where components denote uncertainties of partial derivatives [S1]. The basis function $\rho$ can be represented as a derivative reconstruction filter obtained by convolving a continuous interpolation filter with a digital derivative filter [S1]. In the context of volume rendering, this technique is used for local illumination techniques [S1].

## Sources
[S1] Direct Volume Rendering with Nonparametric Models of Uncertainty, https://doi.org/10.1109/tvcg.2020.3030394, fetched 2026-10-26

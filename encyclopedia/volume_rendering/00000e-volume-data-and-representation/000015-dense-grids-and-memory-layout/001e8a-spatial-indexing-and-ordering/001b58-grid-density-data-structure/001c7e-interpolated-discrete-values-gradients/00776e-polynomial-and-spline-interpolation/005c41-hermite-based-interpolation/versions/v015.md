# Hermite-based Interpolation


## Overview
Hermite-based interpolation constructs a continuous field by interpolating both function values and derivative information (gradients) stored at discrete grid points, ensuring $C^1$ continuity across element boundaries [G]. It differs from its siblings by explicitly utilizing gradient data to define the shape of the interpolant, allowing the exact normals of the reconstructed surface to be used as shading normals, which serves as a storage-efficient replacement for normal mapping [Hermite Interpolation of Scalar Fields](9450-hermite-interpolation-of-scalar-fields.md). Unlike [B-spline Field Interpolation](11066-b-spline-field-interpolation.md), which uses fixed basis functions, Hermite methods use data-dependent tangents to match local derivatives [G].

## Shared principles
This family builds on the coordinate mapping, support selection, and basis evaluation principles of [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md). All methods in this family map a continuous query point $\mathbf{p}$ to a discrete support set of control points and compute the interpolated value $u(\mathbf{p})$ using basis functions that incorporate derivative constraints [G].

1. **Hermite Data Storage:** Each control point $\mathbf{v}_i$ is associated with a value $f_i$ and a derivative vector $\mathbf{d}_i = \nabla f(\mathbf{v}_i)$ [G]. In 3D tensor-product constructions, this often requires storing mixed partial derivatives (e.g., $\partial_{xy} f$) to fully define the cubic patch [G].
2. **Basis Functions:** The interpolation uses basis functions $h_{ij}(t)$ that satisfy specific Hermite conditions at the interval endpoints $t=0$ and $t=1$ [G]:
    * $h_{00}(0) = 1, h_{00}(1) = 0, h'_{00}(0) = 0, h'_{00}(1) = 0$ [G]
    * $h_{10}(0) = 0, h_{10}(1) = 0, h'_{10}(0) = 1, h'_{10}(1) = 0$ [G]
    * $h_{01}(0) = 0, h_{01}(1) = 1, h'_{01}(0) = 0, h'_{01}(1) = 0$ [G]
    * $h_{11}(0) = 0, h_{11}(1) = 0, h'_{11}(0) = 0, h'_{11}(1) = 1$ [G]
    The standard cubic Hermite basis functions are:
    $$ h_{00}(t) = 2t^3 - 3t^2 + 1 $$
    $$ h_{10}(t) = t^3 - 2t^2 + t $$
    $$ h_{01}(t) = -2t^3 + 3t^2 $$
    $$ h_{11}(t) = t^3 - t^2 $$
3. **Tensor Product Construction:** For 3D fields, the 1D basis functions are combined via tensor products [G]. The value at local coordinates $(\alpha, \beta, \gamma)$ is computed by sequentially interpolating along each axis, using the appropriate derivative components (partial derivatives) at the corners [G].
4. **Gradient Consistency:** The interpolated gradient $\nabla u(\mathbf{p})$ is derived analytically from the basis functions, ensuring that the shading normals match the surface geometry exactly [G].

## Subtopics

### [Piecewise Quadratic Hermite Interpolation](4001-piecewise-quadratic-hermite-interpolation.md)
This method interpolates a normalized scalar field within a 1D interval using two piecewise quadratic Bézier curves to satisfy Hermite data (value and derivative) at both endpoints. It solves the incompatibility of single quadratic interpolation with four constraints (two values, two derivatives) by splitting the interval, providing a numerically stable and efficient alternative to cubic interpolation for root isolation in volume rendering. It is distinguished from [Hermite Interpolation of Scalar Fields](9450-hermite-interpolation-of-scalar-fields.md) by its specific piecewise quadratic construction and from [B-spline Field Interpolation](11066-b-spline-field-interpolation.md) by its local interval-based support rather than global basis functions.

### [Hermite Interpolation of Scalar Fields](9450-hermite-interpolation-of-scalar-fields.md)
Hermite Interpolation of Scalar Fields renders scalar-valued functions (such as height fields and signed distance fields) by storing partial derivatives alongside function values and using Hermite interpolation between samples to guarantee a globally $C^1$-continuous result. It differs from its siblings by explicitly utilizing gradient information to construct a cubic Hermite surface, allowing the exact normals of the reconstructed surface to be used as shading normals, which serves as a storage-efficient replacement for normal mapping.

### [B-spline Field Interpolation](11066-b-spline-field-interpolation.md)
B-spline Field Interpolation represents a continuous scalar or vector field (such as a heterogeneous refractive index or a deformation displacement field) as a weighted sum of cubic B-spline basis functions defined on a regular 3D grid of control points. It solves the problem of querying a smooth, continuously differentiable field from discrete samples while maintaining local support, ensuring that the value at any query point depends only on a fixed $4 \times 4 \times 4$ neighborhood of control points. Unlike [Tricubic Interpolation](14963-tricubic-interpolation.md), which interpolates directly between voxel values and may exhibit discontinuities in derivatives at boundaries, B-spline interpolation guarantees $C^2$ continuity across the entire domain [G]. It builds on [Hermite-based Interpolation](17109-hermite-based-interpolation.md) by using fixed basis functions rather than data-dependent tangents, simplifying the gradient computation to analytical derivatives of the basis polynomials.

### [Third Order Elimination (Scaling)](13712-third-order-elimination-scaling.md)
Third Order Elimination (Scaling) is a quadratic interpolation method derived from a cubic Hermite polynomial by scaling the input derivatives to force the third-order coefficient ($a_3$) to zero. It solves the problem of approximating a smooth field with a lower-degree polynomial that strictly interpolates function values and scaled derivatives.

### [Tricubic Interpolation](14963-tricubic-interpolation.md)
Tricubic interpolation is a higher-order method for estimating values in a 3D grid by employing cubic polynomials over a $4 \times 4 \times 4$ neighborhood of 64 points. It provides $C^1$ continuity and fourth-order accuracy $O(h^4)$, making it superior to trilinear interpolation for smooth underlying functions and gradient-sensitive tasks like volume rendering, albeit at a higher computational cost.

### Box Spline Interpolation
- **Definition:** A piecewise polynomial interpolation function with finite support, uniquely defined by a direction matrix, used for reconstructing continuous splines from discrete datasets [S1].
- **Step:** Construct the box-spline by taking consecutive directional convolutions along each column direction of the direction matrix $\Xi$ [S1]. For non-Cartesian lattices, apply a change-of-variables to the Cartesian lattice theory [S1].
- **Formula:** Recursive definition: $M_{\Xi \cup \{\mathbf{d}\}}(\mathbf{x}) = \int_0^1 M_\Xi(\mathbf{x} - t\mathbf{d}) dt, \mathbf{x} \in \mathbb{R}^n$ (Eq 6) [S1].
- **Comparison:** Provides higher quality and reasonable performance compared to trilinear or tricubic interpolations commonly used on mobile devices [S1].
- **Usage:** Mobile volume rendering, FCC datasets, GPU ray casting [S1].

### Polynomial Interpolation
- **Definition:** Interpolation using a polynomial blending function to ensure continuous derivatives, superior to linear interpolation [S2, unofficial].
- **Formula:** Cubic Hermite Equation for blending function $f(t)$: $f(t) = 3t^2 - 2t^3$ [S2, unofficial]. Quintic Hermite Equation for blending function $f(t)$: $f(t) = 6t^5 - 15t^4 + 10t^3$ [S2, unofficial].
- **Code:** Pseudocode for polynomial interpolation using a blending function $f(x)$ [S2, unofficial].

## Background
Hermite interpolation originates from the need to construct smooth curves and surfaces that pass through given points with specified tangents [G]. In the context of volume rendering and computer graphics, it has been widely adopted for implicit surface rendering and noise generation [G]. The cubic Hermite basis is a standard component of Perlin noise implementations, where it provides smoother transitions than linear interpolation [S2, unofficial]. The method is particularly valued in volume rendering for its ability to provide exact surface normals from the gradient data, enhancing shading quality without the overhead of explicit normal maps [G]. Box splines, a generalization of B-splines, were introduced by de Boor et al. as multivariate generalizations of uniform B-splines, offering efficient reconstruction on non-Cartesian lattices like Face-Centered Cubic (FCC) grids [S1].

## Sources
[S1] Real-Time Volume Rendering of FCC Datasets Using Box-Splines on the Mobile Platforms, https://hal.science/hal-05467237v1, fetched 2026-10-27
[S2] PDF Real-Time Volumetric Rendering of Fire in a Production System ..., https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)

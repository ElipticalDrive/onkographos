# Analytic Gradient Computation

Also called: Analytic Basis Gradients, Analytic Derivatives of Basis Reconstruction

## Overview
Analytic Gradient Computation computes the 3D gradient vector for local shading (BRDF) by deriving analytic derivatives of the basis reconstruction function, avoiding the additional samples or ray traversals required by finite difference methods [S1]. It sets itself apart from its parent method, [Gradient Computation via Finite Differences](1077-gradient-computation-via-finite-differences.md), by calculating the gradient using only the existing data values loaded for the original sample evaluation, providing superior quality to clamped central differences at a significantly lower computational cost [S1].

## How it works
**Inputs and Outputs:**
- Input: The scalar volume data values $C_v$ associated with the basis cells $C$ covering the current sample point $p$, the cell width $C_w$, and the cell center coordinates $C_p$ [S1].
- Output: The gradient vector $\nabla B(p) = [\frac{\partial B(p)}{\partial x}, \frac{\partial B(p)}{\partial y}, \frac{\partial B(p)}{\partial z}]$ [S1].

**Data Structures:**
The method operates on the basis reconstruction function $B(p)$, which is a weighted sum of basis functions $\hat{H}_C(p)$ and data values $C_v$:
$$ B(p) = \frac{\sum_C \hat{H}_C(p) C_v}{\sum_C \hat{H}_C(p)} $$
The basis function $\hat{H}_C(p)$ is separable, composed of 1D basis function components $\hat{h}$ [S1].

**Formulas:**
The gradient is computed as the first-order partial derivatives of $B(p)$ [S1]. For the x-component:
$$ \frac{\partial B(p)}{\partial x} = \frac{\sum_C \hat{H}_C(p) \sum_C \frac{\partial \hat{H}_C(p)}{\partial x} C_v - \sum_C \hat{H}_C(p) C_v \sum_C \frac{\partial \hat{H}_C(p)}{\partial x}}{(\sum_C \hat{H}_C(p))^2} $$
The derivative of the basis function component $\hat{H}_C(p)$ with respect to $x$ is:
$$ \frac{\partial \hat{H}(p)}{\partial x} = \hat{h}\left(\frac{|C_{py} - p_y|}{C_w}\right) \hat{h}\left(\frac{|C_{pz} - p_z|}{C_w}\right) \chi(x) \frac{1}{C_w} $$
where $\chi(t)$ is the sign function defined as:
$$ \chi(t) = \begin{cases} -1, & \text{if } C_{pt} - p_t \geq 0 \\ 1, & \text{otherwise} \end{cases} $$
The y and z components are computed analogously by permuting the coordinates and using the derivative of $\hat{h}$ with respect to the respective axis [S1].

**Steps:**
1. For each basis cell $C$ covering the sample point $p$, compute the basis function value $\hat{H}_C(p)$ and the data value $C_v$ [S1].
2. Compute the derivative of the basis function $\frac{\partial \hat{H}_C(p)}{\partial x}$ using the formula above, which reuses the $\hat{h}$ values already computed for $\hat{H}_C(p)$ and applies the sign function $\chi(x)$ and scaling factor $1/C_w$ [S1].
3. Accumulate the terms required for the quotient rule derivative of $B(p)$:
   - $S_H = \sum_C \hat{H}_C(p)$
   - $S_{HC} = \sum_C \hat{H}_C(p) C_v$
   - $S_{dH} = \sum_C \frac{\partial \hat{H}_C(p)}{\partial x}$
   - $S_{dHC} = \sum_C \frac{\partial \hat{H}_C(p)}{\partial x} C_v$
4. Compute $\frac{\partial B(p)}{\partial x}$ using the accumulated sums [S1].
5. Repeat steps 2-4 for y and z components [S1].

**Parameters:**
- $C_w$: Cell width. Typical value depends on the grid resolution and level of detail [S1].
- $\hat{h}$: The 1D basis function (e.g., linear, cubic) [S1].

**Edge Cases and Pitfalls:**
- Analytic gradients are not continuously differentiable, leading to shading artifacts at cell and level boundaries [S1]. This is because the basis reconstruction is continuous but not continuously differentiable [S1].
- The sign function $\chi(t)$ introduces discontinuities in the derivative at the cell boundaries where $C_{pt} - p_t = 0$ [S1].
- Central difference derivatives are continuous but expensive to compute, whereas analytic gradients provide superior quality to clamped central differences and are much faster to compute than both central difference variants [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_analytic_gradient(p, cells, C_w, basis_func, basis_deriv):
    """
    p: Point (x, y, z)
    cells: List of cells, each with attributes:
           - center: (Cx, Cy, Cz)
           - value: Cv
    C_w: Cell width
    basis_func: Function h(u) returning the basis function value
    basis_deriv: Function h'(u) returning the derivative of the basis function
    """
    sum_H = 0.0
    sum_HC = 0.0
    sum_dHx = 0.0
    sum_dHxCv = 0.0
    sum_dHy = 0.0
    sum_dHyCv = 0.0
    sum_dHz = 0.0
    sum_dHzCv = 0.0

    for cell in cells:
        Cx, Cy, Cz = cell.center
        Cv = cell.value

        # Compute basis function components
        # Note: The formula uses |C_py - p_y| / C_w [S1]
        dx = abs(Cx - p.x) / C_w
        dy = abs(Cy - p.y) / C_w
        dz = abs(Cz - p.z) / C_w

        h_x = basis_func(dx)
        h_y = basis_func(dy)
        h_z = basis_func(dz)

        H = h_x * h_y * h_z
        sum_H += H
        sum_HC += H * Cv

        # Compute derivatives
        # dH/dx = h_y * h_z * chi(x) * (1/C_w) [S1]
        # chi(t) = -1 if C_pt - p_t >= 0 else 1
        
        # Sign function for x
        if Cx - p.x >= 0:
            chi_x = -1
        else:
            chi_x = 1
        
        dH_dx = h_y * h_z * chi_x * (1.0 / C_w)
        sum_dHx += dH_dx
        sum_dHxCv += dH_dx * Cv

        # Sign function for y
        if Cy - p.y >= 0:
            chi_y = -1
        else:
            chi_y = 1
        
        dH_dy = h_x * h_z * chi_y * (1.0 / C_w)
        sum_dHy += dH_dy
        sum_dHyCv += dH_dy * Cv

        # Sign function for z
        if Cz - p.z >= 0:
            chi_z = -1
        else:
            chi_z = 1
        
        dH_dz = h_x * h_y * chi_z * (1.0 / C_w)
        sum_dHz += dH_dz
        sum_dHzCv += dH_dz * Cv

    # Compute gradient components using quotient rule [S1]
    # dB/dx = (sum_H * sum_dHxCv - sum_HC * sum_dHx) / (sum_H^2)
    if sum_H == 0:
        return (0.0, 0.0, 0.0)

    grad_x = (sum_H * sum_dHxCv - sum_HC * sum_dHx) / (sum_H * sum_H)
    grad_y = (sum_H * sum_dHyCv - sum_HC * sum_dHy) / (sum_H * sum_H)
    grad_z = (sum_H * sum_dHzCv - sum_HC * sum_dHz) / (sum_H * sum_H)

    return (grad_x, grad_y, grad_z)
```

## Subtopics

### [Analytic Gradient Computation via Box-Spline Derivatives](3199-analytic-gradient-computation-via-box-spline-derivatives.md)
This method computes the exact gradient vector for volume rendering shading by deriving analytic derivatives of the underlying box-spline basis function, avoiding the approximation errors and additional sampling costs of finite differences. It is distinguished from its parent method, [Analytic Gradient Computation](2167-analytic-gradient-computation.md), by specifically leveraging the symmetry and support properties of Face-Centered Cubic (FCC) box-splines to reuse existing texture fetches. Unlike [Analytic Gradient Computation for Triangle Distributions](5829-analytic-gradient-computation-for-triangle-distributions.md), which handles triangular supports, this method operates on the hexagonal/triangular lattice structure of FCC grids.

### [Analytic Gradient Computation for Triangle Distributions](5829-analytic-gradient-computation-for-triangle-distributions.md)
This method computes the exact Fourier Transform $\hat{u}_\mathcal{T}$ and its spatial gradients for a single triangle $\mathcal{T}$ defined by vertices $(\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3)$. It provides analytic derivatives of the basis reconstruction function, avoiding additional samples or ray traversals [G]. It differs from sibling methods like [Analytic Gradient Computation via Box-Spline Derivatives](3199-analytic-gradient-computation-via-box-spline-derivatives.md) by operating directly on mesh geometry rather than grid-based basis functions.

### [Isosurface Rendering with Analytic Gradient](14709-isosurface-rendering-with-analytic-gradient.md)
Isosurface Rendering with Analytic Gradient is a visualization mode that performs lighting calculations based on the data gradient, which is analytically evaluated in parallel to the data value. It solves the problem of inaccurate surface normals in isosurface rendering by avoiding the approximation errors inherent in central difference schemes, ensuring that the gradient corresponds exactly to the reconstructed density function. It sets itself apart from standard isosurface methods by computing normals via the derivative of the reconstruction filter rather than interpolating discrete sample gradients.

### [Analytical Refractive Index Gradient and Hessian for Acousto-Optic Modulation](23209-analytical-refractive-index-gradient-and-hessian-for-acousto.md)
This method computes the scalar refractive index gradient and Hessian analytically for in-situ acousto-optic spatial modulation, avoiding spline interpolation or finite differences by leveraging known analytical expressions for the refractive index profile. It is specifically designed for media where the refractive index follows a Bessel function profile in cylindrical coordinates.

### Congruent Gradient of Reconstructed Data
The volume gradient calculated as the gradient of the reconstructed continuous data field [S2, unofficial]. It is calculated by applying the reconstruction filter in two directions and the derivative of the reconstruction filter in the third direction [S2, unofficial]. The steps are: 1. Apply the reconstruction filter in two dimensions (e.g., y and z) [S2, unofficial]. 2. Use the derivative of the reconstruction filter to calculate the gradient in the third dimension (e.g., x) [S2, unofficial]. 3. For linear reconstruction, the x-gradient is the difference of two bi-linearly interpolated planes: $G_x = L_2(a_2,b_2,c_2,d_2,y,z) - L_2(a_1,b_1,c_1,d_1,y,z)$ [S2, unofficial]. If a reconstruction filter with a continuous derivative is not used, the congruent volume gradient will be discontinuous, leading to visible artefacts [S2, unofficial]. For linear interpolation, the gradient is piece-wise constant in the axis direction, making it discontinuous [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per sample point, as it uses only the existing data values loaded for the original sample evaluation [S1].
- Memory: Not given in the sources.

**Measured Performance:**
- Analytic gradients are much faster to compute than both central difference variants [S1].
- Central differences require 6 additional basis reconstruction samples and ray traversals [S1].

**Strengths and Limitations:**
- Strengths: Superior quality to clamped central differences, much faster than central differences, no additional memory accesses [S1].
- Limitations: Not continuously differentiable, leading to shading artifacts at cell and level boundaries [S1].

**When to Use:**
- Thus, they are used by default in our renderer [S1].

## Background
Analytic Gradient Computation was introduced in the context of ray tracing structured AMR data using ExaBricks [S1]. It was developed to provide a fast and accurate method for computing gradient vectors for local shading in volume rendering, avoiding the computational cost of central differencing [S1]. The method is particularly suitable for basis reconstruction methods where the gradient can be computed using just the existing data values [S1].

## Sources
[S1] PDF Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)

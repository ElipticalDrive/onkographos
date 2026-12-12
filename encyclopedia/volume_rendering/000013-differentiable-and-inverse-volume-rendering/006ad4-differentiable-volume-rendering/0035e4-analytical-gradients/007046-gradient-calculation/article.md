# Gradient Calculation

Also called: Scalar field gradient, spatial derivative of scalar field

## Overview
Gradient calculation computes the vector of partial derivatives of a scalar field, identifying the direction of the greatest rate of decrease of the field's value [S1, unofficial]. In volume rendering, it is primarily used for shading to determine surface normals and lighting interactions [S1, unofficial]. It operates directly on the raw data field to derive geometric properties for the forward rendering pass, distinct from differentiable rendering gradients that compute loss derivatives with respect to scene parameters [G].

## How it works
**Inputs and Outputs:**
- Input: A scalar field $f$ defined on a 3D grid or continuous domain, and a query point $\mathbf{p} = (x, y, z)$ [G].
- Output: The gradient vector $\nabla f(\mathbf{p}) = \left( \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z} \right)$ [S1, unofficial].

**Data Structures:**
- The scalar field is typically stored as a 3D array or a sparse voxel structure [G].
- For discrete grids, values $f(x_i, y_j, z_k)$ are stored at integer coordinates [G].
- For continuous evaluation, interpolation kernels (e.g., trilinear) are used to estimate $f$ at non-integer positions [G].

**Steps:**
1. **Evaluate Field Values:** Determine the scalar value $f(\mathbf{p})$ at the query point. If $\mathbf{p}$ is not on a grid node, interpolate surrounding values [G].
2. **Compute Partial Derivatives:** Calculate the rate of change along each axis. For discrete grids, use finite difference approximations (e.g., central differences) [G]. For continuous fields defined by basis functions, differentiate the basis functions analytically [G].
3. **Assemble Vector:** Combine the partial derivatives into the gradient vector $\nabla f$ [S1, unofficial].

**Formulas:**
The gradient is defined as:
$$ \nabla f = \left( \frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z} \right) $$
where $f$ is the scalar field [S1, unofficial].

**Parameters:**
- Grid spacing $h$: Determines the resolution of the finite difference approximation [G].
- Interpolation order: Higher orders reduce discretization error but increase computational cost [G].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** At the edges of the domain, central differences cannot be used. One-sided differences or extrapolation must be applied [G].
- **Noise:** Gradients are sensitive to high-frequency noise in the scalar field. Smoothing (e.g., Gaussian blur) is often applied before gradient calculation [G].
- **Zero Gradient:** In flat regions, the gradient magnitude is zero, which may cause shading artifacts if not handled (e.g., by using a default normal) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_gradient(field, point, grid_spacing):
    """
    Calculate the gradient of a scalar field at a given point using central differences.
    
    Args:
        field: 3D array representing the scalar field.
        point: Tuple (x, y, z) in grid coordinates.
        grid_spacing: Float, the distance between grid nodes.
        
    Returns:
        Tuple (dx, dy, dz) representing the gradient vector.
    """
    x, y, z = point
    
    # Helper to get field value with boundary clamping [G]
    def get_value(ix, iy, iz):
        ix = max(0, min(ix, field.shape[0] - 1))
        iy = max(0, min(iy, field.shape[1] - 1))
        iz = max(0, min(iz, field.shape[2] - 1))
        return field[ix, iy, iz]

    # Central differences for partial derivatives [G]
    dx = (get_value(x + 1, y, z) - get_value(x - 1, y, z)) / (2 * grid_spacing)
    dy = (get_value(x, y + 1, z) - get_value(x, y - 1, z)) / (2 * grid_spacing)
    dz = (get_value(x, y, z + 1) - get_value(x, y, z - 1)) / (2 * grid_spacing)
    
    return (dx, dy, dz)
```

## Subtopics

### Möbius Transformation of Gradients
Computes the gradient $g_w$ of a transformed distance field at $q_w = L(q)$ from a kernel-space gradient $g$ at $q$ using a Möbius transformation $L$ [S2]. It sets apart from standard spatial gradients by operating on quaternion-based kernel transformations, enabling world-space gradient extraction from kernel-space geometry [S2]. Choose it when rendering requires world-space normals derived from kernel-space distance fields [S2]. The simplified gradient formula is $g_w = (a - q_w c) g(cq + d)^{-1}$ [S2]. Normalization is required to obtain a unit-length pure quaternion [S2].

### Student's T Misfit and Gradient
Defines a robust misfit function and its gradient for phase-contrast imaging applications [S3, unofficial]. It sets apart from standard least-squares gradients by using a Student's t-distribution to reduce sensitivity to outliers in projection data [S3, unofficial]. Choose it when reconstructing volumes with heavy noise or artifacts in phase-contrast tomography [S3, unofficial]. The misfit is $c + 0.5 \cdot (\text{deg} + 1) \cdot \sum \log(1 + \frac{|\text{res}|^2}{\text{scl} \cdot \text{deg}})$ with $c = -N \cdot (\log\Gamma(\frac{\text{deg}+1}{2}) - \log\Gamma(\frac{\text{deg}}{2}) - 0.5 \log(\pi \cdot \text{scl} \cdot \text{deg}))$ [S3, unofficial]. The gradient is $\text{grad} = \text{scl} \cdot \frac{(\text{deg} + 1) \cdot \text{res}}{\text{scl} \cdot \text{deg} + |\text{res}|^2}$ [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point for analytical fields; $O(1)$ per grid point for finite differences on a regular grid [G].
- **Memory Complexity:** $O(1)$ additional memory per query if the field is accessed directly; $O(N)$ if precomputing gradients for the entire field [G].
- **Strengths:** Provides direct geometric information for shading [S1, unofficial].
- **Limitations:** Sensitive to high-frequency noise; requires careful handling of boundaries and interpolation [G].
- **When to use:** When shading from a scalar volume is required [S1, unofficial].
- **When not to use:** When differentiating the rendering loss with respect to scene parameters (use analytical gradients of the rendering integral instead) [G].

## Background
Gradient calculation originates from vector calculus and has been adapted for discrete grid data in computational physics and graphics [G]. In volume rendering, it is used to map velocity to color and density to opacity, aiding in the analysis of fluid flow patterns [S1, unofficial]. Visualization techniques sometimes combine direct volume rendering with surface extraction algorithms like Marching Cubes to highlight specific structures [S1, unofficial].

## Sources
[S1] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S2] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26
[S3] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)

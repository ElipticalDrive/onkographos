# Stress Analysis Visualization

Also called: Linear Elasticity Stress Visualization, Von Mises Stress Visualization

## Overview
Stress Analysis Visualization renders the internal mechanical state of a deformed object, typically within the context of linear elasticity isogeometric analysis, by mapping computed stress invariants to visual attributes [S1]. It solves the problem of making invisible internal forces (stress and strain) perceptible to an observer by calculating these fields on the fly from displacement data during volume rendering [S1]. Unlike sibling methods that visualize pre-computed scalar fields or vector directions directly, this method requires the simultaneous evaluation of tensor calculus operations (strain derivation and invariant calculation) at every sample point, distinguishing it from simpler scalarization techniques [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A displacement field $u: P \rightarrow \mathbb{R}^3$ defined over a parametric domain $P$, and the geometry parametrization $\phi$. In isogeometric analysis, these are often represented as cubic B-splines [S1].
*   **Output:** A rendered image where color and opacity are determined by the Von Mises stress scalar field derived from the local strain tensor [S1].

**Data Structures:**
*   **Displacement Field:** Defined by control points and basis functions (e.g., cubic B-splines). The source specifies a model with 15 volume blocks and 2484 control points for the TERRIFIC project example [S1].
*   **Strain Tensor:** A $3 \times 3$ symmetric matrix $\sigma$ stored or computed per sample point [S1].
*   **Stress Scalar:** A single floating-point value representing the Von Mises stress magnitude [S1].

**Steps:**
1.  **Sample Geometry and Displacement:** For each sample point $\mathbf{x}$ in the volume, evaluate the geometry parametrization $\phi(\mathbf{x})$ and the displacement field $u(\mathbf{x})$ [S1].
2.  **Compute Jacobians:** Calculate the Jacobian of the geometry parametrization, $J_\phi$, and the Jacobian of the displacement field, $J_u$ [S1].
3.  **Solve for Deformation Gradient Component:** Compute the term $J_u \circ \phi^{-1}$ by solving the linear system:
    $$ [J_\phi(\mathbf{p})]^T J_u \circ \phi^{-1}(\mathbf{g}) = [J_u(\mathbf{p})]^T $$
    where $\mathbf{p}$ is the parametric coordinate and $\mathbf{g}$ is the target vector [S1].
4.  **Calculate Strain Tensor:** Compute the linear strain tensor $\sigma$ using the symmetric part of the deformation gradient component:
    $$ \sigma = \frac{1}{2} \left( J_u \circ \phi^{-1} + (J_u \circ \phi^{-1})^T \right) $$
    This calculation is performed on the fly for each sample [S1].
5.  **Compute Von Mises Stress:** Calculate the scalar Von Mises stress $\rho$ from the components of the strain tensor $\sigma_{ij}$:
    $$ \rho = \sqrt{\frac{(\sigma_{11} - \sigma_{22})^2 + (\sigma_{22} - \sigma_{33})^2 + (\sigma_{33} - \sigma_{11})^2 + 6(\sigma_{12}^2 + \sigma_{23}^2 + \sigma_{31}^2)}{2}} $$
    Note: The source formula presents the squared term inside the square root context implicitly or explicitly depending on interpretation, but the text explicitly writes the expression for $\rho$ as the square root of the sum divided by 2 [S1].
6.  **Map to Visual Attributes:** Apply a transfer function to map $\rho$ to color and opacity. Common practice includes logarithmic scaling ($\log_{10}$) and a dark-red-to-yellow colormap to highlight high-stress regions [S2, S2, unofficial].
7.  **Volume Rendering:** Integrate the color and opacity along the ray using standard volume rendering techniques (e.g., ray marching) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_von_mises_stress_at_point(p, geometry_basis, displacement_basis):
    """
    Computes the Von Mises stress at parametric point p.
    geometry_basis: Function evaluating phi(p) and J_phi(p)
    displacement_basis: Function evaluating u(p) and J_u(p)
    """
    # 1. Evaluate Jacobians
    J_phi = geometry_basis.jacobian(p)
    J_u = displacement_basis.jacobian(p)
    
    # 2. Solve for J_u composed with phi inverse
    # System: [J_phi]^T * X = [J_u]^T
    # We need to solve for X, which corresponds to J_u o phi^-1
    # In 3D, this is a 3x3 linear system solve
    J_phi_T = transpose(J_phi)
    J_u_T = transpose(J_u)
    
    # Solve linear system J_phi_T * X = J_u_T for X
    # X is the matrix J_u o phi^-1
    X = solve_linear_system(J_phi_T, J_u_T)
    
    # 3. Compute Strain Tensor (Symmetric part)
    # sigma = 0.5 * (X + X^T)
    X_T = transpose(X)
    sigma = 0.5 * (X + X_T)
    
    # 4. Extract components
    s11 = sigma[0, 0]
    s22 = sigma[1, 1]
    s33 = sigma[2, 2]
    s12 = sigma[0, 1]
    s23 = sigma[1, 2]
    s31 = sigma[2, 0]
    
    # 5. Compute Von Mises Stress
    # rho = sqrt( ((s11-s22)^2 + (s22-s33)^2 + (s33-s11)^2 + 6*(s12^2 + s23^2 + s31^2)) / 2 )
    term1 = (s11 - s22)**2
    term2 = (s22 - s33)**2
    term3 = (s33 - s11)**2
    term4 = 6 * (s12**2 + s23**2 + s31**2)
    
    von_mises = sqrt((term1 + term2 + term3 + term4) / 2)
    
    return von_mises

def render_stress_volume(ray, geometry_basis, displacement_basis, colormap):
    """
    Renders the volume by integrating Von Mises stress.
    """
    color = [0.0, 0.0, 0.0]
    opacity = 0.0
    
    # Ray marching loop
    for t in range(ray.start, ray.end, step):
        p = ray.point_at(t)
        
        # Compute stress on the fly
        stress = compute_von_mises_stress_at_point(p, geometry_basis, displacement_basis)
        
        # Apply logarithmic scaling if desired (common in physiological stress viz)
        # Note: Handle log(0) or negative values appropriately
        if stress > 0:
            log_stress = log10(stress)
        else:
            log_stress = 0.0
            
        # Map to color and opacity
        c, o = colormap.map(log_stress)
        
        # Composite
        alpha = o * (1.0 - opacity)
        color = color + c * alpha
        opacity = opacity + alpha
        
        if opacity > 0.99:
            break
            
    return color
```

**Parameters:**
*   **Sample Distance:** Dictated by the volume render integral; second-order midpoint methods allow for larger sample distances while maintaining pixel accuracy ($\Delta E \le 5$) [S1].
*   **Colormap:** Dark-red-to-yellow is specified for physiological stress data [S2, S2, unofficial].
*   **Scaling:** Logarithmic scaling ($\log_{10}$) is used to enhance visibility of stress gradients [S2, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Degeneracies:** The method works well even with degeneracies along boundaries, as demonstrated in the TERRIFIC project model [S1].
*   **Mesh Inversion:** In tetrahedral mesh contexts, applying smoothing operations to the full volume can invert tetrahedra. Smoothing and filtering must be restricted to the rendered surface geometry to prevent topological failure [S2, S2, unofficial].
*   **Point vs. Cell Data:** Ensure the stress tensor is point-associated. Using cell-associated stress tensors can lead to incorrect averaging during nodal smoothing [S2, S2, unofficial].

## Subtopics

### [Anisotropic Deformation](23687-anisotropic-deformation.md)
An Anisotropic Deformation is a volume deformation technique that visualizes the directional information of a tensor field by deforming an entire volume using the tensor field as a force field acting on the object's normal vectors. It is capable of illustrating the compressing and shearing properties of the tensor field. Unlike Normal Vector Deformation, which emphasizes tensor information in one primary direction and requires a user-specified interrogation vector, Anisotropic Deformation allows the interrogation to vary over space and time, deforming the entire volume to represent tensor information in all directions. It provides an approximation of the tensor field's effect, specifically visualizing the symmetric portion of the tensor, as rigid rotation does not affect lengths.

### Stress Visualization and Smoothing Pipeline
This variant processes and visualizes physiological stress data on tetrahedral meshes by applying logarithmic scaling, colormap mapping, nodal smoothing, and surface filtering to prevent mesh inversion [S2, S2, unofficial]. The pipeline computes von Mises stress using the point-associated stress tensor (ensuring the result resides in `mesh.point_data`), applies $\log_{10}$ scaling, maps to a dark-red-to-yellow colormap, smooths nodal stress across mesh edges, and applies a median filter exclusively to the rendered surface positions [S2, S2, unofficial]. A critical implementation detail is deduplicating concatenated bidirectional edge pairs in `_cell_edges` before returning, ensuring that `_stress_at_points` averages each distinct directed neighbor exactly once during the nodal smoothing pass [S2, S2, unofficial]. Smoothing operations applied to the full tetrahedral volume can invert tetrahedra; restricting the median filter to the rendered surface geometry prevents this topological failure [S2, S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method is computationally intensive because stress and strain expressions are calculated on the fly for each sample of the scalar field [S1]. The performance depends heavily on the numerical integration method used for ray marching.
*   **Measured Performance:** In the TERRIFIC project example (15 volume blocks, 2484 control points), the second-order midpoint method and root-finding based methods were the fastest [S1]. For a resolution of $480 \times 480$, the second-order midpoint method (RK 2) achieved render times of 78 ms, compared to 354 ms for RK 1 and 108 ms for RK 4 [S1].
*   **Accuracy:** All methods can achieve pixel accuracy ($\Delta P \le 1$) and color difference $\Delta E \le 5$ relative to a reference image when using the largest uniform sample distance dictated by the volume render integral [S1].
*   **Strengths:** Provides physically meaningful visualization of internal stress states; works with complex geometries defined by isogeometric analysis (B-splines); handles boundary degeneracies [S1].
*   **Limitations:** High computational cost due to on-the-fly tensor calculations; requires careful handling of smoothing to avoid mesh inversion in tetrahedral contexts [S1][S2, S2, unofficial].
*   **When to Use:** When the goal is to visualize the magnitude of stress (Von Mises) in linear elasticity simulations, particularly in isogeometric analysis contexts [S1].
*   **When Not to Use:** When real-time performance is critical and on-the-fly tensor calculation is too slow; when the stress field is already pre-computed and stored as a scalar volume (simpler scalarization suffices).

## Background
Stress Analysis Visualization originates from the field of isogeometric analysis (IGA), where structural analysis is a key application area [S1]. External forces lead to a deformation of the object given in the form of a displacement field $u: P \rightarrow \mathbb{R}^3$, and the stress due to deformation is calculated from this field [S1]. The method was notably demonstrated in the TERRIFIC project, using cubic B-splines for both geometry and deformation [S1]. The specific pipeline involving logarithmic scaling and surface-only smoothing for tetrahedral meshes was developed in the context of physiological stress visualization (e.g., heart physics) within the MONAI-Physio project [S2, S2, unofficial].

## Sources
[S1] Interactive Isogeometric Volume Visualization with Pixel-Accurate Geometry, https://doi.org/10.1109/tvcg.2015.2430337, fetched 2026-10-28
[S2] ENH: Write UsdGeomTetMesh from tetrahedral grids; stress-colored tutorial 18, https://github.com/Project-MONAI/monai-physio/pull/152, fetched 2026-10-27 (unofficial)

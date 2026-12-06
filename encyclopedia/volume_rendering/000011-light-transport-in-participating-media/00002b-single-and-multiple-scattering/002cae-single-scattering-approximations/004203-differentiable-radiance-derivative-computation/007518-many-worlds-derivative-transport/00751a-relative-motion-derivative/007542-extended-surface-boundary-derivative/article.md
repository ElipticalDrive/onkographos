# Extended Surface Boundary Derivative

Also called: Extended boundary derivative, Extended form of surface boundary derivatives

## Overview
The Extended Surface Boundary Derivative computes the gradient of rendered radiance with respect to scene parameters by treating silhouette occlusion as a probabilistic surface existence rather than a hard geometric boundary [S1]. It solves the problem that conventional boundary derivatives are undefined or zero for non-silhouette intersections, allowing optimization of concave regions and general surface interactions [S1]. It differs from its sibling, [Extended Surface Derivatives](23191-extended-surface-derivatives.md), by specifically extending the boundary term (occlusion change) to arbitrary surface normals [S1]. It builds on [Relative Motion Derivative](23179-relative-motion-derivative.md) by providing the specific geometric formulation for the boundary component in the many-worlds transport equation [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   Scene parameters $\theta$ [S1].
*   Ray origin $\mathbf{x}_a$ and direction $\boldsymbol{\omega}$ [S1].
*   Interaction point $\mathbf{x}_b$ on a surface [S1].
*   Surface normal $\mathbf{N}_b$ at $\mathbf{x}_b$ [S1].
*   Occupancy value $\alpha(\mathbf{x}_b)$ and its derivative $\partial_\theta \alpha(\mathbf{x}_b)$ [S1].
*   Outgoing radiance $L_d(\mathbf{x}_b, -\boldsymbol{\omega})$ and visibility weight $W_o(\mathbf{x}_b, -\boldsymbol{\omega})$ [S1].

**Outputs:**
*   The boundary derivative contribution $\left[ \frac{\partial I}{\partial \theta} \right]_b$ to the total image gradient [S1].

### Data Structures
The method operates on vector quantities in 3D Euclidean space [G]. No specific sparse data structures are required for the derivative calculation itself, though the occupancy field $\alpha$ is typically stored in a grid or neural network [G].

### Steps
1.  **Define Extended Silhouette Direction:** Calculate the in-surface direction $\mathbf{t}_b$ along which the dot product $\boldsymbol{\omega} \cdot \mathbf{N}_b$ remains constant [S1]. This is the projection of the viewing direction onto the tangent plane, or specifically the direction orthogonal to the projection of the normal [G]. Mathematically, $\mathbf{t}_b$ is orthogonal to $\mathbf{N}_b$ and lies in the plane spanned by $\mathbf{N}_b$ and $\boldsymbol{\omega}$ [G]. $\mathbf{t}_b = \frac{\mathbf{N}_b \times (\boldsymbol{\omega} \times \mathbf{N}_b)}{\|\mathbf{N}_b \times (\boldsymbol{\omega} \times \mathbf{N}_b)\|}$ (assuming $\boldsymbol{\omega} \cdot \mathbf{N}_b \neq \pm 1$) [G]. If $\boldsymbol{\omega} \cdot \mathbf{N}_b = 0$ (true silhouette), $\mathbf{t}_b$ is the standard silhouette tangent [S1].
2.  **Define Viewing Direction Normal:** Calculate $\mathbf{n}_b$, the normal to the viewing direction in the context of the extended boundary [S1]. $\mathbf{n}_b$ is orthogonal to both $\boldsymbol{\omega}$ and $\mathbf{t}_b$ [S1]. $\mathbf{n}_b = \frac{\boldsymbol{\omega} \times \mathbf{t}_b}{\|\boldsymbol{\omega} \times \mathbf{t}_b\|}$ [G]. Note that in the extended case, $\mathbf{N}_b \neq \mathbf{n}_b$; they are equal only on the visibility silhouette where $\boldsymbol{\omega} \cdot \mathbf{N}_b = 0$ [S1].
3.  **Define Orthonormal Basis:** Construct a unit vector $\mathbf{m}_b$ in the surface plane such that $\{\mathbf{t}_b, \mathbf{N}_b, \mathbf{m}_b\}$ forms an orthonormal basis [S1]. $\mathbf{m}_b = \mathbf{N}_b \times \mathbf{t}_b$ [G]. Note that $\mathbf{m}_b$, $\mathbf{n}_b$, and $\mathbf{N}_b$ are co-planar because they are all orthogonal to $\mathbf{t}_b$ [S1].
4.  **Compute Local Motion:** Calculate the local motion $\mathbf{v}_\theta(\mathbf{x}_b)$, which quantifies the rate at which occlusion changes at the interaction point [S1]. $\mathbf{v}_\theta(\mathbf{x}_b) = \partial_\theta \alpha(\mathbf{x}_b)$ [S1]. This is defined in canonical space [S1].
5.  **Calculate Geometric Factors:** Compute the terms required for the simplified integral [S1]. The identity $\|\boldsymbol{\omega} \times \mathbf{t}_b\| \|\mathbf{n}_b \times \mathbf{m}_b\| = |\boldsymbol{\omega} \cdot \mathbf{m}_b|$ simplifies the derivation from the general many-worlds boundary integral [S1]. The simplified boundary derivative is given by $\left[ \frac{\partial I}{\partial \theta} \right]_b = \int_{\mathcal{R}^3} \int_{\mathcal{S}^2} W_o(\mathbf{x}_b, -\boldsymbol{\omega}) L_d(\mathbf{x}_b, -\boldsymbol{\omega}) \mathbf{v}_\theta(\mathbf{x}_b) d\boldsymbol{\omega} dV(\mathbf{x}_b)$ [S1]. In practice, for a single ray interaction, this collapses to a point evaluation proportional to $W_o L_d \mathbf{v}_\theta$ [G].

### Formulas
*   **Local Motion:**
    $$ \mathbf{v}_\theta(\mathbf{x}_b) := \partial_\theta \mathbf{x}_b \cdot \mathbf{N}_b = \partial_\theta \alpha(\mathbf{x}_b) \quad (17, 25) \text{ [S1]} $$
*   **Viewing Direction Normal:**
    $$ \mathbf{n}_b \perp \boldsymbol{\omega}, \quad \mathbf{n}_b \perp \mathbf{t}_b \quad \text{[S1]} $$
*   **Orthonormal Basis:**
    $$ \{\mathbf{t}_b, \mathbf{N}_b, \mathbf{m}_b\} \text{ is orthonormal} \quad \text{[S1]} $$
*   **Identity:**
    $$ \|\boldsymbol{\omega} \times \mathbf{t}_b\| \|\mathbf{n}_b \times \mathbf{m}_b\| = |\boldsymbol{\omega} \cdot \mathbf{m}_b| \quad (23) \text{ [S1]} $$
*   **Final Simplified Boundary Derivative:**
    $$ \left[ \frac{\partial I}{\partial \theta} \right]_b = \int_{\mathcal{R}^3} \int_{\mathcal{S}^2} W_o(\mathbf{x}_b, -\boldsymbol{\omega}) L_d(\mathbf{x}_b, -\boldsymbol{\omega}) \mathbf{v}_\theta(\mathbf{x}_b) d\boldsymbol{\omega} dV(\mathbf{x}_b) \quad (24) \text{ [S1]} $$

### Parameters
*   $\theta$: Scene parameters [S1].
*   $\alpha(\mathbf{x}_b)$: Occupancy value at $\mathbf{x}_b$ [S1].

### Edge Cases and Pitfalls
*   **Gradient Norm Bias:** Prior work using implicit fields defines motion in scene space with a Jacobian determinant $\partial_{\theta} \mathbf{p} \cdot \mathbf{N} = \frac{\partial_{\theta} \alpha(\mathbf{p})}{\|\nabla \alpha(\mathbf{p})\|}$ [S1]. This scaling factor biases the many-worlds derivative by erroneously considering neighboring occupancy values [S1].
*   **Infinite Gradient:** The term $\|\nabla \alpha\|$ can be infinitely large near the mean surface, causing instability if the prior formulation is used [S1].
*   **Zero Gradient:** During initialization, if all positions share the same occupancy value, $\|\nabla \alpha\|$ drops to zero, causing division by zero or vanishing gradients in the prior formulation [S1].
*   **Solution:** The Extended Surface Boundary Derivative avoids this by defining $\mathbf{v}_\theta(\mathbf{x}_b) = \partial_\theta \alpha(\mathbf{x}_b)$ directly in canonical space, optimizing the surface patch directly by modifying its occupancy value rather than locally deforming it [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z
    def cross(self, other):
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x
        )
    def length(self):
        return math.sqrt(self.dot(self))
    def normalize(self):
        l = self.length()
        if l < 1e-8:
            return Vec3(0, 0, 0)
        return Vec3(self.x / l, self.y / l, self.z / l)
    def scale(self, s):
        return Vec3(self.x * s, self.y * s, self.z * s)

def extended_surface_boundary_derivative(
    omega: Vec3,
    x_b: Vec3,
    N_b: Vec3,
    d_alpha_d_theta: float,
    W_o: float,
    L_d: float
) -> float:
    """
    Computes the extended surface boundary derivative contribution.
    
    Args:
        omega: Unit vector of viewing direction.
        x_b: Position of surface interaction.
        N_b: Normalized surface normal at x_b.
        d_alpha_d_theta: Gradient of occupancy value alpha w.r.t. scene parameters theta.
        W_o: Visibility weight W_o(x_b, -omega).
        L_d: Outgoing radiance L_d(x_b, -omega).
        
    Returns:
        The boundary derivative contribution [dI/dtheta]_b.
    """
    # Step 1: Compute extended silhouette direction t_b
    # t_b is the in-surface direction along which omega . N_b is constant.
    # It is orthogonal to N_b and lies in the plane of N_b and omega.
    # t_b = (N_b x (omega x N_b)) / ||N_b x (omega x N_b)||
    
    # Handle degenerate case where omega is parallel to N_b
    dot_omega_N = omega.dot(N_b)
    if abs(dot_omega_N) > 0.999999:
        # If ray is parallel to normal, any tangent is valid. 
        # Use a fixed arbitrary tangent orthogonal to N_b.
        if abs(N_b.x) < 0.9:
            arbitrary = Vec3(1, 0, 0)
        else:
            arbitrary = Vec3(0, 1, 0)
        t_b = N_b.cross(arbitrary).normalize()
    else:
        # Compute cross product N_b x (omega x N_b)
        # Using vector triple product identity: A x (B x C) = B(A.C) - C(A.B)
        # N_b x (omega x N_b) = omega(dot(N_b, N_b)) - N_b(dot(N_b, omega))
        # Since N_b is unit, dot(N_b, N_b) = 1
        temp = omega.scale(1.0).add(N_b.scale(-dot_omega_N))
        norm_temp = temp.length()
        if norm_temp < 1e-8:
            # Degenerate case: omega parallel to N_b
            if abs(N_b.x) < 0.9:
                arbitrary = Vec3(1, 0, 0)
            else:
                arbitrary = Vec3(0, 1, 0)
            t_b = N_b.cross(arbitrary).normalize()
        else:
            t_b = temp.scale(1.0 / norm_temp)

    # Step 2: Compute viewing direction normal n_b
    # n_b is orthogonal to omega and t_b
    # n_b = (omega x t_b) / ||omega x t_b||
    
    cross_omega_t = omega.cross(t_b)
    norm_cross = cross_omega_t.length()
    
    if norm_cross < 1e-8:
        # omega is parallel to t_b. This implies omega is in the tangent plane.
        # n_b is orthogonal to both.
        # Since omega is in tangent plane, N_b is orthogonal to omega.
        n_b = N_b
    else:
        n_b = cross_omega_t.scale(1.0 / norm_cross)

    # Step 3: Compute m_b
    # m_b = N_b x t_b
    m_b = N_b.cross(t_b)
    # m_b is already unit length if N_b and t_b are orthonormal

    # Step 4: Compute local motion v_theta
    # v_theta = d_alpha_d_theta
    v_theta = d_alpha_d_theta

    # Step 5: Compute final derivative
    # [dI/dtheta]_b = W_o * L_d * v_theta
    # Note: The integral form simplifies to this point evaluation for a single interaction.
    
    return W_o * L_d * v_theta
```

## Subtopics

### Extended Surface Derivatives
A sibling method that extends the shading derivative component. It differs by focusing on the radiance term rather than the boundary/occlusion term. Choose when shading gradients are the primary bottleneck. [Extended Surface Derivatives](23191-extended-surface-derivatives.md)

## Operating characteristics
*   **Time Complexity:** $O(1)$ per surface interaction for the derivative calculation, assuming the occupancy gradient $\partial_\theta \alpha$ is available [G].
*   **Memory Complexity:** $O(1)$ additional memory [G].
*   **Strengths:**
    *   Well-defined for any surface, not just visibility silhouettes [S1].
    *   Allows optimization of concave regions (inner valleys) that have zero shading derivative under uniform lighting [S1].
    *   Avoids bias from neighboring occupancy values by operating in canonical space [S1].
    *   Stable during initialization (no division by zero from $\|\nabla \alpha\|$) [S1].
*   **Limitations:**
    *   Requires computation of extended geometric basis vectors ($\mathbf{t}_b, \mathbf{n}_b, \mathbf{m}_b$) [G].
    *   Relies on the validity of the many-worlds transport formulation [S1].
*   **When to use:** When optimizing implicit surfaces or neural radiance fields where gradients are needed for non-silhouette points, or when standard boundary derivatives vanish [S1].
*   **When not to use:** When computational cost of basis vector calculation is prohibitive and only silhouette gradients are needed [G].

## Background
The Extended Surface Boundary Derivative was introduced in "Many-Worlds Inverse Rendering" [S1]. It addresses the limitation of conventional boundary derivatives which are restricted to visibility silhouettes [S1]. The method interprets silhouette occlusion as probabilistic surface existence, allowing the derivative to be extended to hypothetical surfaces with non-tangential ray intersections [S1]. It contrasts with prior work [Stam and Schmidt 2011] that uses an implicit field representation with a Jacobian determinant involving $\|\nabla \alpha\|$, which can cause bias and instability [S1].

## Sources
[S1] Many-Worlds Inverse Rendering, https://doi.org/10.1145/3767318, fetched 2026-10-26

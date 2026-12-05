# Anisotropic SPH Kernel

Also called: Anisotropic SPH

## Overview
The Anisotropic SPH Kernel extends the standard Smoothed Particle Hydrodynamics (SPH) formulation by replacing the spherical support domain with an ellipsoidal one, defined by an anisotropy matrix $H$ [S1]. This method is specifically designed for rendering fluid surfaces, where isotropic kernels often produce artifacts, whereas the simulation itself typically retains an isotropic formulation [S1]. It differs from the parent [SPH Kernel Implementation](16549-sph-kernel-implementation.md) by introducing directional dependence in the kernel footprint to better capture surface geometry [G].

## How it works
**Inputs and Outputs:** The method takes particle positions $x_i, x_j$, particle properties (mass $m_j$, density $\rho_j$, rest volume $V_i$), anisotropy matrices $H_i, H_j$, and kernel parameters as inputs [S1]. It outputs the kernel value $\hat{W}$, which contributes to density calculation or surface rendering [S1].

**Data Structures:** Each particle stores an anisotropy matrix $H$ (a $3 \times 3$ matrix) [S1]. In the isotropic case, $H = h \mathbf{I}$ (where $\mathbf{I}$ is the identity matrix) [S1]. For anisotropic cases, $H$ defines the ellipsoidal extent such that $h_x \neq h_y \neq h_z$ [S1]. Particle data contains position $x$, mass $m$, density $\rho$, and rest volume $V$ [S1].

**Formulas:**
1. Relative position: $x_{ij} = x_i - x_j$ [S1].
2. Normalized distance ($q$): For isotropic kernels, $q = \|x_{ij}\| / h$ [S1]. For anisotropic kernels, the argument to the base kernel is the transformed distance $\|H \cdot x_{ij}\|$ [S1].
3. Base kernel ($\hat{W}$): The rendering kernel uses a simplified cubic form:
   $$ \hat{W}(q) = (1 - q^2)^3_+ $$
   where $(\cdot)_+ = \max(\cdot, 0)$ [S1].
4. Normalization constant ($C_3$):
   $$ C_3 = \frac{64}{64\pi} $$
   [S1].
5. Anisotropic kernel evaluation:
   $$ W_{ij} = C_d \frac{1}{|H|} \hat{W}(\|H \cdot x_{ij}\|) $$
   where $|H|$ is the determinant of $H$ and $C_d$ is the dimensionality normalization factor [S1].
6. Symmetric formulation: When particles $i$ and $j$ have different anisotropy matrices, the symmetric kernel shape is:
   $$ \hat{W}(\|H \cdot x_{ij}\|) = \frac{1}{2} \left( \hat{W}(\|H_i \cdot x_{ij}\|) + \hat{W}(\|H_j \cdot x_{ij}\|) \right) $$
   [S1].

**Parameters:**
* $N_h = 50$ is the target number of neighbors for the cubic spline kernel [S1].
* The isotropic support radius is $h_i = \sqrt[3]{3 N_h V_i}$, where $V_i$ is the rest volume (e.g., $V_i = \frac{4}{3}\pi r^3$ for a particle of radius $r$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_anisotropic_sph_kernel(x_i, x_j, H_i, H_j, C3):
    """
    Evaluates the symmetric anisotropic SPH kernel for rendering.
    Args:
        x_i: Position of particle i (3D vector)
        x_j: Position of particle j (3D vector)
        H_i: Anisotropy matrix of particle i (3x3 matrix)
        H_j: Anisotropy matrix of particle j (3x3 matrix)
        C3: Normalization constant (64 / 64pi)
    Returns:
        Kernel value W_ij
    """
    x_ij = x_i - x_j
    q_sq_i = dot(H_i @ x_ij, H_i @ x_ij)
    q_sq_j = dot(H_j @ x_ij, H_j @ x_ij)
    w_hat_i = max(0.0, 1.0 - q_sq_i) ** 3
    w_hat_j = max(0.0, 1.0 - q_sq_j) ** 3
    w_hat_sym = 0.5 * (w_hat_i + w_hat_j)
    return C3 * w_hat_sym
```

**Edge Cases and Pitfalls:**
* Neighborhood Queries: The ellipsoidal support domain ($h_x \neq h_y \neq h_z$) requires non-cubic cells in spatial data structures, complicating neighbor search compared to isotropic spherical domains [S1].
* Precision: The term $(1 - q^2)$ can become negative due to floating-point errors when $q \approx 1$. The $(\cdot)_+$ operator must be applied to prevent invalid kernel values [S1].

## Subtopics

### Isotropic SPH
Standard SPH where the support radius $h$ is isotropic (equal in all directions), resulting in a spherical support domain [S1]. It is used for the simulation phase, whereas the anisotropic variant is reserved for rendering [S1]. The support radius is determined by $h_i = \sqrt[3]{3 N_h V_i}$, with $N_h = 50$ for the cubic spline kernel [S1]. It suffers from surface artifacts in rendering compared to the anisotropic version [S1].

## Operating characteristics
* Complexity: Neighbor search requires non-cubic cells to accommodate ellipsoidal support domains, introducing additional challenges for spatial queries compared to isotropic cubic cells [S1].
* Strengths: Adapts the kernel shape to the local fluid surface orientation, eliminating surface artifacts in rendering [S1].
* Limitations: Requires more complex spatial data structures to handle ellipsoidal search domains [S1]. Not used for the simulation dynamics in the cited work, limiting its use to post-processing/rendering [S1].

## Background
The anisotropic SPH formulation was introduced by Ohtsuka and Vlachos [OVSM98] to handle fluid surfaces [S1]. The symmetric formulation for different particle anisotropies is attributed to [HK89] [S1]. The specific rendering kernel $\hat{W}(q) = (1 - q^2)^3_+$ is cited from [YT13] [S1]. The method is presented within a framework utilizing multi-level memory structures for simulating and rendering SPH [S1].

## Sources
[S1] Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics, https://doi.org/10.1111/cgf.14090, fetched 2026-10-28

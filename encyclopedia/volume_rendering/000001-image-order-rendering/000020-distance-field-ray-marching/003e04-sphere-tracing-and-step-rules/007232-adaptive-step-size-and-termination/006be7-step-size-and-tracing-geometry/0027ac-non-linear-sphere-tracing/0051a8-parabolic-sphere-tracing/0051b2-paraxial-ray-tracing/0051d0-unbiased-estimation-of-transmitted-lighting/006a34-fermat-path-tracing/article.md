# Fermat-Path-Tracing

Also called: Fermat's Principle Path Tracing, Primary Path Calculation, Two-Point Tracing for Caustics

## Overview
Fermat-Path-Tracing (FPT) is a path-finding method that determines the trajectory of light between two points by minimizing the optical path length according to Fermat's principle [S2]. It distinguishes itself from sibling methods like Min-Path-Tracing (MPT) by specifically minimizing the energy functional associated with the path's geometric length, rather than a generalized cost function [S2]. This makes it suitable for simulating any number of diffractions or reflections in refractive environments [S2].

## How it works
**Inputs:** Start point $\mathbf{x}_0$, end point $\mathbf{y}$, medium properties (refractive index distribution), and boundary conditions defining the path domain $[0, \ell]$ [S1, unofficial].
**Outputs:** The primary path $\hat{\beta}_0(\ell')$ parameterized by arc length $\ell'$ [S1, unofficial].

**Data Structures:**
The path is represented as a unit vector field $\hat{\beta}(\ell')$ defined over the interval $[0, \ell]$ [S1, unofficial]. To facilitate minimization, the vector is decomposed into spherical coordinates $(\theta(\ell'), \phi(\ell'))$ [S1, unofficial].

**Steps:**
1.  **Formulate Energy Functional:** Define the energy functional $E$ to be minimized as the integral of the squared magnitude of the path derivative:
    $$ E = \int_0^\ell d\ell' \left| \frac{d\hat{\beta}(\ell')}{d\ell'} \right|^2 \quad (74) $$
    [S1, unofficial]

2.  **Coordinate Transformation:** Express the unit vector $\hat{\beta}_0(\ell')$ in spherical coordinates:
    $$ \hat{\beta}_0(\ell') = (\sin \theta(\ell') \cos \phi(\ell'), \sin \theta(\ell') \sin \phi(\ell'), \cos \theta(\ell')) \quad (75) $$
    [S1, unofficial]

3.  **Expand Functional:** Substitute the spherical representation into the energy functional [S1, unofficial]. Since $\hat{\beta}$ is a unit vector, the magnitude of the derivative simplifies to the sum of squared angular derivatives:
    $$ E = \int_0^\ell d\ell' \left\{ \left( \frac{d\theta(\ell')}{d\ell'} \right)^2 + \left( \frac{d\phi(\ell')}{d\ell'} \right)^2 \sin^2 \theta(\ell') \right\} \quad (76) $$
    [S1, unofficial]

4.  **Minimize:** Minimize the functional with respect to the independent components $\theta(\ell')$ and $\phi(\ell')$ simultaneously [S1, unofficial].

5.  **Apply Exact Solution:** The minimization yields the following exact solutions for the angles:
    $$ \cos \theta(\ell') = \sin \alpha \sin(D(\ell - \ell_0)) \quad (77) $$
    $$ \phi(\ell') = \phi_0 + \arctan \{ \cos \alpha \tan(D(\ell' - \ell_0)) \} + \arctan \{ \cos \alpha \tan(D\ell_0) \} \quad (78) $$
    [S1, unofficial]

6.  **Determine Constants:** Solve for the integration constants $\phi_0$, $D$, $\ell_0$, and $\alpha$ using the boundary conditions imposed by the start and end points [S1, unofficial].

**Parameters:**
*   $\phi_0, D, \ell_0, \alpha$: Integration constants determined by boundary conditions [S1, unofficial].
*   $\ell$: Total path length [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fermat_path_tracing(x0, y, medium):
    """
    Computes the primary path between x0 and y by minimizing the energy functional.
    Returns a function evaluating the path at arc length l_prime.
    """
    # The sources do not specify the explicit mapping from Cartesian endpoints
    # to the spherical integration constants [S1, unofficial]. [G]
    # This step involves solving the system of equations derived from (77) and (78)
    # at l_prime = 0 and l_prime = ell to find phi0, D, l0, alpha.
    phi0, D, l0, alpha, ell = 0.0, 1.0, 0.0, 0.0, 1.0  # Determined by boundary conditions [G]

    def get_path_point(l_prime):
        # Calculate theta using Eq (77)
        cos_theta = math.sin(alpha) * math.sin(D * (ell - l0))
        cos_theta = max(-1.0, min(1.0, cos_theta))
        theta = math.acos(cos_theta)

        # Calculate phi using Eq (78)
        term1 = math.tan(D * (l_prime - l0))
        term2 = math.tan(D * l0)
        atan_term1 = math.atan(term1)
        atan_term2 = math.atan(term2)
        phi = phi0 + atan_term1 + atan_term2

        # Convert spherical to Cartesian
        x = math.sin(theta) * math.cos(phi)
        y = math.sin(theta) * math.sin(phi)
        z = math.cos(theta)
        return (x, y, z)

    return get_path_point
```

## Subtopics

### [Min-Path-Tracing](23144-min-path-tracing.md)
Min-Path-Tracing (MPT) is a path-finding method that simulates any number and any type of interactions by minimizing a cost function. It is distinguished from its siblings, such as the Type-1 Direct Connection Algorithm, by its reliance on an iterative optimization approach where path validity is encoded in a loss function that evaluates to zero for valid paths.

### [Type-1 Direct Connection Algorithm](23214-type-1-direct-connection-algorithm.md)
The Type-1 Direct Connection Algorithm computes a refractive light path between a vertex $\mathbf{y}$ located on a medium boundary (defined by an implicit surface $g(\cdot)=0$) and a vertex $\mathbf{x}_0$ located inside the medium. It solves the boundary value problem by optimizing the initial velocity $\mathbf{v}_0$ of a ray propagated from $\mathbf{x}_0$ such that the ray intersects $\mathbf{y}$. It is distinguished from Type-2 connections by its use of the explicit geometric constraint of the medium boundary, which provides a better-behaved loss function and faster convergence rates for surface intersections.

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** The method provides an exact analytical solution for the primary path in homogeneous media, as it explicitly provides closed-form equations for the path angles [S1, unofficial].
*   **Strengths:** Capable of simulating any number of diffractions or reflections [S2]. Provides a precise geometric path for caustic estimation [S1, unofficial].
*   **Limitations:** The determination of integration constants from boundary conditions is not explicitly detailed [S1, unofficial]. The method relies on an iterative approach with a single discontinuity at the convergence check, which is approximated using a smoothing function [S2].

## Background
Fermat-Path-Tracing (FPT) is a designation used to indicate minimization according to Fermat's principle, as opposed to Min-Path-Tracing (MPT) which minimizes another cost function [S2]. The method is described in the context of volume rendering and caustic estimation, specifically for finding the primary path $\hat{\beta}_0$ [S1, unofficial]. The mathematical formulation for the primary path in spherical coordinates is derived in [S1, unofficial]. The term FPT is also used in the context of differentiable ray tracing for radio network optimization [S2].

## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S2] Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization, https://doi.org/10.23919/eucap60739.2024.10501570, fetched 2026-10-29

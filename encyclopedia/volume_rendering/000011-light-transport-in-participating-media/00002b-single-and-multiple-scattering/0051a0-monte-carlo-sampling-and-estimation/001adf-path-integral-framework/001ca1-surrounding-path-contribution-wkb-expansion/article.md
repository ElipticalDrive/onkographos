# Surrounding Path Contribution (WKB Expansion)
Also called: Gaussian Weighting of Paths, WKB Expansion

## Overview
Surrounding Path Contribution approximates the complete path integral in participating media by evaluating the contribution of paths surrounding the Most Probable Path (MPP) rather than sampling paths stochastically [S1]. It builds on the [Path Integral Framework](873-path-integral-framework.md) and differs from the [Null-Scattering Path Integral Framework](3070-null-scattering-path-integral-framework.md) by deterministically weighting nearby paths using a Gaussian distribution derived from a WKB expansion rather than relying on null-collision sampling [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The Most Probable Path (MPP) $\gamma_{\text{MPP}}$ for a single-sided boundary condition (starting at a specific point/direction, e.g., eye position, with no restrictions on the second end), the action function $A(\text{path})$, and a parameterization vector $\xi$ for nearby paths [S1].
*   **Output:** An approximation of the radiance contribution from the neighborhood of the MPP [S1].

**Data Structures:**
*   **MPP:** Defined by the boundary conditions and the path that minimizes the action $A$ [S1].
*   **Parameter Vector $\xi$:** A vector representing deviations from the MPP, where $\xi = 0$ corresponds exactly to the MPP [S1].

**Steps:**
1.  **Identify the MPP:** Determine the path $\gamma_{\text{MPP}}$ that minimizes the action $A$ for the given single-sided boundary condition [S1].
2.  **Parameterize Nearby Paths:** Define a family of paths surrounding the MPP using the parameter vector $\xi$, such that $\xi=0$ yields the MPP [S1].
3.  **Expand the Action:** Perform a Taylor series expansion of the action $A$ around the MPP ($\xi=0$) [S1]. Since the MPP represents a global minimum of the action, the first-order (linear) term is zero and omitted [S1].
4.  **Approximate the Propagator:** Substitute the quadratic expansion of the action into the path integral weight $\exp(-A)$ [S1]. This results in a Gaussian weighting function for the surrounding paths [S1].
5.  **Integrate:** Evaluate the integral over the re-parameterized path space to estimate properties such as radiation blurring [S1].

**Formulas:**
The Taylor expansion of the action $A$ with respect to a single parameter $\xi$ is:
$$ A(\xi) = A(0) + \frac{1}{2}\xi^2 \frac{\partial^2 A}{\partial \xi^2} + \dots $$
where $A(0)$ is the action of the MPP [S1].

The weight of a path is approximated as:
$$ \exp(-A(\text{path})) \sim \exp(-A(\text{MPP})) \exp\left(-\frac{1}{2}\xi^2 \frac{\partial^2 A}{\partial \xi^2}\right) $$
This expression has a Gaussian form, weighting nearby paths according to their "distance" from the MPP [S1].

For a vector parameter $\xi$, the propagator $G$ is approximated as:
$$ G \sim \exp(-A(\text{MPP})) \int_{\xi} \exp\left(-\frac{(\xi \nabla_{\xi})^2 A}{2}\right) d\xi $$
The first term is the MPP contribution, and the integral is over the re-parameterized path space [S1].

**Parameters:**
*   **Spatial Width:** The radiation blurring along the path is measured by the spatial width of the contributing paths [S1].
*   **Typical Values:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The formulation is particularly suited for single-sided boundary conditions where the path starts at a specific point/direction but has no restrictions on the second end [S1].
*   **Numerical Integration:** The source presents the integral in closed symbolic form but does not provide an analytical evaluation; numerical quadrature over the parameter space is required [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surrounding_path_contribution(action_mpp, hessian, xi_bounds, samples_per_dim):
    """
    Approximates the path integral using WKB expansion around the MPP.
    
    Args:
        action_mpp: float, action A(0) at the Most Probable Path
        hessian: list of lists, matrix of second derivatives d^2A/dxi^2 at xi=0
        xi_bounds: tuple (min_val, max_val), integration range for each xi dimension (assumes uniform bounds) [G]
        samples_per_dim: int, number of discrete steps for numerical integration
        
    Returns:
        float, approximate propagator contribution G
    """
    import math
    
    dim = len(hessian)
    step = (xi_bounds[1] - xi_bounds[0]) / samples_per_dim
    step_volume = step ** dim
    
    total_weight = 0.0
    
    # Generate all grid points for the parameter vector xi
    grid_points = [[]]
    for _ in range(dim):
        new_grid = []
        for point in grid_points:
            for i in range(samples_per_dim + 1):
                new_grid.append(point + [xi_bounds[0] + i * step])
        grid_points = new_grid
        
    for xi in grid_points:
        # Compute quadratic form: 0.5 * xi^T * H * xi
        quadratic = 0.0
        for i in range(dim):
            for j in range(dim):
                quadratic += xi[i] * hessian[i][j] * xi[j]
        quadratic *= 0.5
        
        # Evaluate Gaussian weight: exp(-quadratic)
        total_weight += math.exp(-quadratic)
        
    gaussian_integral = total_weight * step_volume
    return math.exp(-action_mpp) * gaussian_integral
```
*Note: The pseudocode implements numerical integration over a discretized parameter space, as the source does not provide a closed-form solution for the integral [G].*

## Subtopics

### [WKB-based Multiple Scattering Approximation](1490-wkb-based-multiple-scattering-approximation.md)
A deterministic method for computing multiply scattered radiance by approximating the path integral over all possible photon trajectories with contributions from paths surrounding the MPP. It is chosen when Monte Carlo methods are too expensive and diffusion approximations fail. It differs from diffusion by not assuming radiance distribution character, remaining valid for sparse/inhomogeneous media with smooth scattering coefficients and forward-peaked phase functions.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Strengths:** Deterministically weights nearby paths using a Gaussian distribution derived from a WKB expansion, avoiding stochastic sampling overhead [S1].
*   **Limitations:** Requires finding the MPP first; the integral must be evaluated numerically over the re-parameterized path space [S1].
*   **When to Use:** When simulating light transport with single-sided boundary conditions where deterministic path weighting is preferred over Monte Carlo sampling [S1].
*   **When Not to Use:** When the action function lacks a clear global minimum or when the parameterization of nearby paths is ill-defined [G].

## Background
The Surrounding Path Contribution method originates from the work of researchers in computer graphics, specifically detailed in the paper "Practical Rendering of Multiple Scattering Effects in Participating Media" [S1]. It is based on the WKB (Wentzel-Kramers-Brillouin) expansion of the path integral [S1]. The method is part of the broader [Path Integral Framework](873-path-integral-framework.md) for light transport simulation [S1].

## Sources
[S1] Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28

# Dimensionless Scattering Length Ray Marching

Also called: Ray Marching in Dimensionless Scattering Length

## Overview
Dimensionless scattering length ray marching is a ray integration strategy where the dimensionless scattering length $\ell$ serves as the independent variable, and the spatial pathlength $s$ is the dependent variable [S1, unofficial]. This inversion ensures robust convergence by isolating the spatial structure of the volume material into a single term, $L_{blur}$, while decoupling the rest of the integration from the complex spatial distribution of the medium [S1, unofficial]. It is chosen when standard spatial marching suffers from convergence issues in highly scattering media or when the phase function requires specific angular expansions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{x}$, primary direction $\hat{\mathbf{n}}$, scattering coefficient function $b(\mathbf{r})$, and the primary path history $\hat{\beta}_0(t)$ (or straight line approximation).
*   **Output:** A sequence of spatial positions $s$ and their corresponding dimensionless scattering lengths $\ell$, along with the evaluated radiance terms.

**Data Structures:**
*   **Marching Table:** A list of pairs $\{\ell, s\}$ representing computed states. The table is maintained in increasing order of $\ell$.

**Core Concept:**
The method relies on the quasi-monotonicity of the mapping $\ell(s)$: if $s_1 > s_2$, then $\ell_1 \geq \ell_2$, and if $\ell_1 > \ell_2$, then $s_1 > s_2$ [S1, unofficial]. This property allows the inversion required for marching, ensuring that a unique $s$ exists for any given $\ell$ [S1, unofficial].

**Algorithm Steps:**
1.  Initialize the marching table with the starting pair $\{0, 0\}$ [S1, unofficial].
2.  Identify the largest $\ell$ in the table, denoted $\ell_{curr}$, with corresponding spatial position $s_{curr}$ [S1, unofficial].
3.  Determine the next step size $\Delta \ell$ (a user-defined or adaptive increment) [S1, unofficial].
4.  Calculate the required spatial step $\Delta s$ such that the integral of the scattering coefficient over the new path segment equals $\Delta \ell$ [S1, unofficial].
    *   For the general case (curved primary path):
        $$ \Delta\ell = \int_{s_{curr}}^{s_{curr} + \Delta s} ds' \, b \left( \mathbf{x} - \int_0^{s'} dt \, \hat{\beta}_0(t) \right) $$
    *   For the straightline approximation:
        $$ \Delta\ell = \int_{s_{curr}}^{s_{curr} + \Delta s} ds' \, b(\mathbf{x} - \hat{\mathbf{n}} s') $$
5.  Solve for $\Delta s$ numerically (e.g., using Newton-Raphson or bisection) [S1, unofficial].
6.  Compute the new spatial position $s_{new} = s_{curr} + \Delta s$ and the new scattering length $\ell_{new} = \ell_{curr} + \Delta \ell$ [S1, unofficial].
7.  Push the pair $\{\ell_{new}, s_{new}\}$ into the marching table [S1, unofficial].
8.  Evaluate the appropriate integration terms (such as $L_{blur}$) at the new position [S1, unofficial].
9.  Repeat until the termination condition is met (e.g., $\ell$ exceeds a maximum value or the ray exits the volume) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dimensionless_scattering_length_march(ray_origin, ray_direction, scattering_coeff_func, max_scattering_length, delta_l_step):
    """
    Performs ray marching using dimensionless scattering length as the independent variable.
    
    Args:
        ray_origin: Initial 3D position x.
        ray_direction: Primary direction n_hat.
        scattering_coeff_func: Function b(r) returning scattering coefficient at position r.
        max_scattering_length: Termination threshold for l.
        delta_l_step: Fixed increment for l at each step.
        
    Returns:
        List of tuples (l, s, position) for each step.
    """
    # Initialize table with start state: l=0, s=0
    # Note: In the general case, the position depends on the integral of beta_0.
    # For simplicity, we assume the position calculation is handled by a helper.
    
    current_l = 0.0
    current_s = 0.0
    current_pos = ray_origin # Simplified; in general, pos = x - integral(beta_0)
    
    steps = []
    steps.append((current_l, current_s, current_pos))
    
    while current_l < max_scattering_length:
        # 1. Determine next l
        next_l = current_l + delta_l_step
        
        # 2. Calculate delta_s such that integral(b) over delta_s equals delta_l
        # We need to solve for delta_s in:
        # delta_l = integral_{s}^{s+delta_s} b(pos(t)) dt
        # Using a numerical solver (e.g., bisection)
        
        delta_s = find_delta_s(current_s, delta_l_step, scattering_coeff_func, current_pos, ray_direction)
        
        # 3. Update s and position
        current_s += delta_s
        # Update position based on path. 
        # General case: pos = x - integral_0^{s+delta_s} beta_0(t) dt
        # Straightline case: pos = x - n_hat * (s + delta_s)
        current_pos = update_position(ray_origin, ray_direction, current_s)
        
        # 4. Update l
        current_l = next_l
        
        # 5. Store step
        steps.append((current_l, current_s, current_pos))
        
    return steps

def find_delta_s(start_s, target_delta_l, b_func, start_pos, n_hat):
    """
    Finds delta_s such that the integral of b along the path from start_s to start_s+delta_s
    equals target_delta_l.
    """
    low = 0.0
    high = 1.0 # Initial guess, may need scaling
    tolerance = 1e-6
    
    # Simple bisection for demonstration
    for _ in range(100):
        mid_s = (low + high) / 2.0
        # Calculate integral from start_s to start_s + mid_s
        # This requires numerical integration (e.g., quadrature)
        integral_val = numerical_integral_b(start_s, start_s + mid_s, b_func, start_pos, n_hat)
        
        if abs(integral_val - target_delta_l) < tolerance:
            return mid_s
        
        if integral_val < target_delta_l:
            low = mid_s
        else:
            high = mid_s
            
    return (low + high) / 2.0

def numerical_integral_b(start_s, end_s, b_func, start_pos, n_hat):
    """
    Approximates the integral of b along the ray segment.
    Uses simple midpoint rule for brevity.
    """
    num_samples = 10
    ds = (end_s - start_s) / num_samples
    total = 0.0
    for i in range(num_samples):
        s_mid = start_s + (i + 0.5) * ds
        pos = update_position(start_pos, n_hat, s_mid) # Helper to get position at s_mid
        total += b_func(pos) * ds
    return total

def update_position(origin, direction, s):
    """
    Returns position at pathlength s.
    Assumes straight line for this implementation detail.
    """
    return origin - direction * s
```

**Parameters:**
*   $\Delta \ell$: Step size in dimensionless scattering length. Typical values depend on the desired accuracy and the scale of $\omega_0$ [S1, unofficial].
*   $b(\mathbf{r})$: Scattering coefficient.

**Edge Cases and Pitfalls:**
*   **Quasi-monotonicity:** The method relies on $\ell(s)$ being quasi-monotonic. If the scattering coefficient $b$ becomes negative or highly oscillatory in a way that violates this, the inversion may fail [S1, unofficial].
*   **Precision:** Numerical integration of $b$ and solving for $\Delta s$ require care to avoid accumulation errors [S1, unofficial].
*   **Boundary Conditions:** The method assumes the ray remains within the volume or that $b$ is zero outside. Termination must handle exit from the volume [S1, unofficial].

## Subtopics

### Straightline Path Approximation
An approximation that replaces the primary path $\mathbf{x} - \int_0^{s'} dt \hat{\beta}_0(t)$ with a straight line $\mathbf{x} - \hat{\mathbf{n}} s'$ [S1, unofficial]. This is valid when the deviation of the primary path from a straight line is smaller than the blur scale [S1, unofficial]. It simplifies the integration and the step size calculation to $\Delta\ell = \int_s^{s+\Delta s} ds' b(\mathbf{x} - \hat{\mathbf{n}} s')$ [S1, unofficial]. The radiance equation becomes:
$$ L_{2+}(\mathbf{x}, \hat{\mathbf{n}}) = \int_0^\infty d\ell \exp\{-\ell/\omega_0\} (e^\ell - 1) \times \sum_{j=0}^\infty \exp\left\{-\frac{\mu_\ell}{2} j(j+1)\right\} \sum_{m=-j}^j Y_{jm}(\hat{\mathbf{n}}) \times \int d\Omega_0 Y_{jm}^*(\hat{\mathbf{n}}_0) \int d\Omega' P(\hat{\mathbf{n}}_0, \hat{\mathbf{n}}') L_{blur}(s, \mathbf{x} - \hat{\mathbf{n}} s, \hat{\mathbf{n}}') $$
[S1, unofficial]. The phase function is expanded as $P(\hat{\mathbf{n}}, \hat{\mathbf{n}}') = \sum_{j=0}^\infty \sum_{m=-j}^j P_{jm} Y_{jm}(\hat{\mathbf{n}}) Y_{jm}^*(\hat{\mathbf{n}}')$ [S1, unofficial], reducing solid angle integrations to $P_{jm} L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}})$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the cost of evaluating $b(\mathbf{r})$ and solving for $\Delta s$ at each step. The number of steps is proportional to the total scattering length divided by $\Delta \ell$ [S1, unofficial].
*   **Memory Complexity:** Linear in the number of steps for storing the marching table [S1, unofficial].
*   **Strengths:** Robust convergence in highly scattering media; decouples spatial structure from the integration kernel [S1, unofficial].
*   **Limitations:** Requires numerical inversion for $\Delta s$; may be slower than fixed spatial steps if $b$ is expensive to evaluate [S1, unofficial].
*   **When to Use:** When standard ray marching fails to converge or when the phase function requires angular expansions that benefit from the decoupling [S1, unofficial].
*   **When Not to Use:** For simple, non-scattering or weakly scattering media where spatial marching is sufficient and faster [S1, unofficial].

## Background
Originated in the context of global illumination solutions for the radiative transfer equation, specifically for handling multiple scattering [S1, unofficial]. The method was developed to address the complexity of integrating the radiance equation in participating media by switching the independent variable from spatial distance to dimensionless scattering length [S1, unofficial]. It is used in advanced volume rendering techniques that aim for physically accurate multiple scattering effects [S1, unofficial].

## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)

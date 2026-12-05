# Conjugate Gradient with Constraints

Also called: Constrained Conjugate Gradient, Constrained Conjugate Gradient (CCG) Tomography Reconstruction, LCONE-CCG, MCONE-CCG

## Overview
Conjugate Gradient with Constraints (CCG) is an iterative tomographic reconstruction algorithm that minimizes a least-squares cost function by comparing measured projections with simulated projections, using a conjugate gradient solver to update the object estimate [S1, unofficial]. It is distinguished from standard Conjugate Gradient (CG) by its ability to enforce user-specified constraints during the extremization process, ensuring that the solution remains within physically or logically defined bounds [S1, unofficial]. Unlike filtered back projection, CCG handles complex, non-linear absorption models and multi-material scenarios, though at the cost of significantly higher memory usage [S1, unofficial].

## How it works
CCG operates by iteratively refining an estimate of the object's voxel values ($\tilde{x}$) to minimize the difference between measured projection data ($y$) and simulated projections ($\tilde{y}$) generated from the current estimate. The method relies on forward and back-projections of geometric matrices to compute gradients and search directions.

### Inputs and Outputs
*   **Inputs:**
    *   Measured projection data $y$.
    *   Geometry matrix $A$ (mapping object voxels to detector rays).
    *   Material properties: number of materials $l$, number of energy groups $j$.
    *   Physical parameters: source spectrum $S_j$, attenuation coefficients $\mu_{ij}$, scatter/background offsets $\zeta_{ij}$, and weighting factors $B'_{ij}$.
    *   Constraints: User-specified bounds or conditions for the extremization [S1, unofficial].
*   **Outputs:**
    *   Reconstructed object estimate $\tilde{x}$ (voxel values).
    *   For multi-material/multi-energy cases, $l \times j$ images must be stored and updated during iteration [S1, unofficial].

### Data Structures
The algorithm maintains several vectors and matrices for each iteration $t$:
*   $\tilde{x}^o$: Current estimate of the object (vector of voxel values).
*   $r^t$: Residual vector at iteration $t$.
*   $g^t$: Gradient vector at iteration $t$.
*   $d^t$: Search direction vector at iteration $t$.
*   $A$: Geometry projection matrix.
*   $A^T$: Back-projection operator (transpose of $A$) [S1, unofficial].

### Formulas and Definitions
The algorithm supports two primary models: Linear (LCONE-CCG) and Non-linear (MCONE-CCG).

**1. Projection Signal and Geometry Model**
*   **Linear Model:**
    *   Linear projection signal: $y^* = \ln(I/I_o)$ [S1, unofficial].
    *   Geometry model: $w^o = A\tilde{x}^o$ [S1, unofficial].
    *   Linear absorption model: $\tilde{y}_i^o = w_i^o$ [S1, unofficial].
*   **Non-linear Model:**
    *   Geometry model: $w^o = A\tilde{x}^o$ [S1, unofficial].
    *   Non-linear absorption model:
        $$ \tilde{y}_i^o = \sum_j B'_{ij} S_j \left( \exp \left\{ -\sum_j \mu_{ij} w_i^{oi} \right\} - \zeta_{ij} \right) $$
        where $i$ indexes rays and $j$ indexes energy groups/materials [S1, unofficial].

**2. Residual and Cost Function**
*   **Residual:**
    *   Linear interim residual: $r_i^o = \Delta y_i^o$ [S1, unofficial].
    *   Non-linear interim residual:
        $$ [r_m^o] = \Delta y_i^o \sum_j B'_{ij} S_j \mu_{mj} \exp \left\{ -\sum_j \mu_{ij} w_i^{oi} \right\} $$
    *   General residual definition: $\Delta y_i^o = y_i - \tilde{y}_i^o$ [S1, unofficial].
*   **Cost Function:**
    $$ fn^o = \frac{1}{2} \sum_i (\Delta y_i^o)^2 $$
    The algorithm minimizes this least-squares cost function [S1, unofficial].

**3. Gradient and Directional Derivatives**
*   **Approximate Gradient:**
    $$ g^t = -A^T r^t $$
    This requires a back-projection operation [S1, unofficial].
*   **Directional Derivative:**
    $$ dd^t = g^t \cdot d^t $$
*   **Second Directional Derivative:**
    *   Linear case: $dd^2 = v^T v$ [S1, unofficial].
    *   Non-linear case: The sources indicate a "full Hessian-like" calculation is required for MCONE-CCG, but do not provide the explicit closed-form formula for the non-linear second derivative, only the interim residual $[r_m^o]$ which feeds into the gradient update [S1, unofficial].

### Algorithm Steps
The following pseudocode outlines the iterative process. Note that forward/back-projections are delegated to a simulation engine (e.g., HADES) [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def CCG_Reconstruction(measured_projections y, geometry_matrix A, 
                       params, constraints):
    """
    Iterative tomographic reconstruction using Conjugate Gradient with Constraints.
    
    Args:
        y: Measured projection data.
        A: Geometry projection matrix.
        params: Dictionary containing l, j, S, mu, zeta, B_prime.
        constraints: User-defined constraints for extremization.
        
    Returns:
        x: Reconstructed object estimate.
    """
    # Initialization
    l = params['l'] # Number of materials
    j = params['j'] # Number of energy groups
    
    # Initialize object estimate x. 
    # In multi-material cases, x is a tensor of shape (l, j, num_voxels).
    # [G] Standard initialization is often zero or uniform density.
    x = initialize_object_estimate(l, j, num_voxels)
    
    # Initial residual and gradient
    # Compute simulated projections y_tilde from x
    y_tilde = compute_projections(x, A, params)
    
    # Compute residual Delta_y
    Delta_y = y - y_tilde
    
    # Compute initial interim residual r^0
    # For linear: r = Delta_y
    # For non-linear: r_m = Delta_y_i * sum_j(B'_ij * S_j * mu_mj * exp(...))
    r = compute_interim_residual(Delta_y, x, A, params)
    
    # Compute initial gradient g^0 = -A^T * r
    g = -back_project(r, A)
    
    # Initial search direction d^0 = g^0
    d = g.copy()
    
    # Precompute directional derivative for linear case or initial step
    # dd = g . d
    dd = dot_product(g, d)
    
    # Iteration loop
    for t in range(max_iterations):
        # Check convergence
        if norm(Delta_y) < tolerance:
            break
            
        # Determine step size alpha
        # alpha = - (g . d) / (d . H . d) 
        # In linear case, H is approximated such that d . H . d = v . v 
        # where v = A * d (or similar second derivative term).
        # [G] The source gives dd^2 = v^T v for linear. 
        # For non-linear, the second derivative is more complex.
        # Assuming a generic step size calculation based on directional derivative:
        
        # Compute search direction update vector v = A * d (for linear 2nd deriv)
        # [G] In standard CG, v is often the result of applying the Hessian to d.
        # Here, the source links dd^2 to v^T v.
        v = forward_project(d, A)
        
        if model_is_linear:
            dd2 = dot_product(v, v)
        else:
            # Non-linear second directional derivative calculation
            # [S1, unofficial] Explicit formula not provided, described as "Hessian-like"
            # [G] Implement using finite differences or analytical Hessian if available.
            dd2 = compute_nonlinear_second_derivative(d, x, A, params)
            
        # Avoid division by zero
        if dd2 == 0:
            break
            
        alpha = -dd / dd2
        
        # Update object estimate
        x_new = x + alpha * d
        
        # Apply constraints to x_new
        x = apply_constraints(x_new, constraints)
        
        # Update residual and gradient for next iteration
        # Recompute simulated projections from new x
        y_tilde_new = compute_projections(x, A, params)
        Delta_y_new = y - y_tilde_new
        
        # Compute new interim residual r_new
        r_new = compute_interim_residual(Delta_y_new, x, A, params)
        
        # Compute new gradient g_new = -A^T * r_new
        g_new = -back_project(r_new, A)
        
        # Compute new directional derivative dd_new = g_new . d
        dd_new = dot_product(g_new, d)
        
        # Compute beta for conjugate direction update
        # Standard CG formula: beta = (g_new . g_new) / (g . g) 
        # Or Polak-Ribiere, etc. Source does not specify beta formula.
        # [G] Using Fletcher-Reeves as a standard default for CG.
        beta = dot_product(g_new, g_new) / dot_product(g, g)
        
        # Update search direction
        d = g_new + beta * d
        
        # Update gradient and directional derivative for next loop
        g = g_new
        dd = dd_new
        
    return x

def compute_projections(x, A, params):
    """
    Simulates projections using the geometry matrix and absorption model.
    Delegates to external engine (e.g., HADES) for complex physics.
    """
    # Linear case: y = A * x
    # Non-linear case: y = sum_j B'_ij S_j (exp(-sum mu_ij w_i^oi) - zeta_ij)
    # [G] This function encapsulates the physics model defined in the formulas.
    if params['model'] == 'linear':
        return A @ x
    else:
        # Non-linear simulation
        # Requires access to material/energy specific parameters
        return simulate_nonlinear_projections(x, A, params)

def compute_interim_residual(Delta_y, x, A, params):
    """
    Computes the interim residual r used for gradient calculation.
    """
    if params['model'] == 'linear':
        return Delta_y
    else:
        # Non-linear interim residual:
        # [r_m] = Delta_y_i * sum_j(B'_ij * S_j * mu_mj * exp(-sum mu_ij w_i^oi))
        # Note: w_i^oi = (A*x)_i
        w = A @ x
        r = zeros_like(Delta_y)
        for i in range(num_rays):
            sum_term = 0
            for j in range(params['j']):
                # exp(-sum_j mu_ij w_i^oi) -- Note: source uses sum_j inside exp
                # but w_i^oi is already the sum over materials/voxels for ray i.
                # The formula in source: exp{ - sum_j mu_ij w_i^{oi} }
                # This implies w_i^{oi} might be per-material or the sum is over materials.
                # Given w = A*x, w_i is total attenuation. 
                # [G] Interpretation: The inner sum is over materials k for the exponential argument.
                # mu_ij is attenuation for ray i, energy/material j.
                # w_i^{oi} is likely the contribution of material j to ray i.
                # Let's assume w is decomposed or mu_ij is applied to specific components.
                # Source formula: exp{ - sum_j mu_ij w_i^{oi} }
                # If w_i^{oi} is the total path length weighted by density, 
                # and mu_ij is energy dependent, the summation index j in the exponent 
                # likely refers to energy groups or materials contributing to that ray.
                
                # Simplified implementation based on source text:
                term = params['B_prime'][i][j] * params['S'][j] * params['mu'][i][j] * \
                       exp(-sum(params['mu'][i][k] * get_material_contribution(x, k, i) for k in range(params['l'])))
                sum_term += term
            r[i] = Delta_y[i] * sum_term
        return r
```

### Parameters and Typical Values
*   **$l$**: Number of materials in the object.
*   **$j$**: Number of energy groups.
*   **$A$**: Geometry projection matrix.
*   **$\mu_{ij}$**: Energy-dependent attenuation coefficient.
*   **$\zeta_{ij}$**: Scatter or background offset term.
*   **Experimental Setup 1**: 180 views (0-360°), 300 horizontal rays, 1 vertical ray, source-to-object 5.792 m, source-to-detector 6.090 m, pixel size 0.5 mm, voxel size $(0.475 \text{ mm})^2$ [S1, unofficial].
*   **Experimental Setup 2**: 600 views (0-360°), 840 horizontal rays, 1 vertical ray, source-to-object 5.492 m, source-to-detector 6 m, pixel size 0.127 mm, voxel size $(0.116247 \text{ mm})^2$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Memory Usage:** The requirement to store $l \times j$ images during iteration leads to significantly higher memory requirements compared to traditional algorithms like filtered back projection [S1, unofficial]. This is exacerbated when tomography requires images at multiple angles [S1, unofficial].
*   **Non-linear Complexity:** The non-linear variant (MCONE-CCG) requires spectrally dependent mass absorption coefficients and scatter offsets, increasing computational complexity [S1, unofficial].
*   **Implementation Separation:** CCG and the projection simulator (e.g., HADES) often operate as separate processes communicating via files, which can introduce I/O bottlenecks [S1, unofficial].

## Subtopics

### LCONE-CCG (Linear Constrained Conjugate Gradient)
Uses a simplified linear absorption model ($\tilde{y}_i^o = w_i^o$) and a trivial second directional derivative ($dd^2 = v^T v$). Choose this for single-material or weakly attenuating objects where non-linear effects are negligible. [Link](19997-conjugate-gradient-cg.md)

### MCONE-CCG (Multi-material Constrained Conjugate Gradient)
Models polychromatic attenuation with exponential decay, scatter offsets, and a full Hessian-like second directional derivative. Choose this for multi-material objects or when high accuracy in energy-dependent attenuation is required. [Link](19997-conjugate-gradient-cg.md)

## Operating characteristics
*   **Time Complexity:** Iterative method; convergence speed depends on the condition number of the system. Each iteration requires forward and back-projections, which are $O(N \log N)$ or $O(N)$ depending on the geometry implementation, where $N$ is the number of voxels/rays.
*   **Memory Complexity:** $O(l \times j \times N)$, where $l$ is materials, $j$ is energy groups, and $N$ is voxels. This is significantly higher than FBPT's $O(N)$ [S1, unofficial].
*   **Strengths:** Handles complex, non-linear physics models; enforces constraints; suitable for large-dimensional spaces [S1, unofficial].
*   **Limitations:** High memory consumption; requires separate process communication for projection simulation (if using HADES); slower than analytical methods for simple linear cases [S1, unofficial].
*   **When to Use:** Multi-material tomography, non-linear attenuation scenarios, or when physical constraints must be strictly enforced.
*   **When Not to Use:** Single-material, linear attenuation cases where speed is critical and memory is limited; use LCONE-CCG or FBPT instead.

## Background
CCG was developed by Goodman et al. and has been used successfully in image deconvolution and passive computed tomography [S1, unofficial]. It is designed to search for extrema in high-dimensional spaces using conjugate gradients while respecting user-specified constraints [S1, unofficial]. The algorithm was integrated with the HADES radiographic simulation code, requiring HADES to perform back-projections in addition to its standard forward-projection capabilities [S1, unofficial].

## Sources
[S1] Concluding Report: Quantitative Tomography Simulations and Reconstruction Algorithms, https://digital.library.unt.edu/ark:/67531/metadc1402437/?q=tomographic reconstruction, fetched 2026-10-28 (unofficial)

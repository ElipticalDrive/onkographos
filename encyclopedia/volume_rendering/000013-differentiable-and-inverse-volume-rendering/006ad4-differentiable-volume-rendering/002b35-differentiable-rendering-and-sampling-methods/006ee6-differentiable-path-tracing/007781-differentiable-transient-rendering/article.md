# Differentiable Transient Rendering

Also called: Differential Transient Path Integral, Generalized transport theorem for transient rendering, Transient Path Integral Differentiable Rendering, Transient differentiable path integral

## Overview
Differentiable Transient Rendering computes the gradients of the transient path integral with respect to scene parameters, enabling inverse rendering tasks that require high physical accuracy in time-resolved light transport [S1]. Unlike steady-state differentiable rendering where scattering events are independent, this method accounts for the total time of flight $\text{tof}(\bar{\mathbf{x}})$, which couples scattering events and requires treating them as a multidimensional, evolving manifold [S1]. It approximates the material form of the differential transient path integral using two separate Monte Carlo estimators for interior and boundary integrals, allowing for efficient optimization of parameters such as geometry, light position, and material properties in transient scenarios [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   Scene description $\boldsymbol{\theta}$ (parameters to optimize, e.g., geometry, light position, index of refraction) [S1].
*   Light source distribution $L_e$ and sensor response function $W_e$, combined into a correlated importance function $S_e$ [S1].
*   Number of interior samples $N_i$ and boundary samples $N_b$ [S1].
*   Temporal domain discretization (histogram bins) [S1].

**Outputs:**
*   Gradient of the transient image intensity $I$ with respect to parameters $\boldsymbol{\theta}$, denoted $\frac{dI}{d\theta}$ [S1].
*   Transient image sequence (binned contributions) [S1].

### Data Structures
*   **Path $\bar{\mathbf{p}}$**: A sequence of vertices $\mathbf{x}_0, \dots, \mathbf{x}_k$ [S1].
*   **Time of Flight $\text{tof}(\bar{\mathbf{x}})$**: A scalar value associated with the path, representing the total propagation delay from emission to detection [S1].
*   **Throughput $\hat{\mathbf{x}}(\bar{\mathbf{p}})$**: The radiance contribution of the path, including the derivative with respect to parameters $(\hat{\mathbf{x}})^\top (\bar{\mathbf{p}})$ [S1].
*   **Temporal Histogram**: An array of bins representing the temporal domain [S1].

### Algorithm Steps
1.  **Path Tracing**: Trace a path $\hat{\mathbf{x}}(\bar{\mathbf{p}}_j, \boldsymbol{\theta})$ using a bidirectional path tracer [S1].
2.  **Time of Flight Tracking**: Compute the total time of flight $\text{tof}(\hat{\mathbf{x}}(\bar{\mathbf{p}}_j, \boldsymbol{\theta}))$ for the path [S1].
3.  **Throughput and Derivative Computation**: Compute the path throughput $\hat{\mathbf{x}}(\bar{\mathbf{p}}_j)$ and its parameter derivative $(\hat{\mathbf{x}})^\top (\bar{\mathbf{p}}_j)$ during the tracing process [S1]. This is done using automatic differentiation on top of next-event estimation and radiance-based multiple importance sampling for the interior integral [S1].
4.  **Temporal Footprint Selection**: Determine the time window for the path based on the non-zero regions of the sensor response function $S_e(\hat{\mathbf{x}}(\bar{\mathbf{p}}_j, \boldsymbol{\theta}))$ [S1].
5.  **Interior Integral Estimation**:
    *   Compute the interior contribution $(\hat{f}_{\mathcal{T}})^\top (\bar{\mathbf{p}}_j)$ [S1].
    *   Convolve the throughput and its derivative by $(\hat{S}_e)^\top (\bar{\mathbf{p}}_j)$ and $\hat{S}_e(\bar{\mathbf{p}}_j)$ respectively [S1].
    *   Bin the convolved contribution into the temporal histogram using $\text{tof}$ [S1].
6.  **Boundary Integral Estimation**:
    *   Sample boundary vertices $\bar{\mathbf{p}}_l$ using multidirectional sampling, next-event estimation, and grid-based importance sampling [S1].
    *   Compute the boundary contribution $\Delta \hat{f}_{\mathcal{T}}(\bar{\mathbf{p}}_l)$ and the normal velocity $\mathcal{V}_{\partial\bar{\mathcal{B}}}(\bar{\mathbf{p}}_l)$ [S1].
    *   Assume $S_e$ is continuous, so the discontinuity term $\Delta\Omega_k[S_e]$ vanishes [S1].
    *   Bin the contribution into the temporal histogram using $\text{tof}(\hat{\mathbf{x}}(\bar{\mathbf{p}}_l, \boldsymbol{\theta}))$ [S1].
7.  **Gradient Aggregation**: Combine the interior and boundary estimators to compute the final gradient [S1].

### Formulas
The gradient is approximated as the sum of two Monte Carlo estimators [S1]:

$$
\frac{dI}{d\theta} \approx \frac{1}{N_i} \sum_{j=1}^{N_i} \frac{(\hat{f}_{\mathcal{T}})^{\cdot}(\bar{\mathbf{p}}_j)}{p_i(\bar{\mathbf{p}}_j)} + \frac{1}{N_b} \sum_{l=1}^{N_b} \frac{\Delta \hat{f}_{\mathcal{T}}(\bar{\mathbf{p}}_l) \mathcal{V}_{\partial\bar{\mathcal{B}}}(\bar{\mathbf{p}}_l)}{p_b(\bar{\mathbf{p}}_l)}
$$

Where:
*   $N_i, N_b$: Number of interior and boundary samples [S1].
*   $p_i(\bar{\mathbf{p}}), p_b(\bar{\mathbf{p}})$: Sampling probabilities for the material path $\bar{\mathbf{p}}$ for each estimator [S1].
*   $(\hat{f}_{\mathcal{T}})^{\cdot}(\bar{\mathbf{p}}_j)$: The derivative of the transient path integral function for interior samples [S1].
*   $\Delta \hat{f}_{\mathcal{T}}(\bar{\mathbf{p}}_l)$: The boundary contribution function for vertex $\mathbf{x}_i \in \partial\mathcal{M}$ [S1].
*   $\mathcal{V}_{\partial\bar{\mathcal{B}}}(\bar{\mathbf{p}}_l)$: The scalar normal velocity at the boundary, defined as $\mathcal{V}_{\partial\mathcal{M}}(\mathbf{x}_i) = \mathbf{n}(\mathbf{x}_i) \cdot v(\mathbf{x}_i)$, where $\mathbf{n}$ is the unit normal and $v$ is the velocity of the manifold evolution [S1].

The underlying continuous formulation uses the generalized transport theorem on a higher-dimensional manifold [S1]:

$$
\frac{d}{d\theta} \int_{\Omega} f_{\mathcal{T}}(\bar{\mathbf{x}}) d\mu(\bar{\mathbf{x}}) = \int_{\Omega} \left[ \overset{\square}{f}_{\mathcal{T}}(\bar{\mathbf{x}}) - f_{\mathcal{T}}(\bar{\mathbf{x}}) \sum_{i=0}^k \kappa(\mathbf{x}_i) \mathcal{V}_{\mathcal{M}}(\mathbf{x}_i) \right] d\mu(\bar{\mathbf{x}}) + \int_{\partial\bar{\Omega}} \Delta f_{\mathcal{T}}(\bar{\mathbf{x}}) \mathcal{V}_{\partial\bar{\mathcal{M}}}(\bar{\mathbf{x}}) d\mu_{\partial\bar{\Omega}}(\bar{\mathbf{x}})
$$

Where:
*   $f_{\mathcal{T}}(\bar{\mathbf{x}}) = \mathfrak{T}(\bar{\mathbf{x}}) S_e(\bar{\mathbf{x}})$ is the spatial-temporal path contribution [S1].
*   $\overset{\square}{f}_{\mathcal{T}}(\bar{\mathbf{x}}) = \overset{\square}{f}_s(\bar{\mathbf{x}}) + \mathfrak{L}(\bar{\mathbf{x}}) \frac{\partial S_e(\bar{\mathbf{x}})}{\partial t} \overset{\square}{\text{tof}}(\bar{\mathbf{x}})$ is the normal derivative of the path contribution [S1].
*   $\overset{\square}{\text{tof}}(\bar{\mathbf{x}}) = \sum_{i=1}^k \frac{\eta_i}{c} \frac{(\mathbf{x}_i - \mathbf{x}_{i-1}) \cdot \overset{\square}{\mathbf{x}}_i + (\mathbf{x}_{i-1} - \mathbf{x}_i) \cdot \overset{\square}{\mathbf{x}}_{i-1}}{\|\mathbf{x}_i - \mathbf{x}_{i-1}\|} + \frac{\eta_i}{c} \|\mathbf{x}_i - \mathbf{x}_{i-1}\|$ is the normal derivative of the path time of flight [S1].
*   $\overset{\square}{\mathbf{x}}_i = \mathcal{V}_{\mathcal{M}}(\mathbf{x}_i)$ ensures vertex derivatives lie on the manifold velocity field [S1].

### Parameters
*   **Learning Rate**: Scene-dependent value used with the ADAM optimizer. Typical values: 0.07 for Coffee, Stars, and Wavy scenes; 40.0 for Corners scene [S1].
*   **Samples per Pixel (spp)**: Varies by scene. For example, Egg scene uses 410+919 spp (interior + boundary) [S1].

### Edge Cases and Pitfalls
*   **Reciprocity**: The current implementation lacks reciprocity, sharing this limitation with Zhang et al. [2020] [S1].
*   **Memory Bounds**: The implementation is memory-bounded, aggravated by the need to compute a full transient sequence, limiting scalability to thousands of parameters [S1].
*   **Discontinuities**: The method handles discontinuous importance functions for light and sensor using a correlated importance function [S1]. If $S_e$ is not continuous, the term $\Delta\Omega_k[S_e]$ does not vanish and must be accounted for [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def differentiable_transient_rendering(scene_params, N_i, N_b, L_e, W_e, temporal_bins):
    """
    Computes the gradient of the transient image with respect to scene_params.
    """
    gradient_interior = 0.0
    gradient_boundary = 0.0
    transient_image = [0.0] * len(temporal_bins)

    # Interior Integral Estimator
    for j in range(N_i):
        path, throughput, throughput_deriv = trace_path(scene_params)
        tof = compute_time_of_flight(path)
        d_tof = compute_normal_derivative_tof(path)
        S_e_val = compute_S_e(path, L_e, W_e, tof)
        dS_e_dt = compute_dS_e_dt(path, L_e, W_e, tof)
        dS_e_dx = compute_dS_e_dx(path, L_e, W_e, tof)
        interior_deriv = compute_interior_derivative(throughput, throughput_deriv, S_e_val, dS_e_dt, d_tof, dS_e_dx)
        weighted_throughput = throughput * S_e_val
        weighted_deriv = interior_deriv * S_e_val + throughput * dS_e_dt * d_tof
        bin_idx = bin_contribution(tof, temporal_bins)
        transient_image[bin_idx] += weighted_throughput
        gradient_interior += weighted_deriv / compute_sampling_prob_interior(path)

    # Boundary Integral Estimator
    for l in range(N_b):
        path_l, boundary_vertex = sample_boundary(scene_params)
        tof_l = compute_time_of_flight(path_l)
        delta_f_T = compute_boundary_contribution(path_l)
        V_partial_B = compute_normal_velocity(boundary_vertex)
        bin_idx_l = bin_contribution(tof_l, temporal_bins)
        transient_image[bin_idx_l] += delta_f_T
        gradient_boundary += (delta_f_T * V_partial_B) / compute_sampling_prob_boundary(path_l)

    gradient = (gradient_interior / N_i) + (gradient_boundary / N_b)
    return gradient, transient_image

def compute_time_of_flight(path):
    tof = 0.0
    for i in range(1, len(path)):
        dx = path[i].pos - path[i-1].pos
        tof += path[i].eta / 299792458.0 * dx.norm()
    return tof

def compute_normal_derivative_tof(path):
    d_tof = 0.0
    for i in range(1, len(path)):
        dx = path[i].pos - path[i-1].pos
        norm_dx = dx.norm()
        d_tof += path[i].eta / 299792458.0 * (dx.dot(path[i].vel) + (-dx).dot(path[i-1].vel)) / norm_dx
        d_tof += path[i].eta / 299792458.0 * norm_dx
    return d_tof

def compute_S_e(path, L_e, W_e, tof):
    # Approximate integral over temporal domain [G]
    t_samples = [t for t in range(-100, 101, 1)]
    integral = 0.0
    for t_prime in t_samples:
        integral += L_e(path[0].pos, path[1].pos, t_prime) * W_e(path[-2].pos, path[-1].pos, t_prime + tof)
    return integral

def compute_dS_e_dt(path, L_e, W_e, tof):
    t_samples = [t for t in range(-100, 101, 1)]
    integral = 0.0
    for t_prime in t_samples:
        integral += (L_e.d_dt(path[0].pos, path[1].pos, t_prime) * W_e(path[-2].pos, path[-1].pos, t_prime + tof) +
                     L_e(path[0].pos, path[1].pos, t_prime) * W_e.d_dt(path[-2].pos, path[-1].pos, t_prime + tof))
    return integral

def compute_dS_e_dx(path, L_e, W_e, tof):
    dS_e_dx = {}
    for i in [0, 1]:
        t_samples = [t for t in range(-100, 101, 1)]
        integral = 0.0
        for t_prime in t_samples:
            integral += L_e.d_dx(i, path[0].pos, path[1].pos, t_prime) * W_e(path[-2].pos, path[-1].pos, t_prime + tof)
        dS_e_dx[i] = integral
    for i in [len(path)-2, len(path)-1]:
        t_samples = [t for t in range(-100, 101, 1)]
        integral = 0.0
        for t_prime in t_samples:
            integral += L_e(path[0].pos, path[1].pos, t_prime) * W_e.d_dx(i, path[-2].pos, path[-1].pos, t_prime + tof)
        dS_e_dx[i] = integral
    return dS_e_dx

def compute_interior_derivative(throughput, throughput_deriv, S_e_val, dS_e_dt, d_tof, dS_e_dx):
    # Simplified representation of Equation 14 and 15 from evidence [S1]
    return throughput_deriv * S_e_val + throughput * dS_e_dt * d_tof

def compute_boundary_contribution(path):
    # Computes Delta f_T for boundary vertices [S1]
    return path.boundary_vertex.contribution

def compute_normal_velocity(vertex):
    return vertex.normal.dot(vertex.vel)

def bin_contribution(tof, temporal_bins):
    # Maps continuous tof to discrete bin index [G]
    bin_width = temporal_bins[1] - temporal_bins[0]
    return int((tof - temporal_bins[0]) / bin_width)

def trace_path(scene_params):
    # Standard BDPT with automatic differentiation [G]
    pass

def sample_boundary(scene_params):
    # Multidirectional boundary sampling [G]
    pass

def compute_sampling_prob_interior(path):
    # Returns p_i for interior estimator [G]
    pass

def compute_sampling_prob_boundary(path):
    # Returns p_b for boundary estimator [G]
    pass
```

## Subtopics

### Steady-State Differential Rendering
Handles independent scattering events using the 2D Reynolds transport theorem [S1]. It fails to converge for time-of-flight effects and transparent objects where transient effects are significant [S1].

### Finite Differences
Scales linearly with the number of optimized parameters and requires rendering multiple perturbed scenes [S1]. It is slower and noisier than differentiable transient rendering for scenes with multiple parameters [S1].

## Operating characteristics
*   **Time Complexity**: The overhead of computing derivatives compared to standard transient rendering is scene-dependent [S1]. It ranges from 10% for NLOS results (Wavy and Corners scenes) to 72% in the worst case (Tower scene) [S1].
*   **Memory Complexity**: The method is memory-bounded due to the need to compute a full transient sequence, limiting scalability to thousands of parameters [S1].
*   **Performance**: In the Wavy scene, differentiable transient rendering takes 36 minutes per iteration, compared to 61 minutes for finite differences [S1].
*   **Strengths**: Provides less noisy results than finite differences for equal computation time [S1]. Converges faster for index of refraction optimization in transparent objects and converges where steady-state methods fail [S1].
*   **Limitations**: Lacks reciprocity [S1]. Memory-bounded, limiting scalability [S1].

## Background
Differentiable Transient Rendering was introduced in [S1] as an extension of steady-state differentiable path tracing [S1]. It generalizes the steady-state differential path integral to higher-dimensional domains to handle time-of-flight effects [S1]. The method is implemented on top of the code provided by Zhang et al. [2020], extending the bidirectional path tracer [S1].

## Sources
[S1] Differentiable transient rendering, https://doi.org/10.1145/3478513.3480498, fetched 2026-10-28

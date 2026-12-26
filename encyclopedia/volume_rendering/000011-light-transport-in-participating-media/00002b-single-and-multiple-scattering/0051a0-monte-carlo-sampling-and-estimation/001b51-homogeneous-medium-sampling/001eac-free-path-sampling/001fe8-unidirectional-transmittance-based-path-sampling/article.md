# Unidirectional transmittance-based path sampling

Also called: Light Tracing

## Overview
Unidirectional transmittance-based path sampling is a stochastic method for solving the radiative transport equation by constructing paths incrementally from one endpoint until a light source or sensor is hit, sampling propagation distances proportional to the medium's transmittance [S1, S2]. When implemented starting from emitters and connecting vertices to the sensor, it is known as light tracing, which creates a "one-path-many-pixels" structure where a single path contributes to multiple pixels via splatting, contrasting with the "one-path-one-pixel" property of viewpoint path tracing [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene geometry, participating media properties (extinction coefficient $\kappa_t$, scattering coefficient $\kappa_s$, phase function $p$), light source distribution, and sensor parameters [G].
*   **Outputs:** Radiance values for image pixels [G].

**Data Structures:**
*   **Path Vertex:** Stores position $x$, incident direction $\omega_{in}$, outgoing direction $\omega_{out}$, and path throughput $f$ [G].
*   **Throughput Accumulator:** A scalar or vector accumulating the product of emitted radiance, BSDF, geometry terms, and transmittance [G].

**Steps:**
1.  **Sample Light Source:** Sample a point $x_0$ on an emitter surface [S3, unofficial].
2.  **Sample Direction:** Sample an outgoing direction $\omega_{x_0 x_1}$ from the light source's BSDF [G].
3.  **Sample Distance:** Sample the propagation distance $t$ along $\omega_{x_0 x_1}$ proportional to transmittance $T(x_0, x_0 + t\omega) = e^{-\int_0^t \kappa_t(x_0 + \tau\omega) d\tau}$ [S1]. The PDF is $p(t) \propto \kappa_t(x_0 + t\omega) e^{-\int_0^t \kappa_t(x_0 + \tau\omega) d\tau}$ for sampling interaction points [G].
4.  **Check Intersection:** Determine if the ray hits a surface or exits the medium before distance $t$ [G]. If it hits a surface at $x_1$ before $t$, the path terminates or reflects according to the BSDF [G]. If it interacts with the medium at $x_1 = x_0 + t\omega$, proceed to step 5 [G].
5.  **Scatter:** Sample a new direction $\omega_{x_1 x_2}$ from the phase function $p(\omega_{x_1 x_2} | \omega_{x_0 x_1}, x_1)$ [S1].
6.  **Sensor Connection:** Test if vertex $x_i$ can be connected to the sensor [S3, unofficial]. If connected and unoccluded, and the surface is non-specular, contribute flux to the corresponding pixel(s) [S3, unofficial].
7.  **Continue:** Repeat steps 3-6 for subsequent vertices until a light source is hit or the path terminates [S1].

**Formulas:**
The path throughput $f_i(\tilde{x})$ for a path $\tilde{x} = (x_0, x_1, \dots, x_k)$ is defined as [S3, unofficial]:
$$
f_i(\tilde{x}) = L_e(x_0 \rightarrow x_1) \prod_{j=1}^i f_s(x_{j-1} \rightarrow x_j \rightarrow x_{j+1}^*) G(x_{j-1} \leftrightarrow x_j)
$$
where:
*   $L_e$ is the emitted radiance.
*   $f_s$ is the BSDF.
*   $G(x_{j-1} \leftrightarrow x_j)$ is the geometry term [S3, unofficial].
*   $x_{j+1}^*$ is $x_{j+1}$ (the next path vertex) when $j < i$, or $x_s$ (the sensor point) when $j = i$ [S3, unofficial].

**Parameters:**
*   $\kappa_t$: Total extinction coefficient. Not given in the sources.
*   $\kappa_s$: Scattering coefficient. Not given in the sources.
*   Phase function: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Specular Surfaces:** Connections to specular surfaces have zero contribution and should be skipped [S3, unofficial].
*   **Visibility:** Occlusion checks are required for sensor connections [S3, unofficial].
*   **Precision:** Numerical stability in transmittance calculation for large distances or high extinction coefficients. Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_emitter_point():
    # Not given in the sources.
    return None

def sample_direction_from_emitter(x0):
    # Not given in the sources.
    return None

def sample_free_path_distance(x, omega, kappa_t):
    # Samples t with PDF proportional to kappa_t(x + t*omega) * exp(-int_0^t kappa_t(x + tau*omega) dtau) [S1]
    # Not given in the sources.
    return 0.0

def ray_march(x, omega, max_t):
    # Returns (hit_point, hit_distance, is_surface)
    # Not given in the sources.
    return None, 0.0, False

def compute_geometry_term(x1, x2):
    d = x2 - x1
    return 1.0 / dot(d, d)

def sample_phase_function(omega_in, x):
    # Returns (omega_out, pdf)
    # Not given in the sources.
    return None, 0.0

def is_visible(x, sensor_pos):
    # Returns boolean
    # Not given in the sources.
    return False

def unidirectional_transmittance_path_sampling():
    x_prev = sample_emitter_point()
    omega_prev = sample_direction_from_emitter(x_prev)
    throughput = 1.0
    path = [x_prev]
    while True:
        t = sample_free_path_distance(x_prev, omega_prev, kappa_t)
        hit_point, hit_dist, is_surface = ray_march(x_prev, omega_prev, t)
        if is_surface and hit_dist < t:
            # Surface scattering occurs if tcb is beyond the nearest surface intersection [S1]
            # Not given in the sources.
            break
        x_curr = x_prev + omega_prev * t
        path.append(x_curr)
        if is_visible(x_curr, sensor_pos):
            # Sensor connection test [S3, unofficial]
            contribution = throughput * compute_geometry_term(x_prev, x_curr)
            # Splat contribution to pixel [S3, unofficial]
            pass
        omega_curr, pdf_phase = sample_phase_function(omega_prev, x_curr)
        throughput *= pdf_phase
        x_prev = x_curr
        omega_prev = omega_curr
        if len(path) > MAX_DEPTH:
            break
```

## Subtopics

### Light Tracing with Per-Vertex Sensor Connections
A rendering method where paths start from emitters and propagate into the scene [S3, unofficial]. At every scattering vertex $x_i$ for $i \geq 1$, the renderer tests for unoccluded connections to the sensor [S3, unofficial]. If connected and the surface is non-specular, the path contributes flux to a pixel [S3, unofficial]. This creates a 'one-path-many-pixels' structure, contrasting with viewpoint path tracing's 'one-path-one-pixel' property [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Introduced by Kajiya [S1] and later categorized among stochastic methods sampling interaction points from $\kappa_t$ [S2]. Extended to constant-memory differentiable formulations [S3, unofficial]. It is a fundamental technique in volume rendering and global illumination [G].

## Sources
[S1] Joint importance sampling of low-order volumetric scattering, https://doi.org/10.1145/2508363.2508411, fetched 2026-10-28
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S3] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)

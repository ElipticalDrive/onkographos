# Bidirectional Differentiable Path Tracing

Also called: Estimating the boundary integral, Estimating the interior integral, Temporal histogram estimation via bidirectional path tracing

## Overview
Bidirectional Differentiable Path Tracing is an algorithm to estimate the rendered temporal histogram and its scene derivative for a specific pixel by combining camera and light subpaths and connecting them via time-gated ellipsoidal sampling [S1]. It targets transient imaging applications where time-of-flight measurements are required [S1].

## How it works
The method estimates two components: the interior integral (Algorithm 1) and the boundary integral (Algorithm 2) [S1]. The interior integral estimates the temporal histogram $I[i, j, \cdot]$ and its scene derivative $\dot{I}[i, j, \cdot]$ [S1]. The boundary integral estimates only the derivative $\dot{I}[i, j, \cdot]$ [S1].

### Data Structures
The algorithm maintains arrays for the camera subpath (sensor) and light subpath (emitter) [S1]. For a maximum bounce count $k$:
*   $\mathbf{x}[k+2]$: Array of 3D positions for the camera subpath.
*   $d_x[k+2], \dot{d}_x[k+2]$: Arrays of floating-point numbers for path distance and its scene derivative.
*   $f_x[k+2], \dot{f}_x[k+2]$: Arrays of floating-point numbers for throughput and its scene derivative.
*   $\mathbf{y}[k+1]$: Array of 3D positions for the light subpath.
*   $d_y[k+1], \dot{d}_y[k+1]$: Arrays of floating-point numbers for path distance and its scene derivative.
*   $f_y[k+1], \dot{f}_y[k+1]$: Arrays of floating-point numbers for throughput and its scene derivative.

### Algorithm 1: Estimating the Interior Integral
**Input:** Scene, pixel index $(i, j)$, max bounce $k$ [S1].
**Output:** Rendered temporal histogram $I[i, j, \cdot]$ and its scene derivative $\dot{I}[i, j, \cdot]$ [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_interior_integral(scene, pixel_i, pixel_j, k):
    # Initialize data structures [S1]
    x = [None] * (k + 2)
    dx = [0.0] * (k + 2)
    dfx = [0.0] * (k + 2)
    fx = [0.0] * (k + 2)
    y = [None] * (k + 1)
    dy = [0.0] * (k + 1)
    dfy = [0.0] * (k + 1)
    fy = [0.0] * (k + 1)

    # Initialize camera subpath [S1]
    x[0] = camera_position
    fx[0] = 1.0
    dfx[0] = 0.0
    dx[0] = 0.0

    # Construct camera subpath [S1]
    for i in range(1, k + 2):  # Indices 1 to k+1
        if i == 1:
            omega_o, p = sample_primary_ray(pixel_i, pixel_j)  # P_cameraPrimaryRay_ij [S1]
        else:
            omega_o, p = sample_brdf(x[i-1], omega_i)  # P_brdf [S1]

        x_temp = ray_trace(x[i-1], omega_o)
        if x_temp is valid:
            x[i] = x_temp
            # Compute geometric term alpha and its derivative dalpha [S1]
            alpha, dalpha = compute_geometric_term(x[i-2], x[i-1], x[i])
            # Update throughput and derivative [S1]
            fx[i] = fx[i-1] * alpha / p
            dfx[i] = (dfx[i-1] * alpha + fx[i-1] * dalpha) / p
            # Update distance and derivative [G]
            dx[i] = dx[i-1] + distance(x[i-1], x[i])
            dfx[i] += derivative_distance(x[i-1], x[i])

    # Initialize light subpath [S1]
    y[0] = sample_emitter()
    fy[0] = 1.0 / pdf_emitter(y[0])
    dfy[0] = 0.0
    dy[0] = 0.0

    # Construct light subpath [S1]
    for j in range(1, k + 1):
        omega_o, p = sample_brdf(y[j-1], omega_i)
        y_temp = ray_trace(y[j-1], omega_o)
        if y_temp is valid:
            y[j] = y_temp
            alpha, dalpha = compute_geometric_term(y[j-2], y[j-1], y[j])
            fy[j] = fy[j-1] * alpha / p
            dfy[j] = (dfy[j-1] * alpha + fy[j-1] * dalpha) / p
            dy[j] = dy[j-1] + distance(y[j-1], y[j])
            dfy[j] += derivative_distance(y[j-1], y[j])

    # Combine subpaths [S1]
    for m in range(k):  # 0 to k-1
        f, df = combine_subpaths(x[0:m+1], y[0:k-m])
        delta = distance(x[m], y[k-m-1])
        ddelta = derivative_distance(x[m], y[k-m-1])
        d = dx[m] + dy[k-m-1] + delta
        dd = dfx[m] + dfy[k-m-1] + ddelta
        w = combination_strategy()  # Veach 1997 Chapter 9 [S1]
        for l in S_e_range(d):
            s_pos = S_e_sample(l, y[0], y[1], x[1], x[0], d / c)
            ds_pos = derivative_S_e_sample(l, y[0], y[1], x[1], x[0], d / c, dd)
            I[pixel_i, pixel_j, l] += w * f * s_pos
            dI[pixel_i, pixel_j, l] += w * (df * s_pos + f * ds_pos)
```

### Algorithm 2: Estimating the Boundary Integral
**Input:** Scene, pixel index $(i, j)$, max bounce $k$ [S1].
**Output:** Rendered scene derivative temporal histogram $\dot{I}[i, j, \cdot]$ [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_boundary_integral(scene, pixel_i, pixel_j, k):
    # Sample boundary point and direction [S1]
    x_B, omega_B = sample_boundary()
    
    # Estimate sensor subpath from x_B [S1]
    f_S, d_S, x_0, x_1 = estimate_sensor_subpath(x_B)
    
    # Estimate source subpath from x_B [S1]
    f_L, d_L, y_0, y_1 = estimate_source_subpath(x_B)
    
    # Compute total distance [S1]
    d = d_L + d_S  # d_B is included in subpath distances or handled separately [S1]
    
    # Loop over temporal bins [S1]
    for l in S_e_range(d):
        s_pos = S_e_sample(l, y_0, y_1, x_1, x_0, d / c)
        dI[pixel_i, pixel_j, l] += f_L * f_S * s_pos  # f_B absorbed or unity [S1]
```

### Parameters
*   **Input:** Scene, pixel index $(i, j)$, max bounce $k$ [S1].
*   **$c$:** Speed of light [S1].
*   **$S_e$:** Ellipsoidal sampling function for time-gated bins [S1].
*   **$S_e.\text{range}(d)$:** Returns the list of indices of temporal bins in which the sampled path is stored [S1].

### Pitfalls
*   In Algorithm 2, `EstimateSensorSubpath` and `EstimateSourceSubpath` can be performed as in Algorithm 1, but without computing the derivative terms $\dot{f}$ and $\dot{d}$ [S1].
*   Precision issues may arise in computing $\dot{\delta}$ and $\dot{s}$ due to the sensitivity of distance derivatives to small changes in scene parameters.
*   Degenerate input: If the ray trace fails or the connection segment is invalid, the subpath should be discarded.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of bounces $k$ and the number of temporal bins [S1]. Bidirectional path tracing generally reduces variance compared to unidirectional methods in complex scenes, potentially requiring fewer samples for the same noise level [S1].
*   **Memory Complexity:** $O(k)$ for storing subpath positions, distances, and throughputs [S1].
*   **Strengths:** Efficiently handles complex light transport paths involving both camera and light interactions, suitable for transient imaging where time-of-flight is critical [S1].
*   **Limitations:** More complex implementation than unidirectional path tracing. Requires careful handling of derivatives for all components (positions, distances, sampling PDFs) [S1].
*   **When to use:** Non-line-of-sight imaging and transient rendering where both direct and indirect light paths contribute significantly to the temporal histogram [S1].
*   **When not to use:** Simple line-of-sight scenes where unidirectional methods are sufficient and computationally cheaper [S1].

## Background
Bidirectional Differentiable Path Tracing is part of the framework for transient rendering, developed to estimate temporal histograms and their derivatives for non-line-of-sight imaging and other applications involving light in motion [S1]. It builds on [Unidirectional Differentiable Path Tracing](7780-unidirectional-differentiable-path-tracing.md) by extending the derivative estimation to bidirectional connections [S1]. The specific algorithms for estimating the interior and boundary integrals are detailed in [S1].

## Sources
[S1] Differentiable transient rendering, https://doi.org/10.1145/3478513.3480498, fetched 2026-10-28

# Differential Sampling and Peak Finding

Also called: Adaptive Surface Detection, Peak Finding, Surface Ray Marching, Surface Raycasting with Adaptive Step Size

## Overview
Differential Sampling and Peak Finding is a volume rendering technique that combines adaptive step-size ray marching with explicit root-finding to render sharp, Dirac-like features in transfer functions as semi-transparent isosurfaces [S1]. Unlike standard post-classification or pre-integration methods, which struggle with high-frequency transfer function features due to undersampling or incorrect integration assumptions, this method solves directly for the roots of the transfer function to locate isosurface intersections [S1]. It sets itself apart by treating sharp peaks as discrete impulses rather than continuous integrals, correctly resolving opacity and shading for high-frequency transfer function features that standard methods miss or skew [S1].

## How it works
The method operates in two integrated phases: differential sampling for ray traversal and peak finding for isosurface extraction.

### Inputs and Outputs
*   **Inputs:** Volume data function $V$, camera ray $\mathbf{R}(t) = \mathbf{o} + t\mathbf{d}$, transfer function $\rho_\alpha(f)$, isovalue threshold $\tau$ (or peak isovalue $\upsilon$), and rendering mode flags (`DVR_ONLY`, `PEAK_ONLY`, `PEAK_XOR_DVR`) [S1].
*   **Outputs:** Final pixel color and opacity [S1].

### Data Structures
*   **Globals:**
    *   `ps0`, `ps1`: `vec4` representing position and time ($x,y,z,t$) at segment entry and exit [S1].
    *   `fs0`, `fs1`: `float` representing field values at `ps0` and `ps1` [S1].
    *   `dt`: `float` representing the current step size [S1].
    *   `iso`: `float` representing the isovalue retrieved from the lookup table [S1].
*   **Lookup Table (`peakTable`):** A 2D texture storing isovalue(s) $\upsilon$ or a set of isovalue(s) $\upsilon_i$ that possibly exist within a segment defined by entry and exit field values $[f_i, f_o]$ [S1]. Entries are sorted from first to last peak value [S1]. If no peak exists, a flag outside the range of scalar values is stored [S1]. The table discretization can use a coarser resolution (e.g., 128 bins) compared to preintegration [S1].

### Algorithm Steps

1.  **Initialization:**
    *   Set initial step size $dt = b$ [S1].
    *   Set `ps1.w` (time $t$) to 0 [S1].
    *   Set `ps1.xyz` to ray origin $\mathbf{o}$ [S1].
    *   Compute initial field value: `fs1` = `volume_filter(ps1.xyz)` [S1].

2.  **Ray Marching Loop:**
    *   Copy current state: `ps0` = `ps1`, `fs0` = `fs1` [S1].
    *   Advance position: `ps1.xyz` += $dt \cdot \mathbf{d}$ [S1].
    *   **Differential Sampling:** If `DIFFERENTIAL_SAMPLING` is defined, increment step size: $dt \leftarrow dt + a$ [S1]. This respects the Nyquist frequency of the image plane by adapting step size based on ray differentials [S1].
    *   Compute new field value: `fs1` = `volume_filter(ps1.xyz)` [S1].

3.  **Peak Lookup:**
    *   If not `DVR_ONLY`, sample `peakTable` using `float2(fs0, fs1)` to retrieve `iso` [S1].
    *   If `iso` != `invalid_flag`, a potential peak exists in the segment [S1].

4.  **Peak Finding (Root Solving):**
    *   If a peak is found, call `peak_find()` [S1].
    *   Inside `peak_find()`:
        *   Compute signed distances: $f_0 = f_s0 - \text{iso}$, $f_1 = f_s1 - \text{iso}$ [S1].
        *   Check for sign change: If $f_0 \cdot f_1 < 0$, a root exists [S1].
        *   Initialize bounds: $\mathbf{p}_0 = \text{ps0}$, $\mathbf{p}_1 = \text{ps1}$ [S1].
        *   **Secant Method:** Iterate $k$ from 0 to 1 (2 iterations) [S1]:
            *   Compute intermediate point using the secant formula: $\mathbf{p}_{rt} = \mathbf{p}_0 - (\mathbf{p}_1 - \mathbf{p}_0) \frac{f_0}{f_1 - f_0}$ [S1].
            *   Evaluate field at intermediate point: $f_{rt} = \text{volume\_filter}(\mathbf{p}_{rt}.xyz) - \text{iso}$ [S1].
            *   Update bounds: If $f_{rt} \cdot f_0 < 0$, set $\mathbf{p}_1 = \mathbf{p}_{rt}$, $f_1 = f_{rt}$; else set $\mathbf{p}_0 = \mathbf{p}_{rt}$, $f_0 = f_{rt}$ [S1]. This bracketing update is applied within the secant method iterations [S1].
            *   Recompute root estimate: $\mathbf{p}_{rt} = \mathbf{p}_0 - (\mathbf{p}_1 - \mathbf{p}_0) \frac{f_0}{f_1 - f_0}$ [S1].
            *   Set $f_{rt} = \text{iso}$ (assume value is isovalue to avoid Moiré patterns) [S1].
            *   Set $dt = 1.0$ (constant scaling for opacity) [S1].
            *   Call `dvr_sample(p_rt, f_rt, dt)` [S1].

5.  **Volume Rendering Sample:**
    *   If not `PEAK_ONLY` (or if `PEAK_XOR_DVR` is set and no peak was found), call `dvr_sample(ps1, fs1, dt)` [S1].
    *   Accumulate color and opacity using front-to-back compositing, but with a constant segment distance $\Delta t = 1$ instead of scaling by the actual step size, to avoid Moiré patterns and correctly weight the peak impulse [S1].

6.  **Termination:**
    *   If accumulated color alpha > `termination_alpha`, break loop [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Globals
ps0 = [0.0, 0.0, 0.0, 0.0]  # [x, y, z, t]
ps1 = [0.0, 0.0, 0.0, 0.0]
fs0 = 0.0
fs1 = 0.0
dt = 0.0
iso = 0.0
invalid_flag = -1.0
accumulated_color = [0.0, 0.0, 0.0, 0.0] # [r, g, b, a]
termination_alpha = 0.95
dvr_only = False
peak_only = False
peak_xor_dvr = False
initial_dt = 0.1
differential_sampling_enabled = True
step_increment = 0.01

def sample_volume(pos):
    """Sample volume at position and apply reconstruction filter."""
    # Implementation depends on volume data and filter kernel
    return 0.0

def lookup_peak_table(fs0_val, fs1_val):
    """Query 2D lookup table for potential isovalue in segment [fs0, fs1]."""
    # Implementation depends on precomputed peak table
    return invalid_flag

def accumulate_sample(pos, field_val, step):
    """Accumulate color and opacity for a volume sample using front-to-back compositing."""
    # Compute sample color and alpha based on field_val and step
    # For peak finding, step is forced to 1.0, so alpha is not scaled by distance
    sample_alpha = 1.0 - field_val # Simplified mapping for demonstration
    sample_color = [field_val, field_val, field_val] # Simplified color mapping
    
    # Front-to-back accumulation
    weight = (1.0 - accumulated_color[3]) * sample_alpha
    accumulated_color[0] += weight * sample_color[0]
    accumulated_color[1] += weight * sample_color[1]
    accumulated_color[2] += weight * sample_color[2]
    accumulated_color[3] += weight

def peak_find():
    """Find root of transfer function peak within segment [ps0, ps1]."""
    f0 = fs0 - iso
    f1 = fs1 - iso
    
    if f0 * f1 < 0:
        p0 = ps0[:]
        p1 = ps1[:]
        
        # Secant method iterations (2 iterations as per source)
        for _ in range(2):
            denom = f1 - f0
            if denom == 0:
                break
            # Compute intermediate point using secant formula
            prt = [p0[i] - (p1[i] - p0[i]) * (f0 / denom) for i in range(3)] + [p0[3]]
            
            frt = sample_volume(prt[:3]) - iso
            
            # Update bounds based on sign change with f0
            if frt * f0 < 0:
                p1 = prt[:]
                f1 = frt
            else:
                p0 = prt[:]
                f0 = frt
            
            # Recompute root estimate and sample
            prt = [p0[i] - (p1[i] - p0[i]) * (f0 / denom) for i in range(3)] + [p0[3]]
            frt = iso
            dt = 1.0
            accumulate_sample(prt, frt, dt)

def raycast(ray_origin, ray_direction):
    """Main raycasting loop."""
    global dt, ps0, ps1, fs0, fs1, accumulated_color
    
    dt = initial_dt
    ps1 = list(ray_origin) + [0.0]
    fs1 = sample_volume(ps1[:3])
    
    while True:
        ps0 = ps1[:]
        fs0 = fs1
        
        # Advance ray
        ps1[:3] = [ps1[i] + dt * ray_direction[i] for i in range(3)]
        
        # Differential sampling: adapt step size
        if differential_sampling_enabled:
            dt += step_increment
            
        fs1 = sample_volume(ps1[:3])
        
        # Peak finding phase
        if not dvr_only:
            iso = lookup_peak_table(fs0, fs1)
            
            if iso != invalid_flag:
                peak_find()
        
        # Standard DVR phase
        if not peak_only:
            if peak_xor_dvr:
                if iso == invalid_flag:
                    accumulate_sample(ps1, fs1, dt)
            else:
                accumulate_sample(ps1, fs1, dt)
        
        # Termination check
        if accumulated_color[3] > termination_alpha:
            break
```

### Parameters
*   `termination_alpha`: Alpha threshold for ray termination [S1].
*   `invalid_flag`: Value indicating no peak found in the lookup table [S1].
*   `b`: Initial step size parameter [S1].
*   `a`: Increment for differential sampling step size [S1].
*   Lookup table resolution: Can use 128 bins for peak finding, whereas preintegration requires larger tables [S1].

### Edge Cases and Pitfalls
*   **Moire Patterns:** Evaluating the field $f(\mathbf{R}(t))$ at the root position can cause Moiré patterns; the method assumes the value is the desired isovalue instead [S1].
*   **Opacity Scaling:** Opacity $\rho_\alpha$ is not scaled by segment distance $\Delta t$; a constant $\Delta t = 1$ is used to ensure correct opacity regardless of sampling rate [S1].
*   **Multiple Peaks:** The method handles up to four multiple peaks within a single segment by storing them in the lookup table and processing them sequentially [S1]. Finding multiple peaks costs roughly 20% more performance [S1].
*   **Sign Change Test:** Descartes' rule of signs is used to test if the segment contains a root after subtracting the isovalue from entry/exit values [S1].

## Subtopics

### [Coarse-to-Fine Volume Maximum Search](4657-coarse-to-fine-volume-maximum-search.md)
A two-stage search algorithm to find the approximate location of the minimum value in a volume along a ray. The first stage performs a coarse linear scan, and the second stage refines the position using a divide-by-two approach. Note: despite the title, the source implementation searches for the minimum value.

### [Adaptive Ray Marching for GPIS Intersection](23403-adaptive-ray-marching-for-gpis-intersection.md)
A geometric tracing algorithm that marches along a ray with adaptive step sizes to locate the first zero crossing of a Gaussian Process Implicit Surface (GPIS). It solves the problem of efficiently finding isosurface intersections in probabilistic implicit fields by drastically reducing the number of expensive GP samples compared to fixed discretization methods. Unlike fixed-step approaches, it dynamically adjusts the step size based on statistical bounds of the GP mean and covariance to ensure the probability of missing a root remains below a user-specified tolerance.

### Stochastic Isosurface Depth Extraction
A technique to find the distance to the nearest isosurface intersection along a viewing ray by iteratively sampling random points closer to the camera, requiring only one volume sample per iteration [S3].
*   **Steps:** For each pixel $p_{ij}$, cast ray $r$ from camera position $c$ through the pixel. Compute near intersection $n$ and far intersection $f$ between ray $r$ and volume $V$. Generate random value $\xi$ between 0 and current $G_{i,j}$. Calculate sample point $t = n + \xi(f - n)$. If $V(t) \ge \rho$, update $G_{i,j} = \xi$ [S3].
*   **Formula:** $V(n + G_{i,j} \cdot (f - n)) - \rho = 0$ [S3].
*   **Parameters:** $G_{i,j}$: Depth buffer value storing distance to isosurface along viewing ray; 0 corresponds to nearest intersection $n$, 1 to farthest intersection $f$. $V$: Volume data function. $n$: Near intersection point. $f$: Far intersection point. $\rho$: Isovalue threshold. $\xi$: Random value [S3].

## Operating characteristics
*   **Time Complexity:** Building the lookup table proceeds in $O(N^2)$ time, similarly to preintegration [S1].
*   **Performance:**
    *   Building a peak-finding table is roughly twice as fast as building a preintegrated table at the same resolution [S1].
    *   Heptane fire scene (1024x900): Peak finding renders at 7.1 fps, postclassification at 11.6 fps, preintegration at 8.8 fps [S1].
    *   Zebrafish optic tract (1600x512): Peak finding at 2.1 fps, Preintegration at 2.0 fps, Semi-transparent isosurfacing at 4.3 fps [S1].
*   **Strengths:**
    *   Successfully reproduces sharp features (Dirac-like peaks) with correct opacity and color, which postclassification misses and preintegration skews [S1].
    *   Works well with noisy or entropic data where high-frequency features are otherwise lost [S1].
    *   Supports different rendering modalities (DVR, PEAK_ONLY, PEAK_XOR_DVR) with no performance penalty [S1].
*   **Limitations:**
    *   Assumes the integral can be approximated by discrete impulses, introducing bias [S1].
    *   Finding multiple peaks costs roughly 20% more performance [S1].
    *   Requires a 2D lookup table, which adds memory overhead [S1].
*   **When to use:** When rendering volumes with sharp, high-frequency transfer function features (approaching Dirac impulses) or noisy data where standard sampling fails to capture features [S1].
*   **When not to use:** When smooth transfer functions are used and preintegration provides sufficient quality with lower overhead, or when exact integration of smooth functions is required without bias [S1].

## Background
*   **Origin:** The method was introduced in the paper "Volume Ray Casting with Peak Finding and Differential Sampling" [S1].
*   **History:** It addresses the limitations of postclassification and preintegration in handling sharp transfer function features. It builds on isosurface ray casting techniques that solve for roots of implicit functions [S1].
*   **Usage:** Used in interactive high-fidelity volume rendering, particularly for scientific visualization of noisy or entropic data (e.g., medical imaging, biological data) and simulations with sharp features (e.g., fire) [S1].

## Sources
[S1] Volume Ray Casting with Peak Finding and Differential Sampling, https://www.sci.utah.edu/~knolla/avrc.pdf, fetched 2026-10-27
[S2] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
[S3] Combined volume and surface rendering with global illumination caching, https://doi.org/10.1007/s00371-023-02932-9, fetched 2026-10-26

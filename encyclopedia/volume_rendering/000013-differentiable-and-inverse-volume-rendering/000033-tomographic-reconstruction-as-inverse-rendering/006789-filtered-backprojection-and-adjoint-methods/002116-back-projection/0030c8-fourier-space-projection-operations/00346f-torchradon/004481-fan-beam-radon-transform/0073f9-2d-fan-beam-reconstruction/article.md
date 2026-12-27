# 2D Fan-beam Reconstruction

Also called: Fan-beam FBP, Fan-beam Tomographic Reconstruction

## Overview
2D Fan-beam Reconstruction is an analytic algorithm for reconstructing a 2D density field from projection data acquired with a diverging X-ray beam [S1]. It solves the inverse problem for fan-beam geometry by mapping the diverging ray paths to equivalent parallel-beam line integrals via a geometric Jacobian, then applying standard filtered backprojection [S1]. It differs from parallel-beam FBP by explicitly accounting for the source-to-detector divergence and the resulting non-uniform sampling density in the projection space [G].

## How it works
**Inputs:**
*   Fan-beam projection data $g(s,t)$, where $s$ is a geometric parameter defining the line and $t$ is the distance to the source along the central ray for point $(x,y)$ in the object [S1].
*   Geometric weighting factor $w(s)$, an inverse projective distance-squared normalization term [S1].
*   Filter kernel $h(s)$ [S1].

**Outputs:**
*   Reconstructed 2D volume $f(x,y)$ [S1].

**Data Structures:**
*   Projection array: 2D array indexed by $(s, t)$ [S1].
*   Filter kernel: 1D array or function $h(s)$ [S1].
*   Reconstruction grid: 2D array indexed by $(x, y)$ [G].

**Steps:**
1.  **Weighting:** Apply the geometric weighting factor $w(s)$ to the raw projection data $g(s,t)$ to compensate for the projective distance [S1].
2.  **Filtering:** Convolve the weighted projection data with the filter kernel $h(s)$ along the detector dimension [S1].
3.  **Backprojection:** Perform filtered backprojection using the appropriate geometry and Jacobian to map the filtered projections back to the Cartesian image space [S1].

**Formulas:**
The filtering step computes the filtered projection data $p(s,t)$ as:
$$ p(s,t) = [w(s) g(s,t)] * h(s) $$
where $s$ is a geometric parameter defining the line, $t$ is the distance to the source along the central ray for point $(x,y)$, $w(s)$ is an inverse projective distance-squared normalization term, $g(s,t)$ is the projection data, and $h(s)$ is the filter kernel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fan_beam_reconstruction(projections, filter_kernel, geometry):
    """
    Reconstructs a 2D volume from fan-beam projections using Filtered Backprojection.
    
    Args:
        projections: 2D array [num_angles, num_detectors], g(s, t)
        filter_kernel: 1D array h(s)
        geometry: Object containing source-to-center distance d, 
                  source-to-detector distance D, detector spacing, etc.
    
    Returns:
        reconstructed_volume: 2D array [width, height], f(x, y)
    """
    num_angles, num_detectors = len(projections), len(projections[0])
    reconstructed_volume = [[0.0 for _ in range(geometry.image_width)] for _ in range(geometry.image_height)]
    
    # Step 1 & 2: Weighting and Filtering
    filtered_projections = [[0.0 for _ in range(num_detectors)] for _ in range(num_angles)]
    for i in range(num_angles):
        proj = projections[i]
        
        # Apply geometric weighting w(s) = 1 / r(s)^2
        distances = [0.0] * num_detectors
        for j in range(num_detectors):
            distances[j] = math.sqrt(geometry.D**2 + (j - num_detectors/2)**2 * geometry.det_spacing**2)
        
        weights = [1.0 / (d**2) for d in distances]
        weighted_proj = [proj[j] * weights[j] for j in range(num_detectors)]
        
        # Convolve weighted projection with filter kernel h(s) along detector axis
        # Standard 1D convolution implementation [G]
        filtered_proj = convolve_1d(weighted_proj, filter_kernel)
        filtered_projections[i] = filtered_proj
        
    # Step 3: Backprojection
    for x in range(geometry.image_width):
        for y in range(geometry.image_height):
            # Convert Cartesian (x,y) to fan-beam coordinates (s, t)
            dx = x - geometry.center_x
            dy = y - geometry.center_y
            t = math.sqrt(dx**2 + dy**2)
            s = math.atan2(dy, dx)
            
            # Map s to angle index and t to detector index
            angle_idx = (s - geometry.start_angle) / geometry.angle_step
            det_idx = t / geometry.det_spacing
            
            # Interpolate filtered projection value at (angle_idx, det_idx)
            val = interpolate_linear(filtered_projections, angle_idx, det_idx)
            
            # Apply Jacobian weighting for backprojection
            jacobian = t / geometry.D
            reconstructed_volume[y][x] += val * jacobian
            
    # Normalize by number of angles
    for x in range(geometry.image_width):
        for y in range(geometry.image_height):
            reconstructed_volume[y][x] /= num_angles
            
    return reconstructed_volume

def convolve_1d(signal, kernel):
    n = len(signal)
    m = len(kernel)
    result = [0.0] * n
    for i in range(n):
        for j in range(m):
            idx = i + j - m + 1
            if 0 <= idx < n:
                result[i] += signal[idx] * kernel[j]
    return result

def interpolate_linear(data, angle_idx, det_idx):
    a0, a1 = int(math.floor(angle_idx)), int(math.ceil(angle_idx)) % len(data)
    d0, d1 = int(math.floor(det_idx)), int(math.ceil(det_idx)) % len(data[0])
    wa, wd = angle_idx - a0, det_idx - d0
    top = data[a0][d0] * (1 - wa) * (1 - wd) + data[a0][d1] * (1 - wa) * wd
    bot = data[a1][d0] * wa * (1 - wd) + data[a1][d1] * wa * wd
    return top + bot
```

**Parameters:**
*   Filter kernel $h(s)$: Standard filter kernel applied along the detector dimension [S1].
*   Geometric parameters: Source-to-center distance $d$, source-to-detector distance $D$, detector spacing [G].

**Edge Cases and Pitfalls:**
*   **Boundary Effects:** The finite detector size and angular range can cause artifacts at the edges of the reconstructed field of view [G].
*   **Precision:** Interpolation errors during backprojection can introduce artifacts [G].
*   **Degenerate Input:** Missing projections or large gaps in angular coverage can lead to streak artifacts [G].

## Subtopics

### Cone-beam Reconstruction (FDK)
Cone-beam Reconstruction (specifically Feldkamp-Davis-Kress or FDK) is an analytic 3D reconstruction method for circular source trajectories [S1]. It extends 2D fan-beam filtered backprojection to 3D by applying 2D weighting and filtering to the projection data $g_c(s,t,\beta)$ and then performing weighted backprojection [S1]. It produces approximate results because a single circular trajectory provides insufficient information to correctly reconstruct the entire volume, except for the central $z=0$-plane [S1]. The filtered projection data $p_c(s,t,\beta) = [w(s,t) g_c(s,t,\beta)] * h(s,t)$ is backprojected to calculate the 3D volume $f(x_i,y_j,z_k)$ using a pre-factor that handles the 3D weighting, such as $\frac{1}{2\pi} \frac{d^2}{(x_i^2+y_j^2+d^2)^{3/2}}$ [S1]. It is chosen when 3D reconstruction from a circular scan is required and speed is prioritized over accuracy for large cone angles, where Grangeat's method would be more accurate but complex [S1].

## Operating characteristics
Not given in the sources.

## Background
The 2D fan-beam reconstruction algorithm is derived from the parallel-beam filtered backprojection method by accounting for the geometric differences in ray paths [S1]. The fan-beam transform is isomorphic to the parallel-beam case, with a direct geometric mapping between line integrals [S1]. The Feldkamp cone-beam reconstruction method, an extension of fan-beam FBP to 3D, was developed in the context of X-ray CT and volume rendering, with references to Feldkamp's and Grangeat's work [S1].

## Sources
[S1] Tomographic image reconstruction and rendering with texture-mapping hardware, https://doi.org/10.1117/12.179259, fetched 2026-10-26

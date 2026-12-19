# Covariance Matrix Estimation for Anisotropy

Also called: Ambient Sphere Covariance Estimation

## Overview
This method estimates anisotropy by sampling a scalar field within an ambient sphere around each voxel to construct a 2D covariance matrix on the local tangent plane [S1]. It differs from curvature-based approaches by evaluating feature extent in both spatial and data domains, allowing it to capture anisotropy in volumetric structures rather than just sharp isosurfaces [S1].

## How it works
**Inputs:** Scalar field volume, radius $r$, interval size $\varepsilon$, number of samples $n$, boolean filter flag $f$ [S1].
**Outputs:** Symmetric 2x2 covariance matrix $C$ stored at each voxel [S1].

**Data Structures:**
*   **Normal Vector:** Stored per voxel [S1].
*   **Covariance Matrix $C$:** Symmetric 2x2 matrix stored as 3 values per voxel (quantized to 8 bits per channel) [S1].

**Steps:**
1.  **Normal Estimation:** For all voxels $x$, estimate a high-quality normal vector $N(x)$ using the Sobel operator [S1]. Store $N(x)$ at voxel $x$ [S1].
2.  **Covariance Initialization:** For all voxels $x$, sample the scalar field value $s$ at $x$ [S1]. Initialize a symmetric 2x2 covariance matrix $C$ to zero [S1].
3.  **Ambient Sampling:** Loop $i$ from 1 to $n$: draw a uniform sample point $x_i$ on a sphere of radius $r$ centered at $x$ [S1]. Sample the scalar field value $s_i$ at $x_i$ [S1]. If $s - \varepsilon \le s_i \le s + \varepsilon$, project $x_i$ onto the tangent plane at $x$ using normal $N(x)$ to get 3D point $x_p$ [S1]. Transform $x_p$ to a 2D point $x_2$ in the tangent plane basis defined by $N(x)$ [S1]. Add $x_2$ to the covariance matrix $C$ [S1].
4.  **Storage:** Store the resulting symmetric 2x2 matrix $C$ at voxel $x$ [S1].
5.  **Filtering (Optional):** If flag $f$ is true, for all voxels $x$, read $C$, apply a Gaussian filter, and store the filtered $C$ back [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def estimate_anisotropy(volume, r, epsilon, n, filter_flag):
    # Step 1: Estimate normals using Sobel operator [G]
    normals = {}
    for x in volume.voxels:
        grad = [0.0, 0.0, 0.0]
        for d in range(3):
            grad[d] = (volume.sample(x + [1 if d==i else 0 for i in range(3)]) - 
                       volume.sample(x - [1 if d==i else 0 for i in range(3)])) / 2.0
        length = math.sqrt(sum(g**2 for g in grad))
        normals[x] = [g / length for g in grad] if length > 1e-8 else [0.0, 0.0, 1.0]

    # Steps 2-4: Estimate covariance matrices
    covariances = {}
    for x in volume.voxels:
        s = volume.sample(x)
        # Initialize symmetric 2x2 covariance matrix (3 values: C00, C01, C11)
        C = [0.0, 0.0, 0.0]
        
        for _ in range(n):
            # Draw uniform sample on sphere of radius r around x
            theta = random.uniform(0, 2 * math.pi)
            phi = math.acos(random.uniform(-1, 1))
            xi = [x[0] + r * math.sin(phi) * math.cos(theta),
                  x[1] + r * math.sin(phi) * math.sin(theta),
                  x[2] + r * math.cos(phi)]
            si = volume.sample(xi)
            
            # Check if sample lies within the isosurface interval
            if s - epsilon <= si <= s + epsilon:
                N = normals[x]
                diff = [xi[j] - x[j] for j in range(3)]
                dot_val = sum(d * n for d, n in zip(diff, N))
                # Project to tangent plane at x
                xp = [xi[j] - N[j] * dot_val for j in range(3)]
                
                # Transform 3D point to 2D coordinates in tangent basis [G]
                u = [1, 0, 0] if abs(N[0]) < 0.9 else [0, 1, 0]
                u = [u[j] - N[j] * sum(u[k]*N[k] for k in range(3)) for j in range(3)]
                u_len = math.sqrt(sum(v**2 for v in u))
                u = [v / u_len for v in u]
                v = [u[1]*N[2] - u[2]*N[1], u[2]*N[0] - u[0]*N[2], u[0]*N[1] - u[1]*N[0]]
                v_len = math.sqrt(sum(val**2 for val in v))
                v = [val / v_len for val in v]
                
                x2 = [sum(xp[j] * u[j] for j in range(3)), sum(xp[j] * v[j] for j in range(3))]
                
                # Update covariance matrix (symmetric 2x2)
                C[0] += x2[0] ** 2
                C[1] += x2[0] * x2[1]
                C[2] += x2[1] ** 2
        
        covariances[x] = C

    # Step 5: Optional Gaussian filtering
    if filter_flag:
        for x in volume.voxels:
            C = covariances[x]
            # Apply 3x3 Gaussian convolution to each of the 3 components across the voxel grid [G]
            C = apply_gaussian_filter_3x3(C, volume)
            covariances[x] = C
            
    return covariances

def apply_gaussian_filter_3x3(component, volume):
    # Standard 3x3 Gaussian kernel weights [G]
    kernel = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    # Convolve component across the voxel grid
    # (Implementation details omitted for brevity; standard 3D convolution applied to each voxel)
    return component
```

**Parameters:**
*   $r$: Radius of the ambient sphere. Controls feature size in the spatial domain [S1]. Small $r$ provides local curvature info but requires filtering to avoid discrete artifacts [S1]. Large $r$ accounts for large-scale structures but may make estimation overly isotropic and requires more samples $n$ to maintain constant sample density [S1].
*   $\varepsilon$: Interval size in the data domain. Controls feature size in the data domain [S1]. Small $\varepsilon$ samples locally for sharp isosurfaces but causes noise artifacts [S1]. Large $\varepsilon$ samples wide intervals, beneficial for volumetric structures, but large $\varepsilon$ includes many different features, which results in a loss of anisotropic details [S1].
*   $n$: Number of samples. Must be increased if $r$ is large to maintain constant sample density [S1].

**Pitfalls:**
*   Too few accepted samples (due to small $\varepsilon$ or large $r$) can result in non-uniform clusters, falsifying anisotropy estimation because spatial position influences the covariance matrix [S1].

## Operating characteristics
*   **Memory:** Requires 3 values per voxel for the gradient (normal) and 3 values per voxel for the symmetric 2x2 covariance matrix [S1]. This is more efficient than storing a symmetric 3x3 Hessian matrix (6 values) [S1].
*   **Performance:** The method involves $n$ samples per voxel. Performance scales linearly with $n$ and the number of voxels [G].
*   **Strengths:** Estimates anisotropy for structures with finite extent in both spatial and data domains [S1]. It can classify local isotropic areas as partially anisotropic if they are part of a larger anisotropic feature, making shading less susceptible to artifacts from strong variations or low signal-to-noise ratio [S1].
*   **Limitations:** Requires careful tuning of $r$ and $\varepsilon$ [S1]. Small parameters require extensive filtering or high $n$ to avoid noise [S1]. Large $\varepsilon$ includes many different features, which results in a loss of anisotropic details [S1].

## Background
This method was introduced in "Anisotropic Ambient Volume Shading" [S1]. It was developed to provide BRDF-independent anisotropy estimation that works for both sharp isosurfaces and volumetric structures, addressing limitations of derivative-based curvature computation [S1].

## Sources
[S1] Anisotropic Ambient Volume Shading, https://doi.org/10.1109/tvcg.2015.2467963, fetched 2026-10-28

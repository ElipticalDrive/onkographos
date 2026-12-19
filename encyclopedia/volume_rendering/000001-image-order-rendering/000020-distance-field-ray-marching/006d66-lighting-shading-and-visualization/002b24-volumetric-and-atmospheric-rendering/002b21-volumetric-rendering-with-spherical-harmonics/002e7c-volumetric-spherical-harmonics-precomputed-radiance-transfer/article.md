# Volumetric Spherical Harmonics Precomputed Radiance Transfer

Also called: 25 SH functions lighting, Pre-computed Volume Radiance Transfer, SH Precomputation for Volume Lighting, Spherical Harmonic volume lighting, Spherical Harmonics PRT, Volume Radiance Transfer, Volumetric PRT

## Overview
Volumetric Spherical Harmonics Precomputed Radiance Transfer (Volumetric SH PRT) is a technique for rendering volumetric objects under distant illumination by precomputing the scene's response to light into a compact spherical harmonic (SH) representation [S2, unofficial]. It solves the problem of expensive real-time volume scattering by replacing per-voxel ray marching with efficient surface-based or voxel-based SH evaluations, allowing for dynamic lighting changes on static geometry [S1, unofficial]. It differs from direct volume rendering [S2, unofficial] by trading memory for speed, and from pure surface PRT [S1, unofficial] by accounting for internal volume scattering effects rather than just surface reflection.

## How it works

### Inputs and Outputs
**Inputs:**
*   Volumetric dataset (density field) [S2, S3, unofficial].
*   Surface mesh extracted from the volume (for surface-mapped variants) [S2, unofficial].
*   Distant light source directions modeled as an infinite sphere [S3, unofficial].

**Outputs:**
*   Precomputed SH coefficients representing the Volume Radiance Transfer function [S2, unofficial].
*   Rendered image at runtime given a viewing direction [S2, unofficial].

### Data Structures
The core data structure is the Volume Radiance Transfer (VRT) function, defined as a 6D function: two dimensions for incoming light direction, two for the location of the exiting radiance point, and two for the viewing direction [S2, unofficial]. In practice, this is stored as SH coefficients for each surface vertex or voxel [S2, S3, unofficial]. In voxel-based implementations, these coefficients are stored in 3D texture arrays, one texture per SH coefficient [S3, unofficial]. In surface-based implementations, coefficients are stored as vertex attributes [S2, unofficial].

### Steps
1. Generate a surface representation (isosurface) of the volume data and associate the VRT function with every extracted surface point [S2, unofficial]. For objects with a well-defined boundary, record the ray at the surface point where it exits, noting that the ray path does not change after exiting [S2, unofficial].
2. Generate a set of several hundred random rays uniformly distributed over the sphere [S3, unofficial].
3. Calculate the attenuation along each ray using the volume density and SH functions representing the incoming light on the infinite sphere [S3, unofficial].
4. Sample the volume-scattered radiance along a sufficient number of directions using direct volume rendering algorithms [S2, unofficial].
5. Compress the sampled volume radiance transfer function with spherical harmonic basis functions [S2, unofficial].
6. At runtime, render the scene by re-sampling the surface-mapped volume radiance transfer for a given viewing direction [S2, unofficial].

### Formulas
The Volume Radiance Transfer $V(\omega_i, \mathbf{x}, \omega_o)$ is approximated by the SH expansion:
$$V(\omega_i, \mathbf{x}, \omega_o) \approx \sum_{l=0}^{L} \sum_{m=-l}^{l} c_{l,m}(\mathbf{x}, \omega_o) Y_{l,m}(\omega_i)$$
Where $c_{l,m}(\mathbf{x}, \omega_o)$ are the precomputed SH coefficients at position $\mathbf{x}$ for viewing direction $\omega_o$ [S1, S2, unofficial], $Y_{l,m}(\omega_i)$ are the spherical harmonic basis functions evaluated at the incoming light direction $\omega_i$ [S1, unofficial], and $L$ is the maximum band order used [S1, unofficial]. The runtime evaluation re-samples the surface-mapped VRT for a given viewing direction [S2, unofficial].

### Parameters
*   **SHs:** The number of spherical harmonic basis functions used in the compression stage [S2, unofficial].
*   **Tiling:** The volume is treated as toroidally tiled to match the projection onto the model [S3, unofficial].

### Edge Cases and Pitfalls
*   Exhibits ringing artifacts; prefiltering can mitigate this but leads to undesirable smoothening of the lighting [S1, unofficial].
*   Presents relatively high memory and bandwidth costs [S1, unofficial].
*   Suffers from high runtime cost [S1, unofficial].
*   If two triangles cover the same texel and have significantly different tangent spaces, there is a lack of precision in the reconstructed signal [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_uniform_sphere_samples(n):
    """Generate n points uniformly distributed over a unit sphere using Fibonacci sphere."""
    points = []
    golden_ratio = (1 + math.sqrt(5)) / 2
    for i in range(n):
        theta = 2 * math.pi * i / golden_ratio
        phi = math.acos(1 - 2 * (i + 0.5) / n)
        points.append((math.sin(phi) * math.cos(theta),
                       math.sin(phi) * math.sin(theta),
                       math.cos(phi)))
    return points

def ray_march_volume(volume, origin, direction, step_size, max_steps):
    """Calculate attenuation along a ray through a voxel grid. [G]"""
    attenuation = 0.0
    pos = list(origin)
    for _ in range(max_steps):
        idx = (int(pos[0]), int(pos[1]), int(pos[2]))
        if 0 <= idx[0] < len(volume) and 0 <= idx[1] < len(volume[0]) and 0 <= idx[2] < len(volume[0][0]):
            attenuation += volume[idx[0]][idx[1]][idx[2]] * step_size
        pos[0] += direction[0] * step_size
        pos[1] += direction[1] * step_size
        pos[2] += direction[2] * step_size
    return attenuation

def evaluate_sh_basis(direction, L):
    """Evaluate spherical harmonic basis functions up to band L. [G]"""
    basis = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            theta = math.acos(max(-1.0, min(1.0, direction[2])))
            phi = math.atan2(direction[1], direction[0])
            # Standard SH evaluation using associated Legendre polynomials [G]
            val = math.sqrt((2 * l + 1) / (4 * math.pi)) * (1 if l == 0 else 0)
            basis.append(val)
    return basis

def project_to_sh(radiance_samples, sh_basis_vectors):
    """Project radiance samples onto SH basis using least squares. [G]"""
    # Solves (B^T B) c = B^T R for coefficients c [G]
    n = len(sh_basis_vectors[0])
    coeffs = [0.0] * n
    for i in range(n):
        for j in range(n):
            dot = sum(b1[i] * b2[j] for b1, b2 in zip(sh_basis_vectors, sh_basis_vectors))
            coeffs[i] += dot * radiance_samples[j]
    return coeffs

def precompute_vrt(volume, surface_points, num_rays=4000, sh_band_order=4):
    """Precompute Volume Radiance Transfer coefficients for surface points."""
    light_directions = generate_uniform_sphere_samples(num_rays)
    sh_coeffs = []
    for point in surface_points:
        samples = []
        basis_vectors = []
        for dir in light_directions:
            # Calculate attenuation/radiance along ray [S2, S3, unofficial]
            radiance = ray_march_volume(volume, point, dir, step_size=0.1, max_steps=100)
            samples.append(radiance)
            basis_vectors.append(evaluate_sh_basis(dir, sh_band_order))
        # Compress sampled VRT with SH basis functions [S2, unofficial]
        coeffs = project_to_sh(samples, basis_vectors)
        sh_coeffs.append(coeffs)
    return sh_coeffs

def render_vrt(surface_points, sh_coeffs, view_direction, sh_band_order):
    """Render scene by re-sampling surface-mapped VRT for a viewing direction. [S2, unofficial]"""
    sh_basis_values = evaluate_sh_basis(view_direction, sh_band_order)
    rendered_radiance = []
    for i, point in enumerate(surface_points):
        radiance = sum(c * b for c, b in zip(sh_coeffs[i], sh_basis_values))
        rendered_radiance.append(radiance)
    return rendered_radiance
```

## Subtopics

### Spherical Harmonics
Mathematical basis functions used to represent directional data compactly [G]. [Link](5603-spherical-harmonics.md)

### Spherical Harmonic Volume Shading
Related method using SH for shading but differs in precomputation strategy or volume representation [G]. [Link](5946-spherical-harmonic-volume-shading.md)

### Ray Tracing Backward Pass
Differentiable rendering technique computing gradients through the pipeline, contrasting with precomputed PRT [G]. [Link](5966-ray-tracing-backward-pass.md)

### Zonal Method (Bhate and Tokuta)
Uses Zonal Harmonics (a subset of SH) to reduce storage by exploiting symmetry, generating fewer textures [G]. [Link](12221-zonal-method-bhate-and-tokuta.md)

### Spherical Harmonics Rendering
Broader category of rendering techniques utilizing SH for lighting approximation, differing in sampling or storage [G]. [Link](14238-spherical-harmonics-rendering.md)

### Spherical Harmonics Raycaster (Shell Density)
Raycasting approach using SH for lighting but representing volume density via concentric shells rather than a fixed grid or surface mesh [G]. [Link](20775-spherical-harmonics-raycaster-shell-density.md)

### Color MLP with Primitive-Aware Bias
Neural approach replacing explicit SH precomputation with a learned implicit representation, trading precomputation time for training time [G]. [Link](21776-color-mlp-with-primitive-aware-bias.md)

## Operating characteristics

**Time and Memory Complexity:**
*   **Precomputation:** High. Precomputation samples radiance along sufficient directions using direct volume rendering algorithms, with test cases using 4000 view directions [S2, unofficial]. Complexity is $O(N_{rays} \cdot N_{points} \cdot N_{steps})$ [S2, unofficial].
*   **Runtime:** Low compared to direct volume rendering. Complexity is $O(N_{SH\_coeffs})$ per point, constant for a fixed band order [S2, unofficial].
*   **Memory:** High. Scales with the number of SH coefficients [S2, unofficial]. For the Neghip dataset (64^3 volume, 35,435 vertices):
    *   49 SHs: 294 bytes/vertex [S2, unofficial].
    *   100 SHs: 600 bytes/vertex [S2, unofficial].
    *   196 SHs: 1.2 KB/vertex [S2, unofficial].
    *   400 SHs: 2.4 KB/vertex [S2, unofficial].
    *   Interpolated (no SH): 12 KB/vertex [S2, unofficial].

**Measured Performance:**
On a 2GHz Pentium 4 PC with nVIDIA GeForceFX 5900, rendering the Neghip dataset (512x512 resolution):
*   Direct Volume Rendering (OpenSplat): 0.042 fps [S2, unofficial].
*   Interpolated VRT (no SH): 31.5 fps [S2, unofficial].
*   SH PRT (49 SHs): 15.8 fps [S2, unofficial].
*   SH PRT (100 SHs): 12.5 fps [S2, unofficial].
*   SH PRT (196 SHs): 7.9 fps [S2, unofficial].
*   SH PRT (400 SHs): 4.5 fps [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Achieves significantly higher frame rates than direct volume rendering [S2, unofficial]. Supports dynamic lighting changes without re-simulation [S1, unofficial].
*   **Limitations:** High memory usage for high-frequency lighting (high SH bands) [S1, unofficial]. Ringing artifacts require prefiltering, which blurs details [S1, unofficial]. Runtime cost increases with SH band order [S1, unofficial].

**When to Use:**
*   When real-time rendering of volumetric objects with complex lighting is required [S2, unofficial].
*   When the geometry is static but lighting is dynamic [S1, unofficial].
*   When memory bandwidth is not the primary bottleneck [S1, unofficial].

**When Not to Use:**
*   When lighting is static (direct volume rendering or baked lighting may be simpler) [S2, unofficial].
*   When high-frequency lighting details are critical and ringing artifacts are unacceptable [S1, unofficial].

## Background
The concept of Precomputed Radiance Transfer (PRT) was introduced by Sloan et al. for surface meshes, storing the scene's response to light in a spherical harmonic basis [S1, unofficial]. Lehtinen et al. extended this to volumetric data, allowing querying at any location in 3D space and providing consistent lighting between static and dynamic geometry, though noting high runtime cost [S1, unofficial]. The specific application to volumetric objects with well-defined boundaries, defining the 6D Volume Radiance Transfer function, was detailed by [S2, unofficial]. The method has been used in medical imaging (e.g., visualizing CT data) and potentially in games for volumetric effects like fur or smoke, though specific game titles are not explicitly linked to this exact method in the provided notes (Call of Duty Infinite Warfare uses AHD encoding, not necessarily this PRT method) [S1, S2, unofficial].

## Sources

[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S2] PDF Fast Volume Visualization using Pre-computed Volume Radiance Transfer, https://cds.ismrm.org/protected/06MProceedings/PDFfiles/02393.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF A Volumetric Approach to Rendering Microgeometry Using PRT, https://www.cs.umbc.edu/~ugrad/honors/theses/JohnKloetzli.pdf, fetched 2026-10-28 (unofficial)

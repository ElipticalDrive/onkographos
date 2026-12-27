# Splat Computation via Fourier Projection Slicing

Also called: FT-based splat computation, Fourier projection slicing

## Overview
This method computes the line integrals (footprint textures) required for wavelet-based volume rendering by leveraging the Fourier projection-slice theorem [S1]. It transforms the problem of spatial integration into a geometric slicing operation in the frequency domain, allowing for the direct generation of splat textures via inverse FFT [S1]. It is distinct from general Fourier domain rendering by avoiding expensive interpolation filtering when using wavelets with closed-form frequency representations, such as B-splines [S1].

## How it works
**Inputs:**
*   Volume function $f(x, y, z)$, typically represented as a tensor product of wavelet basis functions (e.g., cardinal B-splines) [S1].
*   Viewing direction defined by spherical coordinates $(\alpha, \beta)$ [S1].

**Outputs:**
*   2D spatial footprint texture (splat) corresponding to the line integral of the volume along the viewing direction [S1].

**Data Structures:**
*   3D Fourier Transform array $F(\omega_1, \omega_2, \omega_3)$ of the volume function [S1].
*   2D array representing the sliced frequency domain data [S1].
*   2D spatial array for the resulting splat [S1].

**Steps:**

1.  **Compute 3D Fourier Transform:** Calculate the 3D Fourier transform $F(\omega_1, \omega_2, \omega_3)$ of the volume function $f(x, y, z)$ [S1]. The transform is defined as:
    $$
    F(\omega_1, \omega_2, \omega_3) = \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} f(x, y, z) e^{-i(x\omega_1 + y\omega_2 + z\omega_3)} dx dy dz
    $$
    [S1]

2.  **Define Viewing Geometry:** Determine the normal vector $\mathbf{n}$ and the orthogonal basis vectors $\mathbf{u}$ and $\mathbf{v}$ for the slicing plane using the viewing angles $\alpha$ and $\beta$ [S1]:
    $$
    \mathbf{n} = \begin{bmatrix} \cos \alpha \cos \beta \\ \sin \alpha \cos \beta \\ \sin \beta \end{bmatrix}, \quad
    \mathbf{u} = \begin{bmatrix} -\sin \alpha \\ \cos \alpha \\ 0 \end{bmatrix}, \quad
    \mathbf{v} = \begin{bmatrix} -\cos \alpha \sin \beta \\ -\sin \alpha \sin \beta \\ \cos \beta \end{bmatrix}
    $$
    [S1]

3.  **Slice the Frequency Domain:** Extract the 2D Fourier transform of the texture splat by slicing the 3D FT $F$ with the plane spanned by $\mathbf{u}$ and $\mathbf{v}$ passing through the origin [S1]. The resulting 2D frequency coordinates are linear combinations of the 3D coordinates projected onto $\mathbf{u}$ and $\mathbf{v}$ [S1].

4.  **Inverse FFT:** Apply a 2D inverse Fast Fourier Transform (iFFT) to the sliced 2D frequency data to obtain the wavelet splat in the spatial domain [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_splat_fourier_projection(volume_ft, alpha, beta, width, height):
    """
    Computes the splat footprint using Fourier projection slicing.
    
    Args:
        volume_ft: Callable returning F(w1, w2, w3). For B-splines, 
                   this evaluates the closed-form frequency representation [S1].
        alpha: Azimuthal angle in radians.
        beta: Polar angle in radians.
        width: Output splat texture width.
        height: Output splat texture height.
        
    Returns:
        2D list representing the spatial splat.
    """
    # Step 2: Define viewing geometry [S1]
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    u = [-sa, ca, 0.0]
    v = [-ca * sb, -sa * sb, cb]

    # Step 3: Slice the 3D FT [S1]
    # Generate 2D frequency coordinates for the output splat
    u_coords = [i / width for i in range(-width // 2, width // 2)]
    v_coords = [j / height for j in range(-height // 2, height // 2)]

    F_2D = [[0.0] * width for _ in range(height)]
    for j, fv in enumerate(v_coords):
        for i, fu in enumerate(u_coords):
            # Project 2D frequency onto the slicing plane spanned by u and v
            w1 = fu * u[0] + fv * v[0]
            w2 = fu * u[1] + fv * v[1]
            w3 = fu * u[2] + fv * v[2]
            # Evaluate 3D FT at the projected coordinates
            # If F is stored on a discrete grid, perform trilinear interpolation here [G]
            F_2D[j][i] = volume_ft(w1, w2, w3)

    # Step 4: Inverse FFT [S1]
    # Apply standard 2D inverse FFT algorithm to F_2D [G]
    splat = inverse_fft_2d(F_2D)
    return splat

def inverse_fft_2d(data):
    # Standard 2D inverse FFT algorithm [G]
    pass
```

**Parameters:**
*   **Wavelet Type:** Cardinal B-splines are commonly used because they have closed-form representations in the frequency domain, which simplifies the computation of $F(\omega_1, \omega_2, \omega_3)$ and avoids expensive interpolation filtering [S1].
*   **Order:** The order of the B-spline affects the shape of the footprint (e.g., orders 1, 2, 4 shown in source figures) [S1].

**Edge Cases and Pitfalls:**
*   **Interpolation Filtering:** If the wavelet type does not have a closed-form frequency representation, expensive interpolation filtering in the frequency domain is required [S1].
*   **Footprint Values:** The footprints can be positive and negative valued, which is characteristic of wavelets [S1].

## Subtopics

### Frequency Domain Depth Cueing
Applies depth-dependent attenuation directly in the frequency domain. [G] [Link](6400-frequency-domain-depth-cueing.md)

### Fourier Domain Approximate Shading
Computes shading approximations in the frequency domain to avoid per-pixel lighting calculations. [G] [Link](6892-fourier-domain-approximate-shading.md)

### Polar Coordinate Fourier Volume Rendering
Uses polar coordinates for the Fourier transform to handle rotational symmetry or specific viewing setups. [G] [Link](7426-polar-coordinate-fourier-volume-rendering.md)

### Multi-view Wavelet Footprint Permutation
Optimizes footprint generation across multiple views by permuting wavelet coefficients. [G] [Link](16468-multi-view-wavelet-footprint-permutation.md)

### Contour Extraction in Fourier Space
Extracts isosurfaces directly from Fourier data without spatial reconstruction. [G] [Link](21196-contour-extraction-in-fourier-space.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Avoids expensive interpolation filtering in the frequency domain for wavelets with closed-form frequency representations (e.g., B-splines) [S1].
*   **Limitations:** Requires the volume function to be amenable to Fourier transformation. The method is specific to wavelet-based rendering [S1].
*   **When to Use:** When rendering wavelet-based volumes and efficient splat computation is required [S1].
*   **When Not to Use:** When the volume function does not have a closed-form frequency representation and interpolation is too costly [S1].

## Background
The method is based on the Fourier projection-slice theorem, a fundamental theorem of multidimensional Fourier transforms [S1]. It was introduced by Gross in 1997 as part of wavelet-based volume rendering techniques [S1]. The theorem is widely used in imaging to compute line integrals of multidimensional band-limited tensor product type functions [S1].

## Sources
[S1] Two Methods for Wavelet-Based Volume Rendering, https://cgl.ethz.ch/Downloads/Publications/Papers/1997/Gro97a/Gro97a.pdf, fetched 2026-11-04

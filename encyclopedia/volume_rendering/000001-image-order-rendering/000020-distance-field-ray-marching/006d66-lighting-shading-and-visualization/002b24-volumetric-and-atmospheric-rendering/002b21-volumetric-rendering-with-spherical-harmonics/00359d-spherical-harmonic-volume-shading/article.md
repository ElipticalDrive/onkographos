# Spherical Harmonic Volume Shading

Also called: SH Volume Shading, SH Volumes, Spherical Harmonic Volumes, Spherical Harmonic Volumetric Shading

## Overview
Spherical Harmonic Volume Shading is a method for computing diffuse illumination in Fourier Volume Rendering (FVR) by approximating the non-linear shading operator (specifically the $\max(N \cdot L, 0)$ term) using spherical harmonics [S1, unofficial][S2]. It solves the problem of interactive relighting in the frequency domain, where traditional methods require expensive recomputation of 3D Fourier transforms for every change in light direction [S1, unofficial][S2]. Unlike [Volumetric Spherical Harmonics Precomputed Radiance Transfer](5807-volumetric-spherical-harmonics-precomputed-radiance-transfer.md), which precomputes transfer functions for specific geometries, this method operates directly on the volume's gradient-derived normals in the Fourier domain, allowing light direction changes to be handled via simple coefficient updates without re-transforming the volume data [S1, unofficial][S2].

## How it works
**Inputs:**
- Volume data $f(x,y,z)$ (scalar field) [S1, unofficial][S2].
- Light direction $L$ (unit vector $(x_L, y_L, z_L)$) [S1, unofficial][S2].
- Truncation order $M$ (typically $M=2$, covering $l=0,1,2$) [S1, unofficial][S2].

**Outputs:**
- Shaded 2D slice image (via inverse Fourier transform) or shaded 3D volume in frequency domain [S1, unofficial].

**Data Structures:**
- **Volume Normals:** Three 3D arrays $N_x, N_y, N_z$ storing the components of the unit normal vector $N(x,y,z)$ for each voxel [S1, unofficial][S2].
- **Precomputed Fourier Volumes:** A set of 3D Fourier volumes $T(Y_{lm}(N_x, N_y, N_z))$ for each harmonic basis function $Y_{lm}$ up to order $M$ [S2]. The sources explicitly recommend using real spherical harmonics to save memory and speed up transforms, storing these as real volumes [S1, unofficial][S2]. For $M=2$, there are 9 such volumes ($l=0,1,2; -l \le m \le l$) [S1, unofficial][S2].
- **Light Coefficients:** A set of real scalars $Y_{lm}(x_L, y_L, z_L)$ representing the spherical harmonic expansion of the light direction [S1, unofficial][S2].

**Steps:**

1.  **Compute Per-Voxel Normals:**
    Calculate the gradient of the volume data and normalize it to obtain unit normals [S1, unofficial][S2]:
    $$ N(x,y,z) = \frac{\nabla f(x,y,z)}{|\nabla f(x,y,z)|} = (n_x, n_y, n_z) $$
    [G] Guard against division by zero if $\nabla f = 0$ by setting $N = (0,0,1)$ or a default normal.

2.  **Precompute Fourier Transforms of Basis Functions (Offline/Once):**
    For each spherical harmonic basis function $Y_{lm}$, compute the 3D Fourier transform of the spatial function $Y_{lm}(n_x, n_y, n_z)$ evaluated at the voxel normals [S1, unofficial][S2]:
    $$ T_{lm} = \mathcal{F}\{ Y_{lm}(n_x, n_y, n_z) \} $$
    These terms are independent of the light direction and are stored as real 3D volumes [S1, unofficial][S2].

3.  **Compute Light Coefficients (Per-Frame/Per-Light):**
    For the current light direction $(x_L, y_L, z_L)$, compute the spherical harmonic coefficients [S1, unofficial][S2]:
    $$ L_{lm} = Y_{lm}(x_L, y_L, z_L) $$
    [S2] Note: The sources define the light term expansion as $L(\theta_L, \phi_L) = \sum \sum L_{lm} Y_{lm}(\theta_L, \phi_L)$, and for a directional light, the coefficient is simply the basis function value at the light's spherical coordinates.

4.  **Assemble Shaded Frequency Domain Representation:**
    Combine the precomputed Fourier volumes with the light coefficients and the constant shading coefficients $c'_{l0}$ [S1, unofficial][S2]:
    $$ T(E) = \frac{|L|}{\pi} \sum_{l=0}^{M} \sum_{m=-l}^{l} L_{lm} c'_{l0} T_{lm} $$
    Where $c'_{l0} = \frac{4\pi}{2l+1} c_{l0}$, and $c_{l0}$ are the coefficients of the $\max(\cos \theta, 0)$ expansion [S2].
    [G] The constant $|L|$ is the light intensity. If $L$ is a unit vector, $|L|=1$.

5.  **Reconstruct Image (Optional/For Display):**
    To render a specific 2D slice (e.g., at depth $z=k$):
    a. Extract the $k$-th slice from each of the 10 precomputed Fourier volumes (9 SH planes plus 1 ambient/data volume) [S1, unofficial][S2].
    b. Multiply each slice by the corresponding scalar $L_{lm} c'_{l0}$ [S2].
    c. Sum the weighted slices to form the composite frequency domain slice $T(E_{slice})$ [S1, unofficial][S2].
    d. Apply the 2D Inverse Fourier Transform to $T(E_{slice})$ to get the shaded pixel values [S1, unofficial][S2].

**Formulas:**

*   **Real Spherical Harmonics Basis:**
    $$ Y_{lm}(\theta, \phi) = \sqrt{\frac{(2l+1)(l-|m|)!}{4\pi(l+|m|)!}} P_l^{|m|}(\cos \theta) \begin{cases} \cos(m\phi) & \text{for } m \ge 0 \\ \sin(|m|\phi) & \text{for } m < 0 \end{cases} $$
    Where $P_l^{|m|}$ are the associated Legendre polynomials [S1, unofficial][S2].

*   **Diffuse Shading Equation (Simplified):**
    The final shading equation in the Fourier domain is derived from the convolution of the light and the shading kernel [S1, unofficial][S2]:
    $$ E = \frac{|L|}{\pi} \sum_{l} \sum_{m} \sqrt{\frac{4\pi}{2l+1}} Y_{lm}(\theta_L, \phi_L) c_{l0} Y_{lm}(\alpha, \beta) $$
    Where $(\alpha, \beta)$ are the spherical coordinates of the normal vector [S1, unofficial].
    [S2] Alternative form used in implementation:
    $$ E(x,y,z) = \frac{|L|}{\pi} \sum_{l} \sum_{m} c'_{l0} Y_{lm}(x_L, y_L, z_L) Y_{lm}(n_x, n_y, n_z) $$
    With $c'_{l0} = \frac{4\pi}{2l+1} c_{l0}$ [S2].

*   **Max Function Expansion Coefficients ($c_{l0}$):**
    The sources cite the expansion of $\max(\cos \theta, 0)$ but do not provide the explicit numerical values for $c_{l0}$ in the text [S1, unofficial][S2].
    [G] Standard SH coefficients for the hemispherical cosine lobe are required. For $l=0$, $c_{00} = \frac{\sqrt{\pi}}{2}$. For $l>0$, odd $l$ terms are zero due to symmetry, and even $l$ terms can be computed via integration. The sources do not list these values.

**Parameters:**
- **Truncation Order $M$:** Typically $M=2$ ($l=0,1,2$), capturing over 98% of image energy [S1, unofficial][S2].
- **Ambient Term:** An ambient term of 0.3 [S2] or 0.4 [S1, unofficial] is often added to the final image to handle unlit areas, though it is not part of the core SH shading equation.

**Edge Cases and Pitfalls:**
- **Normal Estimation:** Volume data lacks explicit surfaces [S2]. Normals are estimated via the gradient operator $\nabla f$ [S1, unofficial][S2]. This approximation is inaccurate in noisy regions or flat areas where the gradient is near zero [S2].
- **Memory Consumption:** Storing the Fourier transforms of 9 (or more) harmonic planes requires significant memory [S2]. Each complex Fourier volume requires 8 times the storage of the original byte-size data set [S2].
- **Performance:** Slicing 10 volumes (9 SH + 1 ambient/data) to assemble one image results in a five-fold increase in rendering time compared to methods that only slice two volumes (like linear/cubic illumination) [S1, unofficial][S2].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_normals(volume):
    """Compute per-voxel unit normals from volume gradients."""
    grad = gradient(volume)  # Standard 3D gradient operator
    norm = magnitude(grad)   # L2 norm per voxel
    # Guard against zero magnitude to prevent division by zero
    norm = where(norm == 0, 1.0, norm)
    return grad / norm

def precompute_sh_frequencies(normals, order_M):
    """Precompute 3D Fourier transforms of SH basis evaluated at normals."""
    T_sh = {}
    for l in range(order_M + 1):
        for m in range(-l, l + 1):
            # Evaluate real SH basis at each voxel's normal components
            basis_vals = evaluate_sh_basis(l, m, normals)
            # Store as real 3D volume to save memory/speed [S1, unofficial][S2]
            T_sh[(l, m)] = fft3d(basis_vals)
    return T_sh

def shade_volume_slice(T_sh, light_dir, light_intensity, order_M, slice_depth):
    """Assemble and render a single 2D slice for a given light direction."""
    # Compute light coefficients for the current direction
    light_coeffs = {}
    for l in range(order_M + 1):
        for m in range(-l, l + 1):
            light_coeffs[(l, m)] = sh_basis_value(l, m, light_dir)
            
    # Precomputed constants c'_l0 for diffuse max function
    c_prime = compute_c_prime_constants(order_M)
    
    # Assemble shaded slice in frequency domain
    shaded_slice_freq = zeros_like(T_sh[(0, 0)][:, :, slice_depth], dtype=complex)
    for l in range(order_M + 1):
        for m in range(-l, l + 1):
            # Extract k-th slice from precomputed volume
            T_slice = T_sh[(l, m)][:, :, slice_depth]
            # Multiply by light coefficient and constant, then sum
            shaded_slice_freq += T_slice * light_coeffs[(l, m)] * c_prime[l]
            
    # Scale by light intensity / pi
    shaded_slice_freq *= light_intensity / pi
    
    # Inverse Fourier transform to get spatial slice
    shaded_slice = ifft2d(shaded_slice_freq).real
    return shaded_slice
```

## Subtopics

### [Efficient multiple scattering in hair using spherical harmonics](9757-efficient-multiple-scattering-in-hair-using-spherical-harmon.md)
This method computes physically based multiple scattering in hair volumes by representing the incident scattered radiance field as spherical harmonic (SH) coefficients, allowing the complex scattering integral to be evaluated via a precomputed sparse matrix multiplication. It solves the high computational cost of directional multiple scattering by exploiting the smoothness of the indirect radiance distribution, reducing the per-ray shading cost from sampling-based integration to a fixed-size linear algebra operation. It differs from its parent [Spherical Harmonic Volume Shading](5946-spherical-harmonic-volume-shading.md) by specifically addressing the anisotropic, fiber-based scattering properties of hair and using a voxelized light-tracing approach to populate the SH coefficients, rather than relying on Fourier transforms or local basis approximations alone.

## Operating characteristics
- **Time Complexity:** The core shading operation is a linear combination of precomputed volumes [S1, unofficial][S2]. The cost is dominated by the number of harmonic planes sliced and summed [S1, unofficial][S2]. For $M=2$, 10 volumes are sliced and summed per frame [S1, unofficial][S2].
- **Memory Complexity:** Requires storing $O(M^2)$ 3D Fourier volumes of the normal components [S2]. For $M=2$, this is 9 volumes. Each complex Fourier volume requires 8 times the storage of the original byte-size data set [S2].
- **Measured Performance:**
    - Synthetic Sphere: 21 fps without depth cueing, 13 fps with depth cueing [S2].
    - UNC Brain: 5 fps without depth cueing, 3 fps with depth cueing [S2].
    - [S1, unofficial] reports 8 fps (no depth cueing) and 6 fps (with depth cueing) for the sphere, and notes that for constant light sources, a cubic illumination model can achieve 35 fps, which is a 5x improvement over the interactive SH method [S1, unofficial].
- **Strengths:**
    - Allows interactive relighting (changing light direction) without recomputing the 3D Fourier transform of the volume [S1, unofficial][S2].
    - Accurately models the $\max(N \cdot L, 0)$ non-linearity compared to hemispherical approximations [S1, unofficial][S2].
- **Limitations:**
    - High memory usage due to storing multiple Fourier volumes [S2].
    - Slower than simpler shading models (linear/cubic) due to the need to slice and sum more volumes (10 vs 2) [S1, unofficial][S2].
    - Normal estimation from volume gradients is inaccurate in noisy regions or flat areas [S2].

## Background
The method builds on Fourier Volume Rendering (FVR) and uses spherical harmonics to handle the non-linearity of the shading operation, as described in [1] and [8] (Ramamoorthi and Hanrahan, SIGGRAPH 2001) [S1, unofficial][S2]. It was introduced to address the lack of efficient illumination models in the Fourier domain, where lighting is essentially non-linear and traditionally required expensive recomputation upon light changes [S2]. The work is based on Ramamoorthi and Hanrahan's research on efficient representation for irradiance environment maps and the relationship between radiance and irradiance [S1, unofficial][S2].

## Sources
[S1] PDF version2-reza.fm - Scientific Computing and Imaging Institute, https://www.sci.utah.edu/~jmk/papers/others/vis02_forierVolumeShading.pdf, fetched 2026-10-27 (unofficial)
[S2] Shading For Fourier Volume Rendering, https://eprints.cs.univie.ac.at/5034/1/2002_-_shading_for_fourier.pdf, fetched 2026-10-27

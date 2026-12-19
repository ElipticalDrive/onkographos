# Gabor Kernel Fourier Transform

Also called: Fourier Transform of Gabor Kernel, Gabor Transform

## Overview
The Gabor Kernel Fourier Transform computes the analytical frequency-domain representation of a Gabor kernel, defined as a Gaussian envelope modulated by a sinusoidal carrier [S1]. This method provides the closed-form solution for the kernel's contribution in the Fourier domain, enabling efficient evaluation within Gabor Fields volumetric representations [S1]. It leverages the shift and modulation properties of the Fourier transform to decouple the Gaussian spread from the oscillatory frequency, allowing for precise control over orientation and scale in the frequency domain [G].

## How it works
**Inputs:**
- $\mu \in \mathbb{R}^3$: The center (mean) of the Gaussian envelope [S1].
- $\Sigma \in \mathbb{R}^{3 \times 3}$: The covariance matrix of the Gaussian envelope [S1].
- $\vec{\omega} \in \mathbb{R}^3$: The angular frequency vector (carrier wave direction and magnitude) [S1].
- $k \in \mathbb{R}^3$: The query angular frequency vector in the Fourier domain [S1].

**Outputs:**
- $\mathcal{F}\{g(x)\}(k) \in \mathbb{C}$: The complex value of the Fourier transform at frequency $k$ [S1].

**Data Structures:**
- Vectors $\mu, \vec{\omega}, k$ are stored as 3-element arrays of floats [G].
- Matrix $\Sigma$ is stored as a $3 \times 3$ array of floats [G].

**Steps:**
1. **Compute the Gaussian Envelope Transform:**
   Calculate the Fourier transform of the underlying Gaussian component $h(y)$ [S1]. The Fourier transform of a Gaussian with covariance $\Sigma$ is another Gaussian in the frequency domain:
   $$ \mathcal{F}\{h(y)\}(k) = \exp\left(-\frac{1}{2} k^T \Sigma k\right) \quad \text{[S1]} $$
   Here, $k^T \Sigma k$ is the quadratic form representing the Mahalanobis distance scaled by the covariance [G].

2. **Apply Modulation and Shift:**
   A Gabor kernel $g(x)$ is defined as the product of the Gaussian envelope and a complex exponential carrier $\cos(\vec{\omega}^T x)$ or $e^{i \vec{\omega}^T x}$ [G]. Using the modulation property of the Fourier transform, multiplication by $e^{i \vec{\omega}^T x}$ in the spatial domain corresponds to a shift in the frequency domain [G]. The real-valued Gabor kernel (cosine-modulated) results in two shifted Gaussians in the frequency domain, centered at $+\vec{\omega}$ and $-\vec{\omega}$ [G].
   
   The final analytical form is:
   $$ \mathcal{F}\{g(x)\}(k) = \frac{1}{2} e^{-ik^T \mu} \left[ \exp\left(-\frac{1}{2} (k-\vec{\omega})^T \Sigma (k-\vec{\omega})\right) + \exp\left(-\frac{1}{2} (k+\vec{\omega})^T \Sigma (k+\vec{\omega})\right) \right] \quad \text{[S1]} $$
   
   Where:
   - $e^{-ik^T \mu}$ accounts for the spatial shift $\mu$ (phase factor) [G].
   - The two exponential terms represent the Gaussian lobes centered at $\vec{\omega}$ and $-\vec{\omega}$ [G].

**Discretization for Implementation:**
When implementing this within a discrete grid-based renderer (e.g., for LOD or filtering), the continuous Fourier transform must be related to the Discrete Fourier Transform (DFT) [S1].

1. **Define Grid Parameters:**
   - Grid dimensions: $N_x, N_y, N_z$ [S1].
   - Physical domain: $[a, b]^3$ [S1].
   - Uniform sample spacing volume: $\Delta V = \Delta x \Delta y \Delta z = \frac{(b-a)^3}{N_x N_y N_z}$ [S1].

2. **Relate Cycles to Angular Frequency:**
   Let $\xi$ be the frequency in cycles per unit length [S1]. The angular frequency $k$ is related by:
   $$ k = 2\pi \xi \quad \text{[S1]} $$

3. **Approximate Continuous FT via Riemann Sum:**
   The continuous Fourier integral is approximated by a sum over the discrete grid points $\mathbf{r}_{n,m,l}$:
   $$ \int_{[a,b]^3} f(\mathbf{r}) e^{-2\pi i \xi^T \mathbf{r}} d\mathbf{r} \approx \Delta V \sum_{n=0}^{N_x-1} \sum_{m=0}^{N_y-1} \sum_{l=0}^{N_z-1} f(\mathbf{r}_{n,m,l}) e^{-2\pi i \xi^T \mathbf{r}_{n,m,l}} \quad \text{[S1]} $$

4. **Map to DFT Indices:**
   The standard unnormalized 3D DFT is defined as:
   $$ F_{\text{DFT}}[p, q, r] = \sum_{n=0}^{N_x-1} \sum_{m=0}^{N_y-1} \sum_{l=0}^{N_z-1} f(\mathbf{r}_{n,m,l}) e^{-2\pi i \left( \frac{pn}{N_x} + \frac{qm}{N_y} + \frac{rl}{N_z} \right)} \quad \text{[S1]} $$
   
   By equating the exponents, we find the relationship between spatial coordinates and DFT indices:
   $$ \xi^T \mathbf{r}_{n,m,l} = \frac{pn}{N_x} + \frac{qm}{N_y} + \frac{rl}{N_z} \quad \text{[S1]} $$
   
   This implies that the frequency components $\xi$ corresponding to DFT indices $[p, q, r]$ are:
   $$ \xi_p = \frac{p}{N_x \Delta x}, \quad \xi_q = \frac{q}{N_y \Delta y}, \quad \xi_r = \frac{r}{N_z \Delta z} \quad \text{[S1]} $$
   for $p=0,\dots,N_x-1$, etc. [S1].

5. **Final Discrete Relation:**
   Combining the Riemann sum and DFT definitions:
   $$ F_{\text{cont}}(2\pi \xi) \approx \Delta V F_{\text{DFT}}[p, q, r] \quad \text{[S1]} $$
   
   To evaluate the analytical Gabor Fourier transform at the discrete grid frequencies, solve for the DFT value:
   $$ F_{\text{DFT}}[p, q, r] = \frac{1}{\Delta V} F_{\text{cont}}(k_x = 2\pi \xi_p, k_y = 2\pi \xi_q, k_z = 2\pi \xi_r) \quad \text{[S1]} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gabor_kernel_fourier_transform(k, mu, Sigma, omega):
    """
    Computes the analytical Fourier transform of a Gabor kernel at frequency k.
    
    Args:
        k (np.array): Angular frequency vector [kx, ky, kz].
        mu (np.array): Gaussian center [mx, my, mz].
        Sigma (np.array): 3x3 Covariance matrix of the Gaussian envelope.
        omega (np.array): Angular frequency vector of the carrier [wx, wy, wz].
        
    Returns:
        complex: The value of the Fourier transform.
    """
    # 1. Phase shift due to mean mu: exp(-i * k^T * mu)
    phase_shift = np.exp(-1j * np.dot(k, mu))
    
    # 2. Gaussian term centered at +omega: exp(-0.5 * (k - omega)^T * Sigma * (k - omega))
    diff_pos = k - omega
    gauss_pos = np.exp(-0.5 * np.dot(diff_pos, np.dot(Sigma, diff_pos)))
    
    # 3. Gaussian term centered at -omega: exp(-0.5 * (k + omega)^T * Sigma * (k + omega))
    diff_neg = k + omega
    gauss_neg = np.exp(-0.5 * np.dot(diff_neg, np.dot(Sigma, diff_neg)))
    
    # 4. Combine: 0.5 * phase_shift * (gauss_pos + gauss_neg)
    result = 0.5 * phase_shift * (gauss_pos + gauss_neg)
    
    return result

def continuous_to_dft_scaling(Nx, Ny, Nz, domain_size):
    """
    Computes the scaling factor 1/Delta V to convert analytical FT to DFT values.
    
    Args:
        Nx, Ny, Nz (int): Grid dimensions.
        domain_size (float): Size of the cubic domain [a, b]^3 (b-a).
        
    Returns:
        float: The scaling factor 1/Delta V.
    """
    # Delta V = (b-a)^3 / (Nx * Ny * Nz)
    delta_v = (domain_size ** 3) / (Nx * Ny * Nz)
    return 1.0 / delta_v
```

**Parameters:**
- $\Sigma$: Controls the spatial spread and anisotropy. Typical values depend on the desired LOD level; larger $\Sigma$ implies smoother, lower-frequency components [S1].
- $\vec{\omega}$: Controls the oscillation frequency and orientation. Magnitude $|\vec{\omega}|$ determines the wavelength [G].
- $\Delta V$: Determined by the grid resolution and physical bounds [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The exponential terms can underflow if the distance between $k$ and $\pm \vec{\omega}$ is large relative to the spread defined by $\Sigma$. Use log-space arithmetic if necessary for stability [G].
- **Boundary Conditions:** The analytical formula assumes an infinite domain. When mapping to a finite grid via DFT, aliasing may occur if the Gabor kernel's spatial extent exceeds the grid boundaries or if the frequency content exceeds the Nyquist limit [G].

## Subtopics

### Halo Artifact Mitigation via Frequency Filtering Limits
This variant addresses density halo artifacts that arise when the base Gaussian layer (zero-frequency Gabor kernels) is filtered with an extreme sigma [S1]. The extreme smoothness increases the spatial span of the base layer, causing higher-frequency residuals to struggle with sharp edge recovery, resulting in a shallow density halo [S1]. Removing these halos requires significantly more residual primitives, which strains performance and model compactness [S1]. This imposes a practical limit on the amount of filtering that can be efficiently modeled [S1].

## Operating characteristics
- **Time Complexity:** Evaluating the analytical formula is $O(1)$ per frequency point, dominated by matrix-vector multiplications [G]. Computing the full DFT via FFT is $O(N \log N)$ where $N = N_x N_y N_z$ [G].
- **Memory Complexity:** $O(N)$ to store the grid data. The analytical parameters ($\mu, \Sigma, \omega$) are $O(1)$ per kernel [G].
- **Strengths:** Provides exact frequency-domain representation, enabling precise LOD control and orientation selectivity [S1]. Avoids numerical integration errors associated with spatial convolution [G].
- **Limitations:** The analytical form is only valid for ideal Gabor kernels. Discretization errors (aliasing) occur if the kernel is not band-limited relative to the grid [G]. Halo artifacts may require additional primitives to correct, increasing memory usage [S1].
- **When to use:** When precise frequency control is required, such as in LOD systems or orientation-selective rendering [S1].
- **When not to use:** For highly irregular or non-Gaussian density distributions where the Gabor assumption breaks down [G]. If computational resources are extremely limited and only a coarse approximation is needed [G].

## Background
Gabor Fields were introduced as a new volumetric kernel mixture that offers continuous frequency control by being tightly parameterized in the frequency domain [S1]. This makes them particularly suitable for Level-of-Detail (LOD) applications in volume rendering [S1]. The method includes analytical estimators for the kernels and a specialized hierarchical regression technique [S1]. The Gabor Kernel Fourier Transform is a core component of this framework, allowing the system to leverage the properties of Gabor functions for efficient rendering [S1]. The work highlights the ability to naturally model orientation-selective features and manage frequency content through the Gaussian and Gabor kernel mixtures [S1].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27

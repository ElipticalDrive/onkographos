# 3D Wavelet Construction via Tensor Product

Also called: Separable 3D Wavelet Construction, Tensor Product Wavelet Construction

## Overview
This method constructs a multiresolution analysis for three-dimensional functions by extending 1D scaling and wavelet functions into 3D space using the tensor product [S1, unofficial]. It represents volumetric data by decomposing $L^2(\mathbb{R}^3)$ into a direct sum of approximation and detail subspaces [S1, unofficial]. It differs from non-separable 3D wavelets by relying on the separability of the basis functions, which allows the use of efficient 1D filter cascades for computation [S1, unofficial].

## How it works
**Inputs:** A 3D volumetric function $f(x, y, z) \in L^2(\mathbb{R}^3)$, the 1D scaling function $\phi$ and wavelet function $\psi$, and the resolution level $m$ [S1, unofficial].

**Outputs:** Coefficients for the approximation subspace $V_m^3$ and the detail subspaces $U_m^{3,i}$ for $i=1..7$ [S1, unofficial].

**Data Structures:**
The basis functions are defined on a 3D grid indexed by integers $p, q, r \in \mathbf{Z}$ [S1, unofficial].
1.  **Approximation Basis:** $\phi_{mpqr}^3$
2.  **Detail Basis:** $\psi_{mpqr}^{3,i}$ for $i \in \{1, \dots, 7\}$ [S1, unofficial].

**Formulas:**
The scaling functions at resolution level $m$ span the subspace $V_m^3$ [S1, unofficial]:
$$
\phi_{mpqr}^3(x, y, z) := 2^{-\frac{3m}{2}} \phi(2^{-m}x - p) \phi(2^{-m}y - q) \phi(2^{-m}z - r)
$$
where $m, p, q, r \in \mathbf{Z}$ [S1, unofficial].

The complement subspace $U_m^3$ of $V_m^3$ in $V_{m-1}^3$ is spanned by 7 separable wavelet functions [S1, unofficial]. These are formed by replacing one or more $\phi$ terms in the tensor product with $\psi$ [S1, unofficial]:
$$
\begin{aligned}
\psi_{mpqr}^{3,1}(x, y, z) &:= 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\phi(2^{-m}y - q)\psi(2^{-m}z - r) \\
\psi_{mpqr}^{3,2}(x, y, z) &:= 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\psi(2^{-m}y - q)\phi(2^{-m}z - r) \\
\psi_{mpqr}^{3,3}(x, y, z) &:= 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\psi(2^{-m}y - q)\psi(2^{-m}z - r) \\
\psi_{mpqr}^{3,4}(x, y, z) &:= 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\phi(2^{-m}y - q)\phi(2^{-m}z - r) \\
\psi_{mpqr}^{3,5}(x, y, z) &:= 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\phi(2^{-m}y - q)\psi(2^{-m}z - r) \\
\psi_{mpqr}^{3,6}(x, y, z) &:= 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\psi(2^{-m}y - q)\phi(2^{-m}z - r) \\
\psi_{mpqr}^{3,7}(x, y, z) &:= 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\psi(2^{-m}y - q)\psi(2^{-m}z - r)
\end{aligned}
$$
The full space is the direct sum of all detail spaces [S1, unofficial]:
$$
\bigoplus_{\substack{m \in \mathbf{Z} \\ 1 \leq i \leq 7}} \mathbf{U}_m^{3,i} = L^2(\mathbb{R}^3)
$$

**Decomposition Steps:**
1. For semi-orthogonal systems, decomposition requires dual functions $\tilde{\phi}$ and $\tilde{\psi}$ [S1, unofficial].
2. The approximation projection $\mathcal{P}$ and detail projection $\mathcal{Q}$ are computed as [S1, unofficial]:
$$
\mathcal{P}_{\phi_m^3} f(x) = \sum_{p,q,r} \langle f, \phi_{mpqr}^3 \rangle \tilde{\phi}_{mpqr} = \sum_{p,q,r} \langle f, \tilde{\phi}_{mpqr}^3 \rangle \phi_{mpqr}^3
$$
$$
\mathcal{Q}_{\psi_m^{3,i}} f(x) = \sum_{p,q,r} \langle f, \psi_{mpqr}^{3,i} \rangle \tilde{\psi}_{mpqr}^{3,i} = \sum_{p,q,r} \langle f, \tilde{\psi}_{mpqr}^{3,i} \rangle \psi_{mpqr}^{3,i}
$$
3. In the orthonormal case, primary and dual functions are identical [S1, unofficial].
4. Inner products for wavelet decomposition are computed using quadrature mirror pair filter cascades [S1, unofficial]. This leverages the separability to apply 1D filters along each axis sequentially [S1, unofficial].

**Parameters:** Not given in the sources [S1, unofficial].

**Edge cases and pitfalls:** Not given in the sources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompose_3d_volume(volume, scale_m, phi_1d, psi_1d, tilde_phi_1d, tilde_psi_1d):
    """
    Decomposes a 3D volume into approximation and detail coefficients using 
    tensor product wavelets and filter cascades.
    
    Args:
        volume: 3D array of function samples f(x,y,z).
        scale_m: Resolution level m.
        phi_1d: 1D scaling function filter coefficients.
        psi_1d: 1D wavelet function filter coefficients.
        tilde_phi_1d: 1D dual scaling function filter coefficients.
        tilde_psi_1d: 1D dual wavelet function filter coefficients.
        
    Returns:
        approx_coeffs: 3D array of approximation coefficients.
        detail_coeffs: List of 7 3D arrays of detail coefficients.
    """
    # Step 1: Compute approximation coefficients by applying dual scaling filter along each axis
    temp_x = convolve_1d(volume, tilde_phi_1d, axis=0)
    temp_xy = convolve_1d(temp_x, tilde_phi_1d, axis=1)
    approx_coeffs = convolve_1d(temp_xy, tilde_phi_1d, axis=2)
    
    # Initialize detail coefficients storage
    detail_coeffs = [None] * 7
    
    # Channel 1: (phi, phi, psi) -> dual filters: phi, phi, psi
    temp_x_1 = convolve_1d(volume, tilde_phi_1d, axis=0)
    temp_xy_1 = convolve_1d(temp_x_1, tilde_phi_1d, axis=1)
    detail_coeffs[0] = convolve_1d(temp_xy_1, tilde_psi_1d, axis=2)
    
    # Channel 2: (phi, psi, phi) -> dual filters: phi, psi, phi
    temp_x_2 = convolve_1d(volume, tilde_phi_1d, axis=0)
    temp_xy_2 = convolve_1d(temp_x_2, tilde_psi_1d, axis=1)
    detail_coeffs[1] = convolve_1d(temp_xy_2, tilde_phi_1d, axis=2)
    
    # Channel 3: (phi, psi, psi) -> dual filters: phi, psi, psi
    temp_x_3 = convolve_1d(volume, tilde_phi_1d, axis=0)
    temp_xy_3 = convolve_1d(temp_x_3, tilde_psi_1d, axis=1)
    detail_coeffs[2] = convolve_1d(temp_xy_3, tilde_psi_1d, axis=2)
    
    # Channel 4: (psi, phi, phi) -> dual filters: psi, phi, phi
    temp_x_4 = convolve_1d(volume, tilde_psi_1d, axis=0)
    temp_xy_4 = convolve_1d(temp_x_4, tilde_phi_1d, axis=1)
    detail_coeffs[3] = convolve_1d(temp_xy_4, tilde_phi_1d, axis=2)
    
    # Channel 5: (psi, phi, psi) -> dual filters: psi, phi, psi
    temp_x_5 = convolve_1d(volume, tilde_psi_1d, axis=0)
    temp_xy_5 = convolve_1d(temp_x_5, tilde_phi_1d, axis=1)
    detail_coeffs[4] = convolve_1d(temp_xy_5, tilde_psi_1d, axis=2)
    
    # Channel 6: (psi, psi, phi) -> dual filters: psi, psi, phi
    temp_x_6 = convolve_1d(volume, tilde_psi_1d, axis=0)
    temp_xy_6 = convolve_1d(temp_x_6, tilde_psi_1d, axis=1)
    detail_coeffs[5] = convolve_1d(temp_xy_6, tilde_phi_1d, axis=2)
    
    # Channel 7: (psi, psi, psi) -> dual filters: psi, psi, psi
    temp_x_7 = convolve_1d(volume, tilde_psi_1d, axis=0)
    temp_xy_7 = convolve_1d(temp_x_7, tilde_psi_1d, axis=1)
    detail_coeffs[6] = convolve_1d(temp_xy_7, tilde_psi_1d, axis=2)
    
    # Note: Downsampling by 2 is standard after filtering but not specified in the sources.
    
    return approx_coeffs, detail_coeffs

def convolve_1d(volume, kernel, axis):
    """
    Applies a 1D convolution along the specified axis of a 3D volume.
    Uses zero-padding for boundary conditions [G].
    """
    x_dim, y_dim, z_dim = volume.shape
    k_len = len(kernel)
    half_k = k_len // 2
    output = [[[0.0]*z_dim for _ in range(y_dim)] for _ in range(x_dim)]
    
    for i in range(x_dim):
        for j in range(y_dim):
            for k in range(z_dim):
                acc = 0.0
                for l in range(k_len):
                    if axis == 0:
                        ni, nj, nk = i - half_k + l, j, k
                    elif axis == 1:
                        ni, nj, nk = i, j - half_k + l, k
                    else:
                        ni, nj, nk = i, j, k - half_k + l
                    if 0 <= ni < x_dim and 0 <= nj < y_dim and 0 <= nk < z_dim:
                        acc += volume[ni][nj][nk] * kernel[l]
                output[i][j][k] = acc
    return output
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial]. The separability allows 3D convolution to be decomposed into three 1D convolutions [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial]. The detail subspaces add overhead proportional to the number of coefficients [S1, unofficial].
*   **Strengths:** Separability simplifies implementation and computation [S1, unofficial]. Efficient filter banks exist for B-spline wavelets [S1, unofficial].
*   **Limitations:** Semi-orthogonality requires dual functions for decomposition [S1, unofficial]. The dual functions do not have compact support but exhibit fast exponential decay [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].

## Background
The method is based on the tensor product approach for constructing wavelets in higher dimensions, introduced in the context of multiresolution analysis for $L^2(\mathbb{R}^3)$ [S1, unofficial]. It builds on the mathematical foundations of Mallat's multiresolution analysis [S1, unofficial]. The specific use of cardinal B-spline wavelets leverages their semi-orthogonal properties, making them suitable for computer graphics applications like volume rendering [S1, unofficial].

## Sources
[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)

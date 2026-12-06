# 3D Wavelet Construction via Tensor Product

Also called: Separable 3D Wavelet Construction, Tensor Product Wavelet Construction

## Overview
This method constructs a multiresolution analysis (MRA) for three-dimensional functions by extending one-dimensional cardinal B-spline wavelets into 3D space using the tensor product [S1, unofficial]. It solves the problem of representing volumetric data in a hierarchical basis that allows for decomposition and reconstruction [S1, unofficial]. It differs from non-separable 3D wavelets by relying on the direct product of 1D scaling and wavelet functions, resulting in a basis that is separable along the x, y, and z axes [S1, unofficial]. This approach builds on [Cardinal B-spline wavelets](11756-cardinal-b-spline-wavelets.md) [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A 1D scaling function $\phi$ and a 1D wavelet function $\psi$ (typically cardinal B-splines of order $j$) [S1, unofficial].
*   **Output:** A set of 3D scaling functions $\phi_{mpqr}^3$ spanning approximation subspaces $V_m^3$, and 7 sets of 3D wavelet functions $\psi_{mpqr}^{3,i}$ spanning detail subspaces $U_m^{3,i}$ for $i \in \{1, \dots, 7\}$ [S1, unofficial].

### Data Structures
The method relies on the mathematical definition of the basis functions rather than a specific binary data layout [S1, unofficial]. For implementation, the coefficients for the 1D basis functions ($\phi$ and $\psi$) must be stored [S1, unofficial].
*   **1D Coefficients:** Arrays representing the filter taps or analytic samples of $\phi^{[j]}$ and $\psi^{[j]}$ [S1, unofficial].
*   **3D Basis Representation:** The 3D functions are not stored as dense 3D arrays but are defined by the tensor product of 1D components [S1, unofficial].

### Formulas and Definitions

**1. 3D Scaling Functions**
The scaling functions at resolution level $m$ are defined as the tensor product of three 1D scaling functions:
$$ \phi_{mpqr}^3(x, y, z) := 2^{-\frac{3m}{2}} \phi(2^{-m}x - p) \phi(2^{-m}y - q) \phi(2^{-m}z - r) $$
where $m, p, q, r \in \mathbf{Z}$ [S1, unofficial]. These functions span the subspace $V_m^3 \subset L^2(\mathbb{R}^3)$ [S1, unofficial].

**2. 3D Wavelet Functions (Detail Subspaces)**
The complement subspace $U_m^3$ of $V_m^3$ in $V_{m-1}^3$ is spanned by 7 separable wavelet functions [S1, unofficial]. These are formed by replacing one or more $\phi$ terms in the tensor product with $\psi$ [S1, unofficial]. The 7 functions are:
1.  $\psi_{mpqr}^{3,1}(x, y, z) := 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\phi(2^{-m}y - q)\psi(2^{-m}z - r)$
2.  $\psi_{mpqr}^{3,2}(x, y, z) := 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\psi(2^{-m}y - q)\phi(2^{-m}z - r)$
3.  $\psi_{mpqr}^{3,3}(x, y, z) := 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\psi(2^{-m}y - q)\psi(2^{-m}z - r)$
4.  $\psi_{mpqr}^{3,4}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\phi(2^{-m}y - q)\phi(2^{-m}z - r)$
5.  $\psi_{mpqr}^{3,5}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\psi(2^{-m}y - q)\phi(2^{-m}z - r)$
6.  $\psi_{mpqr}^{3,6}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\phi(2^{-m}y - q)\psi(2^{-m}z - r)$
7.  $\psi_{mpqr}^{3,7}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\psi(2^{-m}y - q)\psi(2^{-m}z - r)$

The full space $L^2(\mathbb{R}^3)$ is the direct sum of all detail spaces:
$$ \bigoplus_{\substack{m \in \mathbf{Z} \\ 1 \leq i \leq 7}} \mathbf{U}_m^{3,i} = L^2(\mathbb{R}^3) $$
where $\mathbf{U}_m^{3,i}$ is the closure of the span of $\psi_{mpqr}^{3,i}$ [S1, unofficial].

**3. Projection Operators (Decomposition and Reconstruction)**
For semi-orthogonal systems, primary functions ($\phi, \psi$) and dual functions ($\tilde{\phi}, \tilde{\psi}$) are used [S1, unofficial].
*   **Approximation Projection:**
    $$ \mathcal{P}_{\phi_m^3} f(x) = \sum_{p,q,r} \langle f, \phi_{mpqr}^3 \rangle \tilde{\phi}_{mpqr}^3 = \sum_{p,q,r} \langle f, \tilde{\phi}_{mpqr}^3 \rangle \phi_{mpqr}^3 $$
*   **Detail Projection:**
    $$ \mathcal{Q}_{\psi_m^{3,i}} f(x) = \sum_{p,q,r} \langle f, \psi_{mpqr}^{3,i} \rangle \tilde{\psi}_{mpqr}^{3,i} = \sum_{p,q,r} \langle f, \tilde{\psi}_{mpqr}^{3,i} \rangle \psi_{mpqr}^{3,i} $$
In the orthonormal case, primary and dual functions are identical ($\tilde{\phi}=\phi, \tilde{\psi}=\psi$) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tensor_product_3d_wavelet_basis(phi_1d, psi_1d, m, p, q, r):
    """
    Constructs the 7 3D wavelet functions and 1 3D scaling function 
    at resolution level m and indices p, q, r using tensor products.
    """
    scale_factor = 2.0 ** (-1.5 * m)
    def eval_phi_x(x_val): return phi_1d(2**(-m) * x_val - p)
    def eval_psi_x(x_val): return psi_1d(2**(-m) * x_val - p)
    def eval_phi_y(y_val): return phi_1d(2**(-m) * y_val - q)
    def eval_psi_y(y_val): return psi_1d(2**(-m) * y_val - q)
    def eval_phi_z(z_val): return phi_1d(2**(-m) * z_val - r)
    def eval_psi_z(z_val): return psi_1d(2**(-m) * z_val - r)
    def phi_3d(x, y, z): return scale_factor * eval_phi_x(x) * eval_phi_y(y) * eval_phi_z(z)
    psi_3d_list = [None] * 7
    psi_3d_list[0] = lambda x, y, z: scale_factor * eval_phi_x(x) * eval_phi_y(y) * eval_psi_z(z)
    psi_3d_list[1] = lambda x, y, z: scale_factor * eval_phi_x(x) * eval_psi_y(y) * eval_phi_z(z)
    psi_3d_list[2] = lambda x, y, z: scale_factor * eval_phi_x(x) * eval_psi_y(y) * eval_psi_z(z)
    psi_3d_list[3] = lambda x, y, z: scale_factor * eval_psi_x(x) * eval_phi_y(y) * eval_phi_z(z)
    psi_3d_list[4] = lambda x, y, z: scale_factor * eval_psi_x(x) * eval_psi_y(y) * eval_phi_z(z)
    psi_3d_list[5] = lambda x, y, z: scale_factor * eval_psi_x(x) * eval_phi_y(y) * eval_psi_z(z)
    psi_3d_list[6] = lambda x, y, z: scale_factor * eval_psi_x(x) * eval_psi_y(y) * eval_psi_z(z)
    return phi_3d, psi_3d_list

def decompose_volume_f(f_3d, phi_1d, psi_1d, tilde_phi_1d, tilde_psi_1d, m):
    """
    Computes the projection coefficients for a 3D function f using 
    the tensor product basis. Inner products are computed using 
    quadrature mirror pair filter cascades [S1, unofficial].
    """
    approx_coeffs = separable_convolve_and_subsample(f_3d, phi_1d, tilde_phi_1d, m)
    detail_coeffs = {}
    for i in range(1, 8):
        detail_coeffs[i] = separable_convolve_and_subsample_variant(f_3d, phi_1d, psi_1d, tilde_phi_1d, tilde_psi_1d, m, i)
    return approx_coeffs, detail_coeffs

def separable_convolve_and_subsample(volume, phi_1d, tilde_phi_1d, m):
    temp_x = convolve_1d(volume, phi_1d, axis=0)
    temp_y = convolve_1d(temp_x, phi_1d, axis=1)
    temp_z = convolve_1d(temp_y, phi_1d, axis=2)
    coeff_x = convolve_1d(temp_z, tilde_phi_1d, axis=0)
    coeff_y = convolve_1d(coeff_x, tilde_phi_1d, axis=1)
    coeffs = convolve_1d(coeff_y, tilde_phi_1d, axis=2)
    return subsample_3d(coeffs, m)

def separable_convolve_and_subsample_variant(volume, phi_1d, psi_1d, tilde_phi_1d, tilde_psi_1d, m, wavelet_index):
    if wavelet_index == 1: fx, fy, fz = phi_1d, phi_1d, psi_1d
    elif wavelet_index == 2: fx, fy, fz = phi_1d, psi_1d, phi_1d
    elif wavelet_index == 3: fx, fy, fz = phi_1d, psi_1d, psi_1d
    elif wavelet_index == 4: fx, fy, fz = psi_1d, phi_1d, phi_1d
    elif wavelet_index == 5: fx, fy, fz = psi_1d, psi_1d, phi_1d
    elif wavelet_index == 6: fx, fy, fz = psi_1d, phi_1d, psi_1d
    else: fx, fy, fz = psi_1d, psi_1d, psi_1d
    temp_x = convolve_1d(volume, fx, axis=0)
    temp_y = convolve_1d(temp_x, fy, axis=1)
    temp_z = convolve_1d(temp_y, fz, axis=2)
    dfx = tilde_phi_1d if fx == phi_1d else tilde_psi_1d
    dfy = tilde_phi_1d if fy == phi_1d else tilde_psi_1d
    dfz = tilde_phi_1d if fz == phi_1d else tilde_psi_1d
    coeff_x = convolve_1d(temp_z, dfz, axis=2)
    coeff_y = convolve_1d(coeff_x, dfy, axis=1)
    coeffs = convolve_1d(coeff_y, dfx, axis=0)
    return subsample_3d(coeffs, m)

def convolve_1d(volume, filter_func, axis):
    # Standard 1D convolution along the specified axis
    # Exact filter taps are not provided in the sources.
    pass

def subsample_3d(volume, m):
    # Downsample by 2^m along all axes
    # Implementation details are not provided in the sources.
    pass
```

### Parameters
*   **Resolution Level ($m$):** Integer. Controls the scale of the basis functions [S1, unofficial].
*   **Indices ($p, q, r$):** Integers. Control the spatial translation of the basis functions [S1, unofficial].
*   **Dual Functions:** Required for semi-orthogonal systems [S1, unofficial]. The dual functions $\tilde{\phi}$ and $\tilde{\psi}$ have global support even if the primary functions have local support [S1, unofficial].

### Edge Cases and Pitfalls
*   **Semi-orthogonality:** If the basis is semi-orthogonal (not orthonormal), the dual functions must be used for projection [S1, unofficial].
*   **Support:** While the primary wavelets have strict local support, their dual counterparts have global support [S1, unofficial].
*   **Boundary Conditions:** The tensor product construction assumes the domain is $\mathbb{R}^3$ [S1, unofficial]. For finite volumes, boundary handling (extension, truncation, or periodic) must be defined, which is not specified in the core mathematical definition [S1, unofficial].

## Operating characteristics

*   **Time Complexity:** The decomposition and reconstruction can be performed in $O(N)$ time using quadrature mirror pair filter cascades, where $N$ is the number of voxels, due to the separability of the basis [S1, unofficial].
*   **Memory Complexity:** The storage requirement is proportional to the number of coefficients, which is $O(N)$ for the full resolution [S1, unofficial]. The hierarchical structure allows for compression by discarding small detail coefficients [S1, unofficial].
*   **Strengths:**
    *   **Separability:** The 3D operations decompose into three 1D operations, simplifying implementation and optimization [S1, unofficial].
    *   **Local Support:** The primary basis functions have strict local support, which is beneficial for localized features and sparse representations [S1, unofficial].
    *   **Smoothness:** Cardinal B-splines provide smooth basis functions with good frequency localization [S1, unofficial].
*   **Limitations:**
    *   **Dual Support:** The global support of dual functions in semi-orthogonal systems can complicate fast implementations if not carefully managed [S1, unofficial].
    *   **Anisotropy:** The basis is aligned with the coordinate axes [S1, unofficial]. It may not capture directional features as efficiently as non-separable or directional wavelets [S1, unofficial].
*   **When to Use:** Suitable for volumetric data where separability is advantageous, such as in multiresolution ray tracing or compression, and when the data exhibits smoothness consistent with B-spline approximations [S1, unofficial].
*   **When Not to Use:** When directional features are dominant and non-separable wavelets would provide better sparsity, or when strict orthogonality is required and the dual function complexity is prohibitive [S1, unofficial].

## Background

This method is based on the extension of 1D wavelet theory to 3D using tensor products, a standard technique in wavelet analysis [S1, unofficial]. The specific application to cardinal B-spline wavelets for volume rendering is detailed in the context of ray-tracing multiresolution B-spline volumes [S1, unofficial]. The mathematical foundations rely on the multiresolution analysis (MRA) of $L^2(\mathbb{R}^3)$ established by Mallat [S1, unofficial]. The use of semi-orthogonal B-spline wavelets allows for analytic expressions of the basis functions and their duals, facilitating efficient computation [S1, unofficial].

## Sources

[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)

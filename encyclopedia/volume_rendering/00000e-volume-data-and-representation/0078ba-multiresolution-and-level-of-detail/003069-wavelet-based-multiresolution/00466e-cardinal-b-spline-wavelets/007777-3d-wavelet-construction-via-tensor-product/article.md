# 3D Wavelet Construction via Tensor Product

Also called: Separable 3D Wavelet Construction, Tensor Product Wavelet Construction

## Overview
This method constructs 3D wavelet bases by taking the tensor product of 1D scaling functions $\phi$ and wavelets $\psi$ [S1, unofficial]. It extends 1D multiresolution analysis to three dimensions while preserving the semi-orthogonality of the parent basis [S1, unofficial]. It uses 7 distinct separable detail subspaces to capture directional information [S1, unofficial].

## How it works

### Inputs and Outputs
- **Input:** A 3D scalar field $f(x, y, z) \in L^2(\mathbb{R}^3)$ and a 1D cardinal B-spline wavelet system defined by order $j$ [S1, unofficial].
- **Output:** Wavelet coefficients for the approximation subspace $V_m^3$ and 7 detail subspaces $U_m^{3,i}$ for $i=1 \dots 7$ [S1, unofficial].

### Data Structures
Not given in the sources.

### Mathematical Construction

**1. Scaling Function Basis**
The 3D scaling function at resolution level $m$ is defined as the tensor product of three 1D scaling functions [S1, unofficial]:
$$
\phi_{mpqr}^3(x, y, z) := 2^{-\frac{3m}{2}} \phi(2^{-m}x - p) \phi(2^{-m}y - q) \phi(2^{-m}z - r)
$$
where $m, p, q, r \in \mathbf{Z}$ [S1, unofficial]. These functions span the approximation subspace $V_m^3 \subset L^2(\mathbb{R}^3)$ [S1, unofficial].

**2. Wavelet Basis Functions**
The detail subspace $U_m^3$ is the orthogonal complement of $V_m^3$ in $V_{m-1}^3$ [S1, unofficial]. It is spanned by 7 separable wavelet functions $\psi_{mpqr}^{3,i}$, formed by replacing one or more $\phi$ terms in the tensor product with the 1D wavelet $\psi$ [S1, unofficial]. The 7 functions are:

1. $\psi_{mpqr}^{3,1}(x, y, z) := 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\phi(2^{-m}y - q)\psi(2^{-m}z - r)$ [S1, unofficial]
2. $\psi_{mpqr}^{3,2}(x, y, z) := 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\psi(2^{-m}y - q)\phi(2^{-m}z - r)$ [S1, unofficial]
3. $\psi_{mpqr}^{3,3}(x, y, z) := 2^{-\frac{3m}{2}}\phi(2^{-m}x - p)\psi(2^{-m}y - q)\psi(2^{-m}z - r)$ [S1, unofficial]
4. $\psi_{mpqr}^{3,4}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\phi(2^{-m}y - q)\phi(2^{-m}z - r)$ [S1, unofficial]
5. $\psi_{mpqr}^{3,5}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\psi(2^{-m}y - q)\phi(2^{-m}z - r)$ [S1, unofficial]
6. $\psi_{mpqr}^{3,6}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\phi(2^{-m}y - q)\psi(2^{-m}z - r)$ [S1, unofficial]
7. $\psi_{mpqr}^{3,7}(x, y, z) := 2^{-\frac{3m}{2}}\psi(2^{-m}x - p)\psi(2^{-m}y - q)\psi(2^{-m}z - r)$ [S1, unofficial]

The full space decomposes as $\bigoplus_{m \in \mathbf{Z}, 1 \leq i \leq 7} \mathbf{U}_m^{3,i} = L^2(\mathbb{R}^3)$ [S1, unofficial].

**3. Projection and Decomposition**
Since cardinal B-spline wavelets are semi-orthogonal, decomposition requires dual functions $\tilde{\phi}$ and $\tilde{\psi}$ [S1, unofficial]. The approximation projection $\mathcal{P}$ and detail projection $\mathcal{Q}$ are defined as:

$$
\mathcal{P}_{\phi_m^3} f(x) = \sum_{p,q,r} \langle f, \phi_{mpqr}^3 \rangle \tilde{\phi}_{mpqr}^3 = \sum_{p,q,r} \langle f, \tilde{\phi}_{mpqr}^3 \rangle \phi_{mpqr}^3
$$

$$
\mathcal{Q}_{\psi_m^{3,i}} f(x) = \sum_{p,q,r} \langle f, \psi_{mpqr}^{3,i} \rangle \tilde{\psi}_{mpqr}^{3,i} = \sum_{p,q,r} \langle f, \tilde{\psi}_{mpqr}^{3,i} \rangle \psi_{mpqr}^{3,i}
$$

The coefficients are the inner products $\langle f, \phi_{mpqr}^3 \rangle$ and $\langle f, \psi_{mpqr}^{3,i} \rangle$ [S1, unofficial].

### Algorithm: Fast Decomposition
Inner products are computed efficiently using quadrature mirror pair (QMF) filter cascades [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompose_3d_tensor(volume, filters_1d):
    """
    Decomposes a 3D volume into approximation and 7 detail subspaces
    using separable 1D filters derived from the cardinal B-spline wavelet.
    
    Args:
        volume: 3D array of shape (Nx, Ny, Nz)
        filters_1d: Tuple of 4 1D arrays (h, g, h_tilde, g_tilde)
    Returns:
        approx: 3D array of approximation coefficients
        details: List of 7 3D arrays of detail coefficients
    """
    h, g, _, _ = filters_1d
    # Step 1: Apply 1D filters along X axis and downsample
    x_approx = downsample(convolve_1d(volume, h, axis=0))
    x_detail = downsample(convolve_1d(volume, g, axis=0))
    
    # Step 2: Apply 1D filters along Y axis to X results and downsample
    y_approx_approx = downsample(convolve_1d(x_approx, h, axis=1))
    y_approx_detail = downsample(convolve_1d(x_approx, g, axis=1))
    y_detail_approx = downsample(convolve_1d(x_detail, h, axis=1))
    y_detail_detail = downsample(convolve_1d(x_detail, g, axis=1))
    
    # Step 3: Apply 1D filters along Z axis to Y results and downsample
    # Mapping to source definitions: 1=(h,h,g), 2=(h,g,h), 3=(h,g,g), 4=(g,h,h), 5=(g,g,h), 6=(g,h,g), 7=(g,g,g)
    approx = downsample(convolve_1d(y_approx_approx, h, axis=2))
    d1 = downsample(convolve_1d(y_approx_approx, g, axis=2))
    d2 = downsample(convolve_1d(y_approx_detail, h, axis=2))
    d3 = downsample(convolve_1d(y_approx_detail, g, axis=2))
    d4 = downsample(convolve_1d(y_detail_approx, h, axis=2))
    d5 = downsample(convolve_1d(y_detail_approx, g, axis=2))
    d6 = downsample(convolve_1d(y_detail_detail, h, axis=2))
    d7 = downsample(convolve_1d(y_detail_detail, g, axis=2))
    
    return approx, [d1, d2, d3, d4, d5, d6, d7]

def convolve_1d(volume, kernel, axis):
    """1D convolution along a specific axis using zero-padding [G]."""
    pad_width = (len(kernel) // 2,)
    padded = np.pad(volume, [(0, 0) if i != axis else pad_width for i in range(3)], mode='constant')
    result = np.zeros_like(padded)
    for i in range(len(kernel)):
        result += kernel[i] * padded[..., i:i+padded.shape[axis]-len(kernel)+1]
    return result

def downsample(volume, axis):
    """Downsample by factor of 2 along axis [G]."""
    slices = [slice(None)] * 3
    slices[axis] = slice(0, volume.shape[axis], 2)
    return volume[tuple(slices)]
```

### Parameters
- **Order $j$:** Determines the smoothness and support of the 1D B-spline [S1, unofficial].
- **Resolution Level $m$:** Controls the grid density [S1, unofficial].

### Edge Cases and Pitfalls
- **Boundary Conditions:** The tensor product assumes infinite support or periodic boundaries [S1, unofficial]. For finite volumes, boundary artifacts occur because the dual functions have global support [S1, unofficial].
- **Semi-orthogonality:** The primary and dual functions are not identical [S1, unofficial]. Using only the primary functions for decomposition leads to incorrect coefficients [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
- **Time:** $O(N \log N)$ for decomposition and reconstruction using filter cascades, where $N$ is the number of voxels [G].
- **Memory:** $O(N)$ total storage [G]. The approximation at level $m$ is $1/8$ the size of level $m-1$ [G]. The 7 detail bands at level $m$ sum to $7/8$ of the size of level $m-1$ [G]. Total memory is $N + N/8 + N/64 + \dots \approx 1.14 N$ [G].

### Strengths and Limitations
- **Strengths:** Separability allows efficient 1D filter implementation [G]. Directional detail (7 subbands) captures edges and textures better than isotropic methods [G]. Local support of primary functions ensures fast reconstruction [G].
- **Limitations:** Semi-orthogonality requires dual filters, increasing implementation complexity [G]. Boundary effects are significant due to global dual support [G].

### When to Use
- Use for offline volume compression, multi-resolution analysis, and adaptive rendering where directional detail is important [G].
- Do not use for real-time ray tracing without precomputed wavelet coefficients or if strict orthogonality is required for energy preservation [G].

## Background
The tensor product construction of 3D wavelets from 1D bases is a standard technique in multivariate analysis [S1, unofficial]. The specific formulation using 7 separable wavelets for the detail subspace is derived from the direct sum decomposition of $L^2(\mathbb{R}^3)$ [S1, unofficial].

## Sources
[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)

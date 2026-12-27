# B-spline Wavelet Compression

Also called: B-spline Wavelet Transform, B-spline FWT

## Overview
B-spline Wavelet Compression is a multiresolution data compression method that decomposes volumetric or scalar data into scaling (approximation) and wavelet (detail) coefficients using B-spline basis functions [S1, unofficial][S3]. It solves the problem of efficiently representing smooth volumetric data while maintaining linear computational complexity, which is not guaranteed for general bi- or semi-orthogonal wavelets [S1, unofficial]. It sets itself apart from standard orthogonal wavelet transforms by utilizing a modified decomposition scheme that handles the non-compact support of B-spline dual functions, ensuring numerical stability and exact reconstruction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 1D data vector $\mathbf{c}_m$ of length $N = 2^{M-m} + d$, where $M$ is the maximum decomposition level, $m$ is the current level, and $d$ is the B-spline degree (e.g., $d=3$ for cubic B-splines) [S1, unofficial].
*   **Output:** Scaling coefficients $\mathbf{c}_{m+1}$ and wavelet coefficients $\mathbf{d}_{m+1}$ at the next coarser level [S1, unofficial][S3].

**Data Structures:**
*   **Inner-product Matrices:** $\mathbf{C}_m$ and $\mathbf{D}_m$ are banded matrices representing the inner products of primal and dual basis functions, respectively [S1, unofficial].
*   **Projection Matrices:** $\mathbf{P}_{m+1}$ and $\mathbf{Q}_{m+1}$ are used to project coefficients between levels [S1, unofficial].
*   **Vector Lengths:** The transformed vectors $\tilde{\mathbf{c}}_{m+1}$ and $\tilde{\mathbf{d}}_{m+1}$ have lengths $2^{M-m-1}+1$ and $2^{M-m-1}+d$ respectively, allowing for space-efficient in-place implementation [S1, unofficial].

**Parameters:**
*   **B-spline Degree ($d$):** Degree of the B-spline. For cubic B-splines, $d=3$ [S1, unofficial].
*   **Filters (Linear B-spline wavelets):**
    *   Decomposition Low-pass $\tilde{h}[n]$: $[-1/8, 1/4, 3/4, 1/4, -1/8]$ [S3].
    *   Decomposition High-pass $\tilde{g}[n]$: $[1/2, -1, 1/2]$ [S3].
    *   Reconstruction Low-pass $h[n]$: $[1/2, 1, 1/2]$ [S3].
    *   Reconstruction High-pass $g[n]$: $[1/8, 1/4, -3/4, 1/4, 1/8]$ [S3].

**Algorithm Steps:**
1.  **Preprocessing:** Expand the original data vector $\mathbf{c}_m$ by repeating the last data value to yield the required length $N = 2^{M-m} + d$ [S1, unofficial].
2.  **Transform to Dual Space:** Compute the dual coefficients by multiplying the primal coefficients with the inner-product matrix $\mathbf{C}_m$:
    $$ \tilde{\mathbf{c}}_m = \mathbf{C}_m \mathbf{c}_m $$
    Since $\mathbf{C}_m$ is banded, this is computed in $O(N)$ time [S1, unofficial].
3.  **Decomposition (Projection):** Apply the transpose of the projection matrices to obtain the intermediate scaling and detail coefficients:
    $$ \tilde{\mathbf{c}}_{m+1} = (\mathbf{P}_{m+1})^T \tilde{\mathbf{c}}_m $$
    $$ \tilde{\mathbf{d}}_{m+1} = (\mathbf{Q}_{m+1})^T \tilde{\mathbf{c}}_m $$
    [S1, unofficial].
4.  **Recover Primal Detail Signals:** Solve the linear system for the detail coefficients $\mathbf{d}_{m+1}$:
    $$ \mathbf{D}_{m+1} \mathbf{d}_{m+1} = \tilde{\mathbf{d}}_{m+1} $$
    The matrix $\mathbf{D}_{m+1}$ is diagonally dominant and well-conditioned, but its inverse is dense and ill-conditioned. Therefore, an LU-decomposition is used to solve for $\mathbf{d}_{m+1}$ in linear time [S1, unofficial].
5.  **Final Level:** At the final level $M$, compute $\mathbf{c}_M$ using the same procedure as the detail signals (solving the linear system) [S1, unofficial].

**Reconstruction:**
1.  **Inverse Projection:** Reconstruct the primal coefficients at level $m$ from the coefficients at level $m+1$:
    $$ \mathbf{c}_m = \mathbf{P}_{m+1} \mathbf{c}_{m+1} + \mathbf{Q}_{m+1} \mathbf{d}_{m+1} $$
    [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Handling:** The input vector must be expanded by repeating the last value to match the required length $N = 2^{M-m} + d$ [S1, unofficial].
*   **Precision:** The inverse of $\mathbf{D}_{m+1}$ is dense and ill-conditioned, making brute-force matrix inversion numerically unstable. LU-decomposition is required for stability [S1, unofficial].
*   **Dual Support:** The dual functions of B-spline basis do not have compact support (only fast exponential decay), which necessitates the modified decomposition scheme using inner-product matrices $\mathbf{C}_m$ and $\mathbf{D}_m$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def banded_matvec(B, v):
    """Computes B * v for a banded matrix B."""
    return [sum(B[i][j] * v[j] for j in range(len(B[i]))) for i in range(len(B))]

def transpose_matvec(B, v):
    """Computes B^T * v."""
    return [sum(B[i][j] * v[i] for i in range(len(B))) for j in range(len(B[0]))]

def solve_linear_system(A, b):
    """Solves Ax = b using LU decomposition.
    A is a diagonally dominant banded matrix, well-conditioned [G]."""
    # Standard LU decomposition for banded systems is used here.
    pass

def bspline_wavelet_decompose(data_vector, degree, max_level, current_level, C_m, P_m_plus_1, Q_m_plus_1, D_m_plus_1):
    """Decomposes a 1D data vector using B-spline wavelets."""
    # Step 1: Preprocessing
    n = len(data_vector)
    expected_len = 2**(max_level - current_level) + degree
    if n < expected_len:
        last_val = data_vector[-1]
        data_vector = data_vector + [last_val] * (expected_len - n)
    
    # Step 2: Transform to Dual Space
    dual_coeffs = banded_matvec(C_m, data_vector)
    
    # Step 3: Projection
    dual_scaling = transpose_matvec(P_m_plus_1, dual_coeffs)
    dual_detail = transpose_matvec(Q_m_plus_1, dual_coeffs)
    
    # Step 4: Recover Primal Detail Signals
    detail_coeffs = solve_linear_system(D_m_plus_1, dual_detail)
    
    # Step 5: Final Level Handling
    if current_level == max_level:
        scaling_coeffs = solve_linear_system(D_m_plus_1, dual_scaling)
    else:
        scaling_coeffs = dual_scaling
        
    return scaling_coeffs, detail_coeffs

def bspline_wavelet_reconstruct(scaling_coeffs, detail_coeffs, P_m_plus_1, Q_m_plus_1):
    """Reconstructs the data vector from coefficients using inverse projection."""
    # Step 1: Inverse Projection
    # c_m = P_{m+1} c_{m+1} + Q_{m+1} d_{m+1}
    term1 = banded_matvec(P_m_plus_1, scaling_coeffs)
    term2 = banded_matvec(Q_m_plus_1, detail_coeffs)
    reconstructed = [term1[i] + term2[i] for i in range(len(term1))]
    return reconstructed
```

## Subtopics

### [B-spline Wavelet Lifting Scheme](7585-b-spline-wavelet-lifting-scheme.md)
The B-spline Wavelet Lifting Scheme is a multiresolution transform that uses linear B-spline wavelets to smooth coarse approximations and reintroduce details for exact reconstruction. It solves the problem of over- and undershoots common in standard subdivision wavelets, which cause disturbing artifacts and topological changes in isosurfaces during visualization. It sets itself apart from standard approaches by using narrow masks derived from a lifting scheme, ensuring high-quality approximations without the oscillations of standard $4^{1/2}$ subdivision wavelets. Unlike image processing applications that yield multiple sub-bands per level, this approach generates one subband per level for data of any dimension.

### [Progressive Compression System](7668-progressive-compression-system.md)
The Progressive Compression System is a volume compression technique based on wavelet decomposition, designed to enable progressive rendering and efficient network transmission of volumetric data. It constructs a progressive bit stream from a hierarchy of subdivision wavelets, optimized for coarse-to-fine reconstruction. Unlike standard lossless compression, it arranges coefficient information to allow approximate rendering of the volume using only a small fraction of the total data, while still supporting lossless reconstruction if the full stream is available. It builds on [B-spline Wavelet Compression](5377-b-spline-wavelet-compression.md) by utilizing specific wavelet transforms and encoding the resulting coefficients using the SPIHT algorithm.

### [Nonstandard 2D Wavelet Decomposition](11778-nonstandard-2d-wavelet-decomposition.md)
Nonstandard 2D Wavelet Decomposition is a multi-dimensional extension strategy where 1D transforms are alternated between rows and columns at each resolution level. It solves the problem of mixed-resolution basis functions found in standard decomposition, providing direct control of the resolution level $m$ and ensuring all basis functions have square support. It is more computationally efficient than the standard row-then-column approach.

### [SLF Representation via B-Spline Wavelets](18711-slf-representation-via-b-spline-wavelets.md)
This method represents the Surface Light Field (SLF) of a scene by mapping multi-view images onto a 3D geometric point cloud, where each surface point $p$ has a view map $f(\omega|p)$ approximated as a linear combination of B-Spline wavelet basis functions. It solves the problem of efficiently compressing and rendering complex surface radiance patterns with arbitrary viewpoints (6DOF) by transforming view map observations into a compact, spatially coherent coefficient space. Unlike grid-based light field methods that suffer from discretization errors, this approach uses continuous B-Spline wavelets to handle complicated materials and lighting without inherent discretization artifacts.

### Wavelet-GS
A compression method that compresses the SH coefficients of each Gaussian using a wavelet decomposition, discarding high-frequency components that are not visible at typical viewing distances [S4, unofficial].

### 2D Wavelet Decomposition
Adaptation of the 1D decomposition scheme to higher dimensions, handling mixed bands comprising both primal and dual coefficients [S1, unofficial]. It performs single iteration steps involving operators $L^*, H^*, L^{-1}, H^{-1}$ as illustrated in Figure 2.15, separating scaling and wavelet subbands [S1, unofficial]. It carries out the backprojection of the pure scaling function subband into primal space separately [S1, unofficial]. The overall complexity of the implementation is $O(N)$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The decomposition and reconstruction have linear time complexity $O(N)$, where $N$ is the length of the data vector [S1, unofficial]. This is a key advantage over general bi- or semi-orthogonal wavelets where complexity might not be linear [S1, unofficial].
*   **Memory Complexity:** The algorithm allows for space-efficient in-place implementation because the total length of the decomposition vectors equals the length of the original vector [S1, unofficial].
*   **Performance:** A quantitative analysis shows that full decomposition and reconstruction of a 1D data vector requires approximately 30.25 multiplications per data value [S1, unofficial].
*   **Strengths:** Linear complexity, exact reconstruction, handling of non-compact dual functions via LU-decomposition, and attractive choice for compression applications due to a high number of vanishing moments [S1, unofficial].
*   **Limitations:** Requires solving linear systems (LU-decomposition) which, while stable, adds implementation complexity compared to simple filter banks [S1, unofficial]. The dual functions have fast exponential decay rather than compact support, necessitating the modified scheme [S1, unofficial].

## Background
B-spline Wavelet Compression is based on the fast wavelet transform for the B-spline basis, which constructs an algorithm with linear complexity by handling the non-compact support of dual functions via a modified decomposition scheme [S1, unofficial]. It has been applied in various contexts, including the compression of signed-distance volumes for surface rendering [S3] and as a preprocessing step for GPU-based direct volume rendering [S2]. More recently, variants like Wavelet-GS have been applied to compress spherical harmonic coefficients in 3D Gaussian Splatting [S4, unofficial].

## Sources
[S1] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409821/?q=volume data compression rendering, fetched 2026-10-28
[S4] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)

# Haar Wavelet Transform

Also called: 1D Haar wavelet, 2D Haar wavelet, 3D Haar wavelet, Haar Wavelet Transformation for Multi-resolution Volumetric Data, Haar basis

## Overview
The Haar Wavelet Transform is the simplest orthogonal wavelet-based algorithm used to generate multi-resolution (MR) data models by applying low-pass and high-pass filters to discrete data, yielding summary and detail information [S1, S2][S4, unofficial]. It decomposes a signal into a coarse-level approximation and detail coefficients, chosen for its simplicity and direct correspondence with octree/quadtree structures, which enables easy data searching and reconstruction in volume rendering [S3, unofficial][S4, unofficial]. Unlike windowed Fourier transforms, it avoids fixed resolution limits by providing a hierarchical representation of the volume [S2].

## How it works
**Inputs and Outputs:**
- **Input:** A discrete data set of size $s$ (1D), $m \times n$ (2D), or $m \times n \times l$ (3D). The dimensions must be powers of 2 for recursive decomposition [S1][S3, unofficial].
- **Output:** A multi-resolution hierarchy consisting of a coarse approximation subband and detail subbands. For 1D, this is $s/2$ summary and $s/2$ detail coefficients [S1]. For 2D, it is $m/2 \times n/2$ summary and 3 detail quadrants [S1]. For 3D, it is $m/2 \times n/2 \times l/2$ summary and 7 detail octants [S1].

**Data Structures:**
In 3D, each node in the hierarchical structure has 8 child nodes (spatial children) and 7 component nodes representing detail coefficients: LLH, LHL, LHH, HLL, HLH, HHL, and HHH [S3, unofficial].

**Mathematical Definition:**
The Haar basis is derived using the unit box filter as the scaling function $\phi(x)$ and its orthogonal complement as the wavelet function $\psi(x)$ [S2].
The scaling function is:
$$
\phi(x) = \begin{cases} 
1 & 0 \le x < 1 \\
0 & \text{otherwise}
\end{cases}
$$
The wavelet function is:
$$
\psi(x) = \begin{cases} 
-1 & 0 \le x < 1/2 \\
1 & 1/2 \le x < 1 \\
0 & \text{otherwise}
\end{cases}
$$
The general scaling and wavelet functions at scale $j$ and position $k$ are:
$$
\phi_{jk}(x) = 2^{j/2} \phi\left(\frac{x - 2^j k}{2^j}\right), \quad \psi_{jk}(x) = 2^{j/2} \psi\left(\frac{x - 2^j k}{2^j}\right)
$$
The wavelet function must satisfy the admissibility condition (zero mean):
$$
\int_{-\infty}^{\infty} \psi(x) dx = 0
$$
The Multi-Resolution Analysis (MRA) condition states that the space at resolution $j-1$ is the direct sum of the space at resolution $j$ and the detail space $W_j$:
$$
V_{j-1} = V_j \oplus W_j
$$
[S2]

**Algorithm Steps:**
1. **1D Decomposition:** For a pair of adjacent values $(A, B)$, compute the Low-pass (approximation) coefficient $L$ and High-pass (detail) coefficient $H$ [S4, unofficial]:
   $$
   L = \frac{A + B}{\sqrt{2}}, \quad H = \frac{B - A}{\sqrt{2}}
   $$
   [S4, unofficial]
   *Note: Source [S3, unofficial] uses a non-normalized average for 2D/3D processing where $I_{00}(i, j) = \frac{I(2i, 2j) + I_{10}(i, j) + I_{01}(i, j) + I_{11}(i, j)}{4}$. The normalized form [S4, unofficial] preserves energy (orthogonality).*

2. **1D Pass:** Apply the 1D transform to all adjacent pairs in the input array. The result is an array of $L$ coefficients (size $s/2$) and an array of $H$ coefficients (size $s/2$) [S1].

3. **2D Pass:** Apply the 1D Haar transform along each row of the input matrix. Then, apply the 1D Haar transform along each column of the resulting intermediate matrix. This yields four subbands:
   - $LL$ (Low-Low): The approximation (summary) image.
   - $LH$ (Low-High): Horizontal details.
   - $HL$ (High-Low): Vertical details.
   - $HH$ (High-High): Diagonal details.
   [S1][S4, unofficial]

4. **3D Pass:** Apply the 1D Haar transform along rows, then columns, then slices (depth). This yields eight subbands:
   - $LLL$: Approximation.
   - $LLH, LHL, LHH, HLL, HLH, HHL, HHH$: Detail coefficients corresponding to the 7 octants [S1][S3, unofficial].

5. **Recursive Decomposition:** To obtain the full MR hierarchy, recursively apply the transform to the approximation subband ($LL$ in 2D, $LLL$ in 3D) until the approximation has size $1 \times 1$ (or a pre-defined minimum resolution) [S1][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def haar_1d(signal):
    n = len(signal)
    approx = [0.0] * (n // 2)
    detail = [0.0] * (n // 2)
    for i in range(0, n, 2):
        a, b = signal[i], signal[i+1]
        approx[i//2] = (a + b) / math.sqrt(2)
        detail[i//2] = (b - a) / math.sqrt(2)
    return approx, detail

def haar_2d(matrix):
    rows, cols = len(matrix), len(matrix[0])
    # 1. Transform along rows
    row_approx = [[0.0] * (cols // 2) for _ in range(rows)]
    row_detail = [[0.0] * (cols // 2) for _ in range(rows)]
    for r in range(rows):
        a, d = haar_1d(matrix[r])
        row_approx[r] = a
        row_detail[r] = d
        
    # 2. Transform along columns of row_approx -> LL, HL
    # 3. Transform along columns of row_detail -> LH, HH
    half_rows, half_cols = rows // 2, cols // 2
    LL = [[0.0] * half_cols for _ in range(half_rows)]
    HL = [[0.0] * half_cols for _ in range(half_rows)]
    LH = [[0.0] * half_cols for _ in range(half_rows)]
    HH = [[0.0] * half_cols for _ in range(half_rows)]
    
    for c in range(half_cols):
        col_a = [row_approx[r][c] for r in range(rows)]
        col_d = [row_detail[r][c] for r in range(rows)]
        a_c, d_c = haar_1d(col_a)
        a_d, d_d = haar_1d(col_d)
        for r in range(half_rows):
            LL[r][c] = a_c[r]
            HL[r][c] = d_c[r]
            LH[r][c] = a_d[r]
            HH[r][c] = d_d[r]
    return LL, LH, HL, HH

def haar_3d(volume):
    m, n, l = len(volume), len(volume[0]), len(volume[0][0])
    # 1. Transform along dim 0 (rows)
    A0 = [[[0.0]*l for _ in range(n)] for _ in range(m//2)]
    D0 = [[[0.0]*l for _ in range(n)] for _ in range(m//2)]
    for y in range(n):
        for z in range(l):
            col = [volume[x][y][z] for x in range(m)]
            a, d = haar_1d(col)
            for x in range(m//2):
                A0[x][y][z] = a[x]
                D0[x][y][z] = d[x]
                
    # 2. Transform along dim 1 (cols) of A0 and D0
    LL = [[[0.0]*l for _ in range(n//2)] for _ in range(m//2)]
    HL = [[[0.0]*l for _ in range(n//2)] for _ in range(m//2)]
    LH = [[[0.0]*l for _ in range(n//2)] for _ in range(m//2)]
    HH = [[[0.0]*l for _ in range(n//2)] for _ in range(m//2)]
    for z in range(l):
        for x in range(m//2):
            col_a = [A0[x][y][z] for y in range(n)]
            col_d = [D0[x][y][z] for y in range(n)]
            a_c, d_c = haar_1d(col_a)
            a_d, d_d = haar_1d(col_d)
            for y in range(n//2):
                LL[x][y][z] = a_c[y]
                HL[x][y][z] = d_c[y]
                LH[x][y][z] = a_d[y]
                HH[x][y][z] = d_d[y]
                
    # 3. Transform along dim 2 (slices) of LL, HL, LH, HH
    LLL = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    LLH = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    HLL = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    HLH = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    LHL = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    LHH = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    HHL = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    HHH = [[[0.0] * (l//2) for _ in range(n//2)] for _ in range(m//2)]
    
    for x in range(m//2):
        for y in range(n//2):
            s_ll = [LL[x][y][z] for z in range(l)]
            s_hl = [HL[x][y][z] for z in range(l)]
            s_lh = [LH[x][y][z] for z in range(l)]
            s_hh = [HH[x][y][z] for z in range(l)]
            a_ll, d_ll = haar_1d(s_ll)
            a_hl, d_hl = haar_1d(s_hl)
            a_lh, d_lh = haar_1d(s_lh)
            a_hh, d_hh = haar_1d(s_hh)
            for z in range(l//2):
                LLL[x][y][z] = a_ll[z]
                LLH[x][y][z] = d_ll[z]
                HLL[x][y][z] = a_hl[z]
                HLH[x][y][z] = d_hl[z]
                LHL[x][y][z] = a_lh[z]
                LHH[x][y][z] = d_lh[z]
                HHL[x][y][z] = a_hh[z]
                HHH[x][y][z] = d_hh[z]
    return LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The standard Haar transform requires input dimensions to be powers of 2 [S3, unofficial]. Not given in the sources.
- **Precision:** Floating-point errors can accumulate during recursive decomposition and reconstruction. Using normalized coefficients (dividing by $\sqrt{2}$) ensures orthogonality and energy preservation, which is critical for accurate reconstruction [S4, unofficial].
- **Degenerate Input:** If the signal is constant, all detail coefficients ($H$) will be exactly zero [S4, unofficial].

## Subtopics

### Haar Wavelet Denoiser
A variant of the Haar Wavelet Transform used for image and volume denoising [S5, unofficial]. It relies on the property that wavelet transforms decorrelate smooth data, causing detail coefficients ($H$) to cluster near zero [S4, unofficial]. The method involves:
1. Decomposing the image/volume using Haar Wavelet decomposition [S5, unofficial].
2. Applying thresholding to eliminate detail coefficients below a certain value, which removes noise while preserving significant image details [S5, unofficial].
3. Reconstructing the signal by inverting the wavelet transform [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ for a single level of decomposition on $N$ data points, as each coefficient is computed in constant time [S4, unofficial].
- **Memory Complexity:** $O(N)$ for storage of the transformed coefficients [S4, unofficial].
- **Performance:** The Haar transform is computationally very fast due to its simplicity (additions and subtractions only, if unnormalized, or with simple scaling) [S1][S3, unofficial].
- **Strengths:** Simplicity, speed, and direct mapping to octree/quadtree structures, which facilitates efficient traversal and rendering in volume visualization [S3, unofficial]. It effectively decorrelates smooth data, making it suitable for compression [S4, unofficial].
- **Limitations:** Not given in the sources.
- **When to use:** When computational speed is critical, or when the data structure naturally aligns with a hierarchical grid (octree) [S3, unofficial].
- **When not to use:** Not given in the sources.

## Background
The Haar wavelet was the first wavelet introduced, named after Alfred Haar [G]. It is derived from the unit box filter as the scaling function [S2]. In the context of volume rendering, it has been used for multi-resolution data models, data compression, and progressive transmission of volumetric data [S1][S3, unofficial]. The method is particularly noted for its correspondence with octrees, enabling efficient searching and reconstruction in medical and scientific visualization domains [S1][S3, unofficial].

## Sources
[S1] Visualizing uncertainty in multi-resolution volumetric data using marching cubes, https://doi.org/10.1145/2254556.2254649, fetched 2026-11-05
[S2] Efficient volumetric mapping of multi-scale environments using wavelet-based compression, https://zenodo.org/records/7993757, fetched 2026-10-27
[S3] , https://www.scitepress.org/PublishedPapers/2006/13574/pdf/index.html, fetched 2026-10-27 (unofficial)
[S4] Length-Limited Data Transformation and Compression, https://digital.library.unt.edu/ark:/67531/metadc874691/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
[S5] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)

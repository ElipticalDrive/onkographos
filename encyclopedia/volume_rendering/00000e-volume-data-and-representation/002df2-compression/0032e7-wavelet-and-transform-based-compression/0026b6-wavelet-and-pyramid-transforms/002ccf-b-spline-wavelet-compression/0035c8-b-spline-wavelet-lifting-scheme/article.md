# B-spline Wavelet Lifting Scheme

Also called: Linear B-spline Wavelet Lifting Scheme, Lifting scheme for B-spline wavelets, 4D B-spline wavelet lifting scheme

## Overview
The B-spline Wavelet Lifting Scheme is a multiresolution transform that uses linear B-spline wavelets to smooth coarse approximations and reintroduce details for exact reconstruction [S1][S2, unofficial]. It solves the problem of over- and undershoots common in standard $4^{1/2}$ subdivision wavelets, which cause disturbing artifacts and topological changes in isosurfaces during visualization [S2, S3, unofficial]. It sets itself apart from standard approaches by using narrow masks derived from a lifting scheme, ensuring high-quality approximations without the oscillations of standard subdivision wavelets [S2, S3, unofficial]. Unlike image processing applications that yield multiple sub-bands per level, this approach generates one subband per level for data of any dimension [S1].

## How it works
**Inputs and Outputs:**
Input: A signal or volume data array $v$.
Output: Approximation coefficients $s$ and detail coefficients $w$ (or the transformed data structure) [S1][S2, unofficial].

**Data Structures:**
The method operates on vertices organized in a hierarchy (e.g., quadtree, octree, or hexadectree) [S2, S3, unofficial][S4].
- Old vertices (black): Existing vertices from the coarser level [S3, unofficial][S4].
- New vertices (blue/green/etc.): Vertices inserted at midpoints of edges, centers of faces, or centroids of cells during subdivision [S2, S3, unofficial][S4].

**Filters:**
The transform uses low-pass and high-pass filters preceded by upsampling by two (inserting zeros between input values) [S1].
- Reconstruction filter: $\tilde{h}[n] = [-\frac{1}{8}, \frac{1}{4}, \frac{3}{4}, \frac{1}{4}, -\frac{1}{8}]$ [S1]
- Synthesis filter: $h[n] = [\frac{1}{2}, 1, \frac{1}{2}]$ [S1]
- Analysis filter: $\tilde{g}[n] = [\frac{1}{2}, -1, \frac{1}{2}]$ [S1]
- Detail filter: $g[n] = [\frac{1}{8}, \frac{1}{4}, -\frac{3}{4}, \frac{1}{4}, \frac{1}{8}]$ [S1]

**Lifting Masks:**
The scheme uses two base operations defined by masks [S2, unofficial][S3, unofficial]:
- $s\text{-lift}(u, b)$ uses mask $(a, b, a)$ [S2, unofficial][S3, unofficial]. For the linear B-spline encoding step $s\text{-lift}(\frac{1}{4}, 1)$, the mask evaluates to $(\frac{1}{4}, 1, \frac{1}{4})$ [S2, unofficial][S3, unofficial].
- $w\text{-lift}(u, b)$ uses mask $(u, b, u)$ [S2, unofficial][S3, unofficial].

**Step-by-Step Procedure (Linear B-spline):**
1. **Encoding (Decomposition):** Sequentially execute $w\text{-lift}(-\frac{1}{4}, 1)$ and $s\text{-lift}(\frac{1}{4}, 1)$ [S2, unofficial][S3, unofficial].
2. **Decoding (Reconstruction):** Sources disagree on the exact decoding sequence. Source [S3, unofficial] specifies sequentially executing $s\text{-lift}(-\frac{1}{4}, 1)$ and $w\text{-lift}(\frac{1}{4}, 1)$, while Source [S2, unofficial] specifies $s\text{-lift}(-1, 1)$ and $w\text{-lift}(3, 1)$ [S2, unofficial][S3, unofficial].
3. **2D Extension:** Apply the 1D transform alternately to each dimension [S1]. Creates subbands 1 and 3 in the x-direction ($d_1, d_3$) and subbands 2 and 4 in the y-direction ($d_2, d_4$) [S1]. Subbands 1, 3, 5 belong to the x-direction hierarchy; subbands 2, 4 belong to the y-direction hierarchy [S1]. The $s\text{-lift}$ mask is applied to old vertices (black) and their new neighbors (blue); the $w\text{-lift}$ mask is applied to new vertices (blue) and their neighbors (black) [S3, unofficial].
4. **3D Extension:** Follows the 2D pattern, with transform directions cycling through x, y, and z [S1].
5. **4D Refinement:** When applied to a hexadectree, four kinds of new vertices are obtained: midpoints of old edges, centers of old faces, centroids of old cuboids, and centroids of old hypercuboids [S2, unofficial]. Four different masks are applied, derived by convolution of 1D masks in various coordinate directions [S2, unofficial].
6. **Boundary Handling:** Update vertices in a $4^{1/2}$-subdivision scheme by applying three-, then two-, and finally one-dimensional update rules, which automatically includes boundary cases [S2, unofficial].

**Pseudocode (Linear B-spline 1D Encoding/Decoding):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_mask(signal, mask):
    """Applies a 1D mask to the signal via convolution with zero-padding at boundaries."""
    n = len(signal)
    m = len(mask)
    half = m // 2
    result = [0.0] * n
    for i in range(n):
        val = 0.0
        for j in range(m):
            idx = i - (half - j)
            if 0 <= idx < n:
                val += signal[idx] * mask[j]
        result[i] = val
    return result

def encode_1d_linear(signal):
    """
    Linear B-spline wavelet encoding step.
    Sequentially execute w-lift(-1/4, 1) and s-lift(1/4, 1) [S2, unofficial][S3, unofficial].
    """
    # Step 1: w-lift(-1/4, 1) -> mask (-1/4, 1, -1/4)
    details = apply_mask(signal, [-0.25, 1.0, -0.25])
    # Step 2: s-lift(1/4, 1) -> mask (1/4, 1, 1/4)
    approx = apply_mask(signal, [0.25, 1.0, 0.25])
    return approx, details

def decode_1d_linear(approx, details):
    """
    Linear B-spline wavelet decoding step.
    Source [S3, unofficial] specifies: s-lift(-1/4, 1) then w-lift(1/4, 1).
    Source [S2, unofficial] specifies: s-lift(-1, 1) then w-lift(3, 1).
    Implemented here per [S3, unofficial].
    """
    # Step 1: s-lift(-1/4, 1) -> mask (-1/4, 1, -1/4)
    updated_approx = apply_mask(approx, [-0.25, 1.0, -0.25])
    # Step 2: w-lift(1/4, 1) -> mask (1/4, 1, 1/4)
    reconstructed = apply_mask(updated_approx, [0.25, 1.0, 0.25])
    return reconstructed
```

## Subtopics

### [2D B-spline Wavelet Masks (Quadtree)](7753-2d-b-spline-wavelet-masks-quadtree.md)
This method derives two-dimensional lifting masks for B-spline wavelets on quadtree-organized vertices, handling the insertion of new vertices at edge midpoints (blue) and face centers (green). It sets itself apart from standard approaches by explicitly addressing the absence of "blue" vertex data during the wavelet transform, requiring linear interpolation of black vertices to compute necessary mask coefficients.

### [n 2-subdivision with lifting scheme](17951-n-2-subdivision-with-lifting-scheme.md)
The n 2-subdivision with lifting scheme is a multi-resolution analysis method for volume data that constructs a hierarchy of B-spline filters where each finer resolution level doubles the mesh size. It solves the problem of efficient, adaptable level-of-detail representation by using the lifting scheme to create an in-place, lossless family of bases with narrow support. It is distinguished from its parent, the B-spline Wavelet Lifting Scheme, by its specific application of the $\sqrt{2}$-subdivision refinement rule to the B-spline basis, and from its siblings by its focus on the specific $\sqrt{2}$-subdivision hierarchy structure rather than general quadtree masks or linear decomposition.

### [Linear B-spline Wavelet Decomposition](18893-linear-b-spline-wavelet-decomposition.md)
Linear B-spline wavelet decomposition is the analysis step of the linear B-spline wavelet lifting scheme, transforming a signal into approximation and detail coefficients. It applies inverse lifting operations to separate low-frequency content from high-frequency details.

### Cubic B-spline wavelet reconstruction
Reconstruct the signal $s$ and wavelet coefficients $w$ using the lifting scheme: $s = \text{s-lift}(-\frac{1}{4}, 1)$; $w = \text{w-lift}(\frac{1}{4}, 1)$; $s = \text{s-lift}(\frac{1}{4}, \frac{1}{4})$ [S4].

### Cubic B-spline wavelet decomposition
Decompose the signal $s$ and wavelet coefficients $w$ using inverse lifting operations in reverse order. The source provides a formula starting with $s = \text{s-lift}(-\frac{1}{4}, 2)$ followed by additional update steps, though the exact coefficients are corrupted in the provided text [S4].

## Operating characteristics
**Time and Memory Complexity:**
The method uses narrow filters where only adjacent vertices are used, decomposing the computation into several steps [S3, unofficial]. This reduces the number of operations compared to full filter banks [S1]. The scheme supports out-of-core data exploration and view-dependent visualization by reducing I/O performance bottlenecks [S2, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
The scheme generalizes to 4D and supports hexadectree organization, allowing for fine granularity and high adaptivity in spatial dimensions [S2, unofficial].

**Strengths and Limitations:**
- **Strengths:** Generates best approximations in a multiresolution hierarchy; avoids over- and undershoots common in standard subdivision wavelets; preserves isosurface topology; narrow masks support out-of-core exploration; one subband per level for any dimension [S1][S2, S3, unofficial].
- **Limitations:** Standard $4^{1/2}$ subdivision wavelets can lead to over- and undershoots, disturbing visualization and causing topological changes [S2, S3, unofficial]. The scheme requires careful handling of boundary cases and extraordinary vertices [S3, unofficial][S4].

**When to Use:**
Use when high-quality data approximation is required without topological changes in isosurfaces, and when out-of-core visualization or view-dependent rendering is needed [S2, unofficial].

**When Not to Use:**
Do not use if standard image processing subband structures (3 sub-bands in 2D, 7 in 3D) are required, as this method generates one subband per level [S1].

## Background
The B-spline Wavelet Lifting Scheme originates from the work of Bertram et al. [2000, 2001], who developed a lifting scheme for B-spline wavelets [S3, unofficial]. It was generalized to 4D and adjusted for $1/2$ subdivision by Linsen et al. [S2, unofficial]. The scheme is used in hierarchical representation of time-varying volume data and multiresolution distance volumes for progressive surface compression [S1][S2, unofficial]. It addresses issues with standard subdivision wavelets that cause over- and undershoots, which are problematic for isosurface extraction [S2, S3, unofficial].

## Sources
[S1] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409821/?q=volume data compression rendering, fetched 2026-10-28
[S2] Hierarchical Representation of Time-Varying Volume Data with Fourth-Root-of-Two Subdivision and Quadrilinear B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1398031/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
[S3] Hierarchical Volume Representation with 3{radical}2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S4] Wavelet Representation of Contour Sets, https://digital.library.unt.edu/ark:/67531/metadc1405239/?q=volume data compression wavelet, fetched 2026-10-28

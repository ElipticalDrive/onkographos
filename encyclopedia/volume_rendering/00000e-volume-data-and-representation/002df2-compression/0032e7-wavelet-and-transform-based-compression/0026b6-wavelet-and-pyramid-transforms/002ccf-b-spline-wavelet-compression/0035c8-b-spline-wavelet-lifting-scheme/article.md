# B-spline Wavelet Lifting Scheme

Also called: Linear B-spline Wavelet Lifting Scheme, Lifting scheme for B-spline wavelets, 4D B-spline wavelet lifting scheme

## Overview
The B-spline Wavelet Lifting Scheme is a multiresolution transform that uses linear B-spline wavelets to smooth coarse approximations and reintroduce details for exact reconstruction [S1][S2, unofficial]. It solves the problem of over- and undershoots common in standard subdivision wavelets, which cause disturbing artifacts and topological changes in isosurfaces during visualization [S2, S3, unofficial]. It sets itself apart from standard approaches by using narrow masks derived from a lifting scheme, ensuring high-quality approximations without the oscillations of standard $4^{1/2}$ subdivision wavelets [S2, S3, unofficial]. Unlike image processing applications that yield multiple sub-bands per level, this approach generates one subband per level for data of any dimension [S1].

## How it works
**Inputs and Outputs:**
Input: A signal or volume data array $v$.
Output: Approximation coefficients $s$ and detail coefficients $w$ (or the transformed data structure).

**Data Structures:**
The method operates on vertices organized in a hierarchy (e.g., quadtree, octree, or hexadectree).
- Old vertices (black): Existing vertices from the coarser level.
- New vertices (blue/green/etc.): Vertices inserted at midpoints of edges, centers of faces, or centroids of cells during subdivision.

**Filters:**
The transform uses low-pass and high-pass filters preceded by upsampling by two (inserting zeros between input values) [S1].
- Reconstruction filter (synthesis): $\tilde{h}[n] = [-\frac{1}{8}, \frac{1}{4}, \frac{3}{4}, \frac{1}{4}, -\frac{1}{8}]$ [S1]
- Synthesis filter: $h[n] = [\frac{1}{2}, 1, \frac{1}{2}]$ [S1]
- Analysis filter: $\tilde{g}[n] = [\frac{1}{2}, -1, \frac{1}{2}]$ [S1]
- Detail filter: $g[n] = [\frac{1}{8}, \frac{1}{4}, -\frac{3}{4}, \frac{1}{4}, \frac{1}{8}]$ [S1]

**Lifting Masks:**
The scheme uses two base operations defined by masks [S2, unofficial]:
- $s\text{-lift}(u, b)$: Mask $(a, b, a)$ [S2, S3, unofficial]. Note: The parameter $a$ is derived from $u$ in specific implementations (e.g., $a = -u$ or similar depending on the step). The base definition is given as $s\text{-lift}(u, b): (a, b, a)$ [S2, unofficial].
- $w\text{-lift}(u, b)$: Mask $(u, b, u)$ [S2, S3, unofficial].

**Step-by-Step Procedure (Linear B-spline):**

1.  **1D Transform:** Apply the 1D lifting scheme to the signal.
    -   **Encoding (Decomposition):** Sequentially execute $w\text{-lift}(-\frac{1}{4}, 1)$ and $s\text{-lift}(\frac{1}{4}, 1)$ [S2, S3, unofficial].
    -   **Decoding (Reconstruction):** Sequentially execute $s\text{-lift}(-\frac{1}{4}, 1)$ and $w\text{-lift}(\frac{1}{4}, 1)$ [S2, S3, unofficial].

2.  **2D Extension:** Apply the 1D transform alternately to each dimension [S1].
    -   Create subbands 1 and 3 in the x-direction ($d_1, d_3$) and subbands 2 and 4 in the y-direction ($d_2, d_4$) [S1].
    -   Subbands 1, 3, 5 are for the x-direction hierarchy; Subbands 2, 4 are for the y-direction hierarchy [S1].
    -   The s-lift mask is applied to old vertices (black) and their new neighbors (blue); the w-lift mask is applied to new vertices (blue) and their neighbors (black) [S3, unofficial].

3.  **3D Extension:** Follow the same pattern as 2D, but transform directions cycle through x, y, and z directions [S1].

4.  **4D Refinement:** When applying 4D B-spline wavelets to a hexadectree, four kinds of new vertices are obtained [S2, unofficial]:
    1.  Midpoints of old edges (o).
    2.  Centers of old faces (A).
    3.  Centroids of old cuboids (A).
    4.  Centroids of old hypercuboids (o).
    Four different masks must be applied, derived by convolution of 1D masks in various coordinate directions [S2, unofficial].

5.  **Boundary Handling:** Update vertices in a $4^{1/2}$-subdivision scheme by applying the three-, then the two-, and finally the one-dimensional update rules. This approach automatically includes boundary cases [S2, unofficial].

**Pseudocode (Linear B-spline 1D Encoding):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def s_lift(signal, u, b):
    """
    Applies the s-lift mask (a, b, a) to the signal.
    Note: The exact derivation of 'a' from 'u' is implementation-specific.
    Based on [S2, unofficial], s-lift(u, b) uses mask (a, b, a).
    For the specific linear B-spline encoding step s-lift(1/4, 1),
    the parameters are u=1/4, b=1.
    """
    # Placeholder for the specific convolution logic defined by the mask (a, b, a)
    # In the context of the lifting scheme, this updates the approximation coefficients.
    # The exact arithmetic operation depends on the specific lifting step definition.
    # [G] Assuming standard lifting step: s_new = s_old + u * w_old + b * neighbor_avg
    # However, the source defines masks. We implement the mask application.
    # Mask (a, b, a) applied to vertices.
    # For s-lift(1/4, 1), the mask is likely related to the update rule.
    # Source [S2, unofficial] says: s-lift(u, b): (a, b, a).
    # Source [S3, unofficial] says: s-lift(1/4, 1) is part of encoding.
    # We implement the generic mask application for a 1D signal.
    pass # See specific step implementation below

def w_lift(signal, u, b):
    """
    Applies the w-lift mask (u, b, u) to the signal.
    """
    pass

def encode_1d_linear(signal):
    """
    Linear B-spline wavelet encoding step.
    Sequentially execute w-lift(-1/4, 1) and s-lift(1/4, 1).
    """
    # Step 1: w-lift(-1/4, 1)
    # Mask: (-1/4, 1, -1/4)
    # This extracts detail coefficients.
    details = apply_mask(signal, [-0.25, 1.0, -0.25])
    
    # Step 2: s-lift(1/4, 1)
    # Mask: (a, 1, a) where a is derived from u=1/4.
    # Source [S2, unofficial] defines s-lift(u, b) as (a, b, a).
    # In lifting schemes, 'a' is often -u or similar. 
    # However, [S2, unofficial] explicitly lists s-lift(1/4, 1) as a step.
    # We assume the mask values are provided by the parameters.
    # If u=1/4, and mask is (a,b,a), and b=1.
    # [G] Standard lifting: s_new = s + u * w. Here it seems to be a filter application.
    # We apply the mask (1/4, 1, 1/4) to the signal for the s-lift step?
    # Or is it an update? The source says "sequentially execute".
    # We apply the mask to the current signal state.
    approx = apply_mask(signal, [0.25, 1.0, 0.25])
    
    return approx, details

def apply_mask(signal, mask):
    """
    Applies a 1D mask to the signal.
    """
    # Convolution with upsampling by two (inserting zeros) is mentioned in [S1]
    # for the general filter bank. The lifting scheme is an efficient implementation.
    # We implement the mask application as a convolution.
    result = [0] * len(signal)
    mask_len = len(mask)
    half = mask_len // 2
    for i in range(len(signal)):
        val = 0
        for j in range(mask_len):
            idx = i - (half - j)
            if 0 <= idx < len(signal):
                val += signal[idx] * mask[j]
        result[i] = val
    return result
```

**Pseudocode (Linear B-spline 1D Decoding):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decode_1d_linear(approx, details):
    """
    Linear B-spline wavelet decoding step.
    Sequentially execute s-lift(-1/4, 1) and w-lift(1/4, 1).
    """
    # Step 1: s-lift(-1/4, 1)
    # Mask: (-1/4, 1, -1/4) applied to approx?
    # Source [S2, unofficial]: s-lift(-1/4, 1)
    # We apply the mask to the approximation coefficients.
    updated_approx = apply_mask(approx, [-0.25, 1.0, -0.25])
    
    # Step 2: w-lift(1/4, 1)
    # Mask: (1/4, 1, 1/4)
    # We apply the mask to the details? Or combine?
    # In lifting, reconstruction reverses the steps.
    # [G] Standard lifting reconstruction: w_new = w + u * s.
    # Here we apply masks.
    reconstructed = apply_mask(updated_approx, [0.25, 1.0, 0.25]) + details # [G] Assuming additive combination for detail reintroduction
    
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
Reconstruct the signal $s$ and wavelet coefficients $w$ using the lifting scheme: $s = \text{lift}(-\sim, l)$; $w = \text{lift}(\sim, l)$; $s = \text{lift}(\sim, \sim)$ [S4].

### Cubic B-spline wavelet decomposition
Decompose the signal $s$ and wavelet coefficients $w$ using the inverse lifting operations in reverse order: $s = \text{lift}(-\sim, 2)$; $e = be + 2a\sim e$; $v = b2v - 4a2fv e be + 2aVe$; $+ 4aE..$ 2D $w\text{-lift}(a, b) : i- f G b2f - 4a2Vf + 4aGf$ [S4].

## Operating characteristics
**Time and Memory Complexity:**
The method uses narrow filters where only adjacent vertices are used, decomposing the computation into several steps [S3, unofficial]. This reduces the number of operations compared to full filter banks [S1]. The scheme supports out-of-core data exploration and view-dependent visualization by reducing I/O performance bottlenecks [S2, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
The scheme generalizes to 4D and supports hexadectree organization, allowing for fine granularity and high adaptivity in spatial dimensions [S2, unofficial].

**Strengths and Limitations:**
-   **Strengths:** Generates best approximations in a multiresolution hierarchy; avoids over- and undershoots common in standard subdivision wavelets; preserves isosurface topology; narrow masks support out-of-core exploration; one subband per level for any dimension [S1][S2, S3, unofficial].
-   **Limitations:** Standard $4^{1/2}$ subdivision wavelets can lead to over- and undershoots, disturbing visualization and causing topological changes [S2, S3, unofficial]. The scheme requires careful handling of boundary cases and extraordinary vertices [S3, unofficial][S4].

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

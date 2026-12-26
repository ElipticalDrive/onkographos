# n 2-subdivision with lifting scheme

Also called: Linsen et al. n 2-subdivision, Linsen et al. n 2-subdivision with lifting scheme, n 2-subdivision

## Overview
The n 2-subdivision with lifting scheme is a multi-resolution analysis method for volume data that constructs a hierarchy of B-spline filters where each finer resolution level doubles the mesh size [S1]. It solves the problem of efficient, adaptable level-of-detail representation by using the lifting scheme to create an in-place, lossless family of bases with narrow support [S1].

## How it works
**Inputs:** A scalar volume dataset $V$ on a regular grid [G].
**Outputs:** A multi-resolution hierarchy consisting of coarse approximation coefficients and detail (wavelet) coefficients [G].

**Data Structures:**
The data is stored in an in-place hierarchical structure [S1]. For a given level $n$, the data consists of coarse approximation coefficients $f_{\text{coarse}}$, fine approximation coefficients $f_{\text{fine}}$, and detail coefficients $d$ [G]. The layout typically interleaves or separates coarse and fine samples depending on the implementation of the in-place lifting [G].

**Parameters:**
* **Basis Type:** Bilinear B-spline wavelets are suggested to offer the best space-time tradeoff [S1].
* **Coefficients:** The lifting coefficients are rational numbers [S2, unofficial]. For bilinear B-splines, the standard coefficients are $0.25$ ($1/4$) and $0.5$ ($1/2$) [S2, unofficial]. Other variants use coefficients such as $3/2$, $3/4$, $1/3$, $4$, and $6$ [S2, unofficial]. The specific values depend on the order of the B-spline basis used [G].

**Steps:**
The method applies a lifting scheme to transform grid samples [S2, unofficial]. Separable bases allow direct application to higher-dimensional scalar fields [S1].

1. **s-lift (Predict):** Compute detail coefficients $d$ by subtracting a weighted average of neighboring coarse samples from the fine sample:
   $$d = f_{\text{fine}} - 0.25 \times (f_{\text{left}} + f_{\text{right}})$$ [S2, unofficial].

2. **w-lift (Update):** Update coarse approximation coefficients to preserve data moments:
   $$f_{\text{coarse}} = f_{\text{coarse}} + 0.5 \times d$$ [S2, unofficial].

**Inverse Transform (Decoding):**
To reconstruct the fine grid from the coarse approximation and detail coefficients:

1. **Inverse s-lift:**
   $$f_{\text{fine}} = d + 0.25 \times (f_{\text{left}} + f_{\text{right}})$$ [S2, unofficial].

2. **Inverse w-lift:**
   $$f_{\text{coarse}} = f_{\text{coarse}} - 0.5 \times d$$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_lift(fine, coarse):
    """
    Performs the lifting scheme to decompose fine grid into coarse and detail.
    fine: list of approximation coefficients at level n (length 2*N)
    coarse: list of approximation coefficients at level n-1 (length N)
    Returns: detail coefficients d, updated coarse
    """
    N = len(coarse)
    d = [0.0] * N
    updated_coarse = [0.0] * N
    for i in range(N):
        f_fine = fine[2 * i + 1]
        f_left = coarse[i]
        f_right = coarse[i + 1] if i + 1 < N else coarse[i] # Boundary handling [G]
        d[i] = f_fine - 0.25 * (f_left + f_right)
        updated_coarse[i] = coarse[i] + 0.5 * d[i]
    return d, updated_coarse

def inverse_lift(d, coarse):
    """
    Reconstructs fine grid from coarse and detail.
    d: detail coefficients (length N)
    coarse: approximation coefficients at level n-1 (length N)
    Returns: fine array at level n (length 2*N)
    """
    N = len(coarse)
    fine = [0.0] * (2 * N)
    for i in range(N):
        f_left = coarse[i]
        f_right = coarse[i + 1] if i + 1 < N else coarse[i] # Boundary handling [G]
        fine[2 * i + 1] = d[i] + 0.25 * (f_left + f_right)
        fine[2 * i] = coarse[i]
    return fine
```

**Edge Cases and Pitfalls:**
* **Precision:** Precision issues may arise from high-degree polynomial terms (up to degree 4) in higher-order variants [S2, unofficial].
* **Artifacts:** Narrow filters may introduce reconstruction artifacts [S1].
* **Boundaries:** Boundary conditions require handling for edge samples [G].

## Subtopics

### n-th-root-of-2 Subdivision with lifting scheme
Uses rational coefficients such as $3/2$, $3/4$, $1/3$, $4$, and $6$ to define the wavelet basis [S2, unofficial]. The lifting steps involve more complex polynomial terms (up to degree 4) compared to the bilinear case, increasing computational cost and precision sensitivity [S2, unofficial]. Choose this when a different refinement ratio is required for the multi-resolution hierarchy [G].

## Operating characteristics
* **Memory Complexity:** The method is in-place and lossless [S1].
* **Performance:** Bilinear B-spline wavelets offer the best space-time tradeoff [S1].
* **Strengths:** Adaptable level-of-detail, narrow support (fewer data samples needed in memory), and lossless reconstruction [S1].
* **Limitations:** Narrow filters may introduce reconstruction artifacts [S1], and higher-order variants may have precision issues [S2, unofficial].
* **When to use:** When efficient multi-resolution representation and fast rendering with error bounds are required [S1].

## Background
Presented by Linsen et al. [S1] as a hierarchy of B-spline filters for n-variate multi-resolution analysis, the method builds on the B-spline Wavelet Lifting Scheme [7585-b-spline-wavelet-lifting-scheme.md] and relates to diamonds introduced in earlier works [S1]. Separable bases allow direct application to higher-dimensional scalar fields [S1]. The specific lifting coefficients and formulas for the n-th root of 2 subdivision are detailed in [S2, unofficial].

## Sources
[S1] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
[S2] Wavelet-based multiresolution with n-th-root-of-2 Subdivision, https://digital.library.unt.edu/ark:/67531/metadc1406727/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)

# n 2-subdivision with lifting scheme

Also called: Linsen et al. n 2-subdivision, Linsen et al. n 2-subdivision with lifting scheme, n 2-subdivision

## Overview
The n 2-subdivision with lifting scheme is a multi-resolution analysis method for volume data that constructs a hierarchy of B-spline filters where each finer resolution level doubles the mesh size [S1]. It solves the problem of efficient, adaptable level-of-detail representation by using the lifting scheme to create an in-place, lossless family of bases with narrow support [S1]. It is distinguished from its parent, the B-spline Wavelet Lifting Scheme, by its specific application of the $\sqrt{2}$-subdivision refinement rule to the B-spline basis, and from its siblings by its focus on the specific $\sqrt{2}$-subdivision hierarchy structure rather than general quadtree masks or linear decomposition [S1].

## How it works
**Inputs:** A scalar volume dataset $V$ on a regular grid [G].
**Outputs:** A multi-resolution hierarchy consisting of coarse approximation coefficients and detail (wavelet) coefficients [G].

**Data Structures:**
The data is stored in a hierarchical structure [G]. For a given level $n$, the data consists of:
1. `f_coarse`: The approximation coefficients at level $n-1$.
2. `f_fine`: The approximation coefficients at level $n$ (before lifting).
3. `d`: The detail (wavelet) coefficients at level $n$.

The layout is typically stored in-place or as a flat array where coarse and fine samples are interleaved or stored in separate buffers depending on the implementation of the in-place lifting [G].

**Parameters:**
* **Basis Type:** Bilinear B-spline wavelets are suggested to offer the best space-time tradeoff [S1].
* **Coefficients:** The lifting coefficients are rational numbers. For bilinear B-splines, the standard coefficients are $0.25$ ($1/4$) and $0.5$ ($1/2$) [S2, unofficial]. Other variants use coefficients such as $3/2$, $3/4$, $1/3$, $4$, and $6$ [S2, unofficial]. The specific values depend on the order of the B-spline basis used [G].

**Steps:**
The method uses a two-step lifting scheme (Predict and Update) to transform the fine grid samples into coarse approximations and detail coefficients [S1].

1. **Predict Step (s-lift):** Compute the detail coefficients $d$ by predicting the fine samples from their neighbors and subtracting the prediction from the actual fine samples [S2, unofficial].
   $$d = f_{\text{fine}} - 0.25 \times (f_{\text{left}} + f_{\text{right}})$$

2. **Update Step (w-lift):** Update the coarse approximation coefficients to preserve the mean (or other moments) of the data [S2, unofficial].
   $$f_{\text{coarse}} = f_{\text{coarse}} + 0.5 \times d$$

**Inverse Transform (Decoding):**
To reconstruct the fine grid from the coarse approximation and detail coefficients:

1. **Inverse Update:**
   $$f_{\text{coarse}} = f_{\text{coarse}} - 0.5 \times d$$ [S2, unofficial].

2. **Inverse Predict:**
   $$f_{\text{fine}} = d + 0.25 \times (f_{\text{left}} + f_{\text{right}})$$ [S2, unofficial].

**Pseudocode:**
The following pseudocode implements the forward and inverse lifting steps for a 1D slice, which can be applied separably to higher dimensions [S1].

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
    
    # Step 1: Predict (s-lift)
    for i in range(N):
        f_fine = fine[2 * i + 1]
        f_left = coarse[i]
        f_right = coarse[i + 1] if i + 1 < N else coarse[i] # Boundary handling [G]
        d[i] = f_fine - 0.25 * (f_left + f_right)
        
    # Step 2: Update (w-lift)
    for i in range(N):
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
    
    # Inverse Predict: f_fine = d + 0.25 * (f_left + f_right)
    for i in range(N):
        f_left = coarse[i]
        f_right = coarse[i + 1] if i + 1 < N else coarse[i] # Boundary handling [G]
        fine[2 * i + 1] = d[i] + 0.25 * (f_left + f_right)
        
    # Even indices in fine are the coarse samples
    for i in range(N):
        fine[2 * i] = coarse[i]
        
    return fine
```

**Edge Cases and Pitfalls:**
* **Precision:** The lifting formulas involve rational coefficients, and higher-order variants may involve high-degree polynomial terms (up to degree 4) which can introduce precision issues or computational cost if not optimized [S2, unofficial].
* **Boundaries:** Boundary conditions for the volume data must be handled when computing neighbors for samples at the edge of the domain [G].
* **Degenerate Input:** The method assumes a regular grid structure compatible with $\sqrt{2}$-subdivision [G].

## Subtopics

### n-th-root-of-2 Subdivision with lifting scheme
A variant where the subdivision factor is the $n$-th root of $2$, rather than just $\sqrt{2}$ [S2, unofficial]. It uses rational coefficients such as $3/2$, $3/4$, $1/3$, $4$, and $6$ to define the wavelet basis [S2, unofficial]. The lifting steps involve more complex polynomial terms (up to degree 4) compared to the bilinear case, increasing computational cost and precision sensitivity [S2, unofficial]. Choose this when a different refinement ratio is required for the multi-resolution hierarchy [G].

## Operating characteristics
* **Memory Complexity:** The method is in-place and lossless [S1].
* **Performance:** Bilinear B-spline wavelets offer the best space-time tradeoff [S1].
* **Strengths:** Adaptable level-of-detail, narrow support (fewer data samples needed in memory), and lossless reconstruction [S1].
* **Limitations:** May introduce reconstruction artifacts if the filter is too narrow [S1], and higher-order variants may have precision issues [S2, unofficial].
* **When to use:** When efficient multi-resolution representation and fast rendering with error bounds are required [S1].

## Background
The method was introduced by Linsen et al. [S1]. It is part of the broader family of wavelet-based compression and multi-resolution analysis techniques for volume rendering [S1]. It builds on the B-spline Wavelet Lifting Scheme [7585-b-spline-wavelet-lifting-scheme.md] and relates to the diamonds introduced in earlier works [S1]. The specific lifting coefficients and formulas for the $n$-th root of $2$ subdivision are detailed in [S2, unofficial].

## Sources
[S1] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
[S2] Wavelet-based multiresolution with n-th-root-of-2 Subdivision, https://digital.library.unt.edu/ark:/67531/metadc1406727/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)

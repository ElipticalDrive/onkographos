# Spread-space MIP chain with luminance weighting

Also called: Luminance-weighted MIP chain, Masked MIP chain

## Overview
This method constructs a multi-resolution pyramid (MIP chain) for volume rendering that prevents illumination leaking artifacts by masking out low-standard-deviation pixels before blurring [S1, unofficial]. It differs from its parent [Streaming MIP Implementation (Basic)](1803-streaming-mip-implementation-basic.md) by introducing an auxiliary mask $\mathbb{M}$ and an auxiliary spreading-width chain $\mathbf{W}$, ensuring that bright objects with small spatial extent do not bleed into dark backgrounds at coarse levels [S1, unofficial].

## How it works
**Inputs:**
- $\mathbf{L}_{\text{sc}}^{[0]}$: The scattering luminance image at level 0 [S1, unofficial].
- $\mathbf{W}^{[0]}$: The spreading width (standard deviation) image at level 0 [S1, unofficial].
- $K$: The number of MIP levels to generate [S1, unofficial].
- $c$: A constant defining the base threshold distance (from Equation 3.7 in [S1, unofficial]).
- $\varepsilon$: The masking threshold width parameter [S1, unofficial].

**Outputs:**
- $\mathbb{L}_{\text{sc}}^{[0...K]}$: The MIP chain of scattering images [S1, unofficial].
- $\mathbf{W}^{[0...K]}$: The MIP chain of spreading widths [S1, unofficial].
- $\mathbf{M}^{[1...K]}$: The auxiliary masks used during construction [S1, unofficial].

**Data Structures:**
- Images are 2D arrays of floating-point values [G].
- $\mathbb{L}_{\text{sc}}^{[k]}$ and $\mathbf{W}^{[k]}$ have dimensions $W/2^k \times H/2^k$ [G].
- $\mathbf{M}^{[k]}$ has dimensions $W/2^k \times H/2^k$ with values in $[0, 1]$ [G].

**Parameters:**
- $T_k$: Threshold distance for level $k$, defined as $T_k = c \cdot 2^{k-1}$ [S1, unofficial].
- $\varepsilon$: Width of the smoothstep transition. Typical value $\varepsilon = 2$ reduces flickering; values $\varepsilon < 0.5$ cause high flickering [S1, unofficial].

**Steps:**

1. **Initialize Level 0:**
   Set $\mathbf{W}^{[0]}$ to the input spreading width [S1, unofficial]. Set $\mathbb{L}_{\text{sc}}^{[0]}$ to the input scattering luminance [S1, unofficial].

2. **Iterate for $k = 1$ to $K$:**
   
   a. **Compute Auxiliary Luminance Mask $\mathbf{Y}^{[k]}$:**
      Compute the absolute RGB luminance of the scattering image from the previous level:
      $$ \mathbf{Y}^{[k]} = y(\mathbb{L}_{\text{sc}}^{[k-1]}) $$
      where $y(\mathbf{C})$ converts an RGB color $\mathbf{C}$ to a scalar luminance value [S1, unofficial].

   b. **Compute Luminance-Weighted Spreading Width $\mathbf{W}^{[k]}$:**
      Compute the next level of the spreading width chain using luminance-weighted averaging [S1, unofficial]. Convolve with a uniform distribution $\mathcal{U}$ (box filter) of the same size as the Gaussian filter $\mathcal{G}$:
      $$ \mathbf{W}^{[k]} = \frac{\left( \mathbf{Y}^{[k]} \cdot \mathbf{W}^{[k-1]} \right) * \mathcal{U}}{\mathbf{Y}^{[k]} * \mathcal{U}} $$
      This step prefers the standard deviation of brighter pixels [S1, unofficial].

   c. **Compute Auxiliary Mask $\mathbf{M}^{[k]}$:**
      Define the mask using smoothstep based on the spreading width from the *previous* level $\mathbf{W}^{[k-1]}$:
      $$ \mathbf{M}^{[k]} = \text{smoothstep}\left(T_k, (1 + \varepsilon) \cdot T_k, \mathbf{W}^{[k-1]}\right) $$
      where $\text{smoothstep}(e_1, e_2, x)$ returns 0 for $x \le e_1$, 1 for $x \ge e_2$, and interpolates smoothly between 0 and 1 for $e_1 < x < e_2$ [S1, unofficial].

   d. **Compute Scattering Image $\mathbb{L}_{\text{sc}}^{[k]}$:**
      Apply the mask to the previous level's scattering image and convolve with the discrete Gaussian filter $\mathcal{G}$:
      $$ \mathbb{L}_{\text{sc}}^{[k]} = \left( \mathbf{M}^{[k]} \cdot \mathbb{L}_{\text{sc}}^{[k-1]} \right) * \mathcal{G} $$
      This prevents low-$W$ pixels from propagating to high MIP levels, reducing illumination leaking [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_spread_space_mip_chain(L_sc_0, W_0, K, c, epsilon):
    """
    Builds the spread-space MIP chain with luminance weighting.
    
    Args:
        L_sc_0: 2D list of lists, scattering luminance at level 0.
        W_0: 2D list of lists, spreading width at level 0.
        K: int, number of MIP levels to generate.
        c: float, constant for threshold distance.
        epsilon: float, masking threshold width.
        
    Returns:
        L_sc_chain: list of 2D lists, MIP chain of scattering images.
        W_chain: list of 2D lists, MIP chain of spreading widths.
    """
    L_sc_chain = [L_sc_0]
    W_chain = [W_0]
    
    def convolve_2d(image, kernel):
        h, w = len(image), len(image[0])
        kh, kw = len(kernel), len(kernel[0])
        pad_h, pad_w = kh // 2, kw // 2
        padded = [[0.0] * (w + 2 * pad_w) for _ in range(h + 2 * pad_h)]
        for i in range(h):
            for j in range(w):
                padded[i + pad_h][j + pad_w] = image[i][j]
        result = [[0.0] * w for _ in range(h)]
        for i in range(h):
            for j in range(w):
                acc = 0.0
                for ki in range(kh):
                    for kj in range(kw):
                        acc += padded[i + ki][j + kj] * kernel[ki][kj]
                result[i][j] = acc
        return result

    def downsample(image):
        h, w = len(image), len(image[0])
        return [[image[i][j] for j in range(0, w, 2)] for i in range(0, h, 2)]

    def luminance(C):
        return [[0.299 * C[i][j][0] + 0.587 * C[i][j][1] + 0.114 * C[i][j][2] for j in range(len(C[0]))] for i in range(len(C))]

    def smoothstep(e1, e2, x):
        if e1 >= e2:
            return [[1.0 if x[i][j] >= e1 else 0.0 for j in range(len(x[0]))] for i in range(len(x))]
        t = [[max(0.0, min(1.0, (x[i][j] - e1) / (e2 - e1))) for j in range(len(x[0]))] for i in range(len(x))]
        return [[ti * ti * (3.0 - 2.0 * ti) for ti in row] for row in t]

    # Standard filters (3x3 kernels)
    U = [[1.0/9.0]*3 for _ in range(3)]
    G = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    G = [[v/16.0 for v in row] for row in G]

    for k in range(1, K + 1):
        # 1. Compute auxiliary luminance mask Y[k]
        Y_k = luminance(L_sc_chain[k-1])
        
        # 2. Compute luminance-weighted spreading width W[k]
        weighted_sum = convolve_2d([[Y_k[i][j] * W_chain[k-1][i][j] for j in range(len(Y_k[0]))] for i in range(len(Y_k))], U)
        weight_sum = convolve_2d(Y_k, U)
        W_k = [[weighted_sum[i][j] / (weight_sum[i][j] + 1e-8) for j in range(len(weighted_sum[0]))] for i in range(len(weighted_sum))]
        W_chain.append(W_k)
        
        # 3. Compute auxiliary mask M[k]
        T_k = c * (2 ** (k - 1))
        M_k = smoothstep(T_k, (1 + epsilon) * T_k, W_chain[k-1])
        
        # 4. Compute scattering image L_sc[k]
        masked_L = [[M_k[i][j] * L_sc_chain[k-1][i][j] for j in range(len(M_k[0]))] for i in range(len(M_k))]
        L_sc_k = convolve_2d(masked_L, G)
        L_sc_chain.append(L_sc_k)
        
        # Downsample all chains for next level
        L_sc_chain[k] = downsample(L_sc_chain[k])
        W_chain[k] = downsample(W_chain[k])
        
    return L_sc_chain, W_chain
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** In the luminance-weighted average for $\mathbf{W}^{[k]}$, if $\mathbf{Y}^{[k]} * \mathcal{U}$ is zero (no bright pixels), add a small epsilon to the denominator [G].
- **Flickering:** Low values of $\varepsilon$ (e.g., $\varepsilon < 0.5$) cause high flickering. Use $\varepsilon = 2$ to reduce flickering [S1, unofficial].
- **Threshold Scaling:** The threshold $T_k$ scales with $2^{k-1}$ [S1, unofficial]. Ensure $c$ is chosen appropriately for the scene's scale [G].

## Subtopics

### [Luminance Weighted MIP Map Filtering](9099-luminance-weighted-mip-map-filtering.md)
Luminance Weighted MIP Map Filtering is a technique to reduce illumination leaking artifacts in Gaussian MIP map blurring by using an auxiliary mask $\mathbb{M}$ to prevent low-standard-deviation pixels from propagating to high MIP levels. It differs from its parent [Spread-space MIP chain with luminance weighting](9093-spread-space-mip-chain-with-luminance-weighting.md) by masking out low-$W$ pixels before blurring, preventing illumination leaking seen in naive MIP maps where bright low-$W$ objects leak into dark high-$W$ backgrounds.

### MIPRGB
MIPRGB is a variant of MIP0 that maps all three spatial dimensions of the maximum intensity voxel directly to the RGB color channels, providing a qualitative visualization of spatial and spectral coordinates without a color bar [S2]. It is used when one needs to visualize the 3D location of the maximum value in a spectral cube [S2].

**Steps:**
1. **Transfer Function:**
   - Input: `cube` (3D array), `val` (current voxel value), `loc` (current location), `max_val` (initialized to smallest possible value), `maxloc` (initialized to 0) [S2].
   - If `val >= max_val`:
     - `max_val = val`
     - `maxloc = loc`
   - Return `max_val`, `maxloc` [S2].

2. **Set Fragment:**
   - Input: `maxval`, `maxloc` [S2].
   - `fragment.r = maxloc.z`
   - `fragment.g = maxloc.y`
   - `fragment.b = maxloc.x`
   - `fragment.a = maxval`
   - Return `fragment` [S2].

**Parameters:**
- `cube`: The 3D array of spectral cube data [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Effectively reduces illumination leaking artifacts compared to naive MIP maps [S1, unofficial].
- **Limitations:** Requires computing and storing an auxiliary spreading width chain $\mathbf{W}$ [S1, unofficial]. Sensitive to the parameter $\varepsilon$; incorrect values can cause flickering [S1, unofficial].
- **When to Use:** When rendering participating media or volumes where bright, small-scale features should not blur into dark regions at coarse MIP levels [G].
- **When Not to Use:** When memory is constrained and the auxiliary chains are prohibitive, or when illumination leaking is not a significant visual artifact in the scene [G].

## Background
The method is based on the work of Elek et al. [2013], as cited in [S1, unofficial]. It was developed to improve real-time light transport in analytically integrable participating media by addressing artifacts in MIP map filtering [S1, unofficial]. The approach introduces an auxiliary mask and spreading width chain to weight the blurring process based on luminance and spatial extent [S1, unofficial].

## Sources
[S1] Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
[S2] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26

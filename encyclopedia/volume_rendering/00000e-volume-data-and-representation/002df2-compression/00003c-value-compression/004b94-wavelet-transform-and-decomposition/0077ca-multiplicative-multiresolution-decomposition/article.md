# Multiplicative Multiresolution Decomposition

Also called: 1D MMD, 2D MMD, MMD analysis, MMD synthesis

## Overview
Multiplicative Multiresolution Decomposition (MMD) is a nonlinear filter bank technique for volumetric image compression that exploits multiplicative relationships between pixel pairs to generate low and high frequency coefficients [S1]. It is designed to produce many zero coefficients in homogeneous regions, similar to wavelet transforms, but achieves this through a nonlinear ratio-based analysis rather than linear convolution [S1]. Unlike linear wavelet transforms which rely on additive differences, MMD uses a multiplicative structure to enhance coefficient sparsity in medical images, which often contain large uniform areas [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 1D signal segment (or 2D/3D volume slice) $x$ [S1].
*   **Output:** Low frequency coefficients $Y_1$ and quantized high frequency coefficients $Y'2$ [S1].

**Data Structures:**
The method operates on polyphase components [S1]. For an input signal $x$, the polyphase components $x_i[n]$ for $i \in \{1, 2\}$ are defined as:
$$x_i[n] = x[2(n-1)+i]$$
The filters are also defined in polyphase form [S1]. The linear analysis filter $h_i$ and synthesis filter $f_i$ are:
$$h_i[k] = h[2(k-1)+i]$$
$$f_i[k] = f[2(k-1)+i]$$
Perfect reconstruction requires $f_i[k] = h_i^{-1}[k]$ [S1].

**Parameters:**
*   $C1$: A positive scalar used to amplify pixels before calculating high frequency coefficients. Typical value: 50000 [S1].
*   $\beta$: A positive scalar used in the calculation of high frequency coefficients. Typical value: 1.0 [S1].
*   $C2$: A positive scalar used to scale the difference $(Y2 - \beta)$. Values vary by decomposition level and axis [S1].
*   $\alpha$: An offset value representing the smallest value of $((Y2 - \beta) \times C2)$ obtained when $Y2 > \beta$ and $x'_2 - x'_1 = 1$. This maximizes zero coefficients [S1].

**Steps:**

1.  **Polyphase Decomposition:** Split the input signal $x$ into two polyphase components $x_1$ and $x_2$ using $x_i[n] = x[2(n-1)+i]$ [S1].
2.  **Amplification:** Calculate modified inputs $x'_i$ by adding $C1$ to each component:
    $$x'_i = x_i + C1 \quad \forall i \in \{1,2\}$$
    This prevents division by zero and handles negative values if present [S1].
3.  **High Frequency Calculation (Nonlinear Analysis):** Compute the high frequency coefficients $Y2$ using the nonlinear analysis filter $D$:
    $$Y2 = \begin{cases} \beta \frac{x'_2}{x'_1}, & x'_1 \geq x'_2 \\ \beta \left( 2 - \frac{x'_1}{x'_2} \right), & x'_1 < x'_2 \end{cases}$$
    In homogeneous regions where $x'_1 \approx x'_2$, $Y2$ approaches $\beta$ [S1].
4.  **Quantization/Scaling of High Frequency Coefficients:** To maximize zero coefficients, subtract $\beta$ and scale by $C2$, then apply offset $\alpha$:
    $$Y'2 = \lfloor (Y2 - \beta) \times C2 - \alpha \rfloor$$
    The offset $\alpha$ is defined as the minimum value of $((Y2 - \beta) \times C2)$ obtained when $Y2 > \beta$ and $x'_2 - x'_1 = 1$ [S1].
5.  **Low Frequency Calculation (Linear Analysis):** Compute the low frequency coefficients $Y_1$ using the linear analysis filter $h_i$ on the original (non-amplified) polyphase components $x_i$ [S1]. The source specifies that the low frequency coefficients are used in the next step without the $C1$ coefficient [S1].
6.  **Recursive Decomposition:** For subsequent levels, treat the low frequency sub-band $Y_1$ as the new input signal [S1]. Split $Y_1$ into polyphase components and repeat steps 1–5 [S1]. The value of $C2$ must increase for all MMD techniques after each 1D MMD filter application to maintain lossless compression, because low-pass MMD coefficients increase in magnitude after each filter application [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def convolve(signal, kernel):
    """Standard 1D convolution."""
    out_len = len(signal) + len(kernel) - 1
    out = [0.0] * out_len
    for n in range(len(signal)):
        for k in range(len(kernel)):
            out[n + k] += signal[n] * kernel[k]
    return out

def mmd_analysis(x, C1, beta, C2, alpha, h_i):
    """
    Performs one level of 1D MMD analysis.
    x: Input 1D array (list of numbers).
    C1: Amplification scalar.
    beta: High freq baseline scalar.
    C2: Scaling scalar for high freq.
    alpha: Offset scalar for high freq.
    h_i: Linear analysis filter coefficients (list of two lists: [h1, h2]).
    Returns: Y1 (low freq), Y2_quant (quantized high freq).
    """
    # Step 1: Polyphase decomposition (0-based indexing maps to 1-based math)
    x1 = x[0::2]
    x2 = x[1::2]
    if len(x1) != len(x2):
        x2.append(0.0)  # [G] Pad to match lengths for implementation safety

    # Step 2: Amplification
    x1_p = [v + C1 for v in x1]
    x2_p = [v + C1 for v in x2]

    # Step 3: High frequency calculation
    Y2 = []
    for i in range(len(x1_p)):
        if x1_p[i] >= x2_p[i]:
            Y2.append(beta * x2_p[i] / x1_p[i])
        else:
            Y2.append(beta * (2.0 - x1_p[i] / x2_p[i]))

    # Step 4: Quantization/Scaling
    Y2_quant = [math.floor((y - beta) * C2 - alpha) for y in Y2]

    # Step 5: Low frequency calculation
    # Convolve x1 with h1 and x2 with h2, then sum
    conv1 = convolve(x1, h_i[0])
    conv2 = convolve(x2, h_i[1])
    Y1 = [c1 + c2 for c1, c2 in zip(conv1, conv2)]

    return Y1, Y2_quant

def mmd_synthesis(Y1, Y2_quant, C1, beta, C2, alpha, f_i):
    """
    Performs one level of 1D MMD synthesis.
    Y1: Low frequency coefficients.
    Y2_quant: Quantized high frequency coefficients.
    f_i: Linear synthesis filter coefficients (list of two lists: [f1, f2]).
    Returns: Reconstructed signal x.
    """
    # Step 1: De-quantize Y2
    Y2 = [((y + alpha) / C2) + beta for y in Y2_quant]

    # Step 2: Recover ratio x2'/x1' from Y2
    ratio = []
    for y in Y2:
        if y <= beta:  # Corresponds to x1' >= x2' case
            ratio.append(y / beta)
        else:          # Corresponds to x1' < x2' case
            ratio.append(2.0 - (y / beta))

    # Step 3: Recover amplified polyphase components x1', x2' using synthesis filter components
    # r1 = 1 / (1 + r), r2 = r * r1 [S1]
    x1_p = []
    x2_p = []
    for r in ratio:
        r1 = 1.0 / (1.0 + r)
        r2 = r * r1
        x1_p.append(r1)  # [G] Standard lifting/synthesis mapping for this filter bank
        x2_p.append(r2)  # [G] Standard lifting/synthesis mapping for this filter bank

    # Step 4: Subtract amplification to recover original polyphase components
    x1 = [v - C1 for v in x1_p]
    x2 = [v - C1 for v in x2_p]

    # Step 5: Inverse linear filter to recover baseband signals
    # f_i is the inverse of h_i. Standard polyphase reconstruction applies f_i to Y1.
    rec1 = convolve(Y1, f_i[0])
    rec2 = convolve(Y1, f_i[1])
    
    # Trim to original length if convolution expanded it
    orig_len = len(x1) + len(x2)
    rec1 = rec1[:orig_len // 2]
    rec2 = rec2[:orig_len // 2]

    # Step 6: Interleave to reconstruct x
    x_rec = [0.0] * (len(rec1) + len(rec2))
    x_rec[0::2] = rec1
    x_rec[1::2] = rec2

    return x_rec
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** The amplification $C1$ prevents $x'_i$ from being zero. $C1$ must be large enough to handle the minimum possible value in $x_i$ [S1].
*   **Coefficient Growth:** Low-pass MMD coefficients increase in magnitude after each 1D MMD filter application. To maintain lossless compression with a constant $C1$, the value of $C2$ must increase for all MMD techniques after each 1D MMD filter [S1].
*   **Homogeneous Regions:** The method is designed such that in homogeneous regions, $Y2$ becomes $\beta$, leading to $Y'2 = 0$ after quantization to maximize zero coefficients and reduce bit rates while maintaining lossless reconstruction [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The scheme achieves lowest bit rates compared to classical wavelet coders such as 3D SPIHT and JP3D for lossless compression of volumetric medical images [S1].
*   **Strengths:** Produces many zero coefficients in homogeneous regions, leading to efficient lossless compression for medical images [S1].
*   **Limitations:** Requires careful tuning of parameters $C1, \beta, C2, \alpha$ [S1].
*   **When to use:** Lossless compression of volumetric medical images with large homogeneous regions [S1].
*   **When not to use:** Not specified in the sources [S1].

## Background
Multiplicative Multiresolution Decomposition (MMD) was proposed for lossless compression of volumetric medical images [S1]. It is based on the MMD technique originally used in speckle reduction [S1]. The method integrates MMD into a lossless compression scheme by applying MMD/wavelet or MMD transform to each slice, after an inter-slice filter employing wavelet transform and motion compensation is used [S1]. The resulting sub-bands are coded by the 3D zero-tree algorithm SPIHT [S1].

## Sources
[S1] Multiplicative Multiresolution Decomposition for Lossless Volumetric Medical Images Compression, https://doi.org/10.3311/ppee.20256, fetched 2026-10-30

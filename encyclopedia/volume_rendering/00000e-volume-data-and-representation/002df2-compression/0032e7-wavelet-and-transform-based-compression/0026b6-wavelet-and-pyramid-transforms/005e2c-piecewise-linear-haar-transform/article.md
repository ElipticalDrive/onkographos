# Piecewise-Linear Haar Transform

Also called: PLHaar, PLHaar Transform, Piecewise-Linear Haar

## Overview
The Piecewise-Linear Haar (PLHaar) transform is an $n$-bit to $n$-bit wavelet transform used for volume and image compression that applies an octant-dependent rotation to input sample pairs [S1, unofficial]. Unlike the standard Haar, CFH, and S transforms, PLHaar does not preserve averages, which causes reconstructed pixels to drift toward the global average when high-pass coefficients are thresholded [S1, unofficial]. It is distinguished from its siblings by its continuity across octant boundaries, making it suitable for lossy coding without the discontinuities found in other integer transforms, and by its ability to function as an involution using a single lookup table for both forward and inverse operations [S1, unofficial].

## How it works
**Inputs and Outputs:**
The transform operates on pairs of integer input values $(A, B)$, typically representing adjacent samples in a 1D signal or volume slice [S1, unofficial]. The output is a pair of coefficients $(L, H)$, where $L$ is the low-pass (approximation) coefficient and $H$ is the high-pass (detail) coefficient [S1, unofficial]. The transform is applied recursively to the $L$ coefficients until a single low-pass coefficient remains [S1, unofficial].

**Data Structures:**
The implementation relies on a lookup table (LUT) or direct computation of rotation matrices indexed by the octant of the input point $(A, B)$ [S1, unofficial]. The LUT maps input pairs $(A, B)$ to output pairs $(L, H)$ [S1, unofficial].

**Formulas and Matrices:**
The transform is defined as a linear rotation in each octant:
$$
\begin{bmatrix} H \\ L \end{bmatrix} = R \begin{bmatrix} B \\ A \end{bmatrix}
$$
where $R$ is one of four matrices selected based on the octant containing $(A, B)$ [S1, unofficial]:
- Oct 1 or 5 ($0 \le B \le A$ or $0 \le -B \le -A$): $R = \begin{bmatrix} 1 & 1 \\ -1 & 0 \end{bmatrix}$ [S1, unofficial]
- Oct 2 or 6 ($0 \le A \le B$ or $0 \le -A \le -B$): $R = \begin{bmatrix} 0 & 1 \\ 1 & 1 \end{bmatrix}$ [S1, unofficial]
- Oct 3 or 7 ($0 \le -A \le B$ or $0 \le A \le -B$): $R = \begin{bmatrix} -1 & 1 \\ 0 & 1 \end{bmatrix}$ [S1, unofficial]
- Oct 4 or 8 ($0 \le B \le -A$ or $0 \le -B \le A$): $R = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$ [S1, unofficial]

**Involution Configuration:**
To make PLHaar an involution (where the forward and inverse transforms are identical), the second row of each $R$ matrix is negated [S1, unofficial]. This effectively adds a vertical flip to the low-pass coefficient $L$ after rotation, allowing the same procedure and lookup table to be used for both encoding and decoding [S1, unofficial].

**Verification and Entropy:**
Usability for compression is verified by iteratively transforming test data, applying the transform to the low-pass coefficients resulting from the previous iteration until a single low-pass coefficient remains [S1, unofficial]. The normalized zero-order entropy $E$ is then calculated as:
$$
E = \sum_i -p_i \times \log_{256} p_i
$$
where $p_i$ is the probability of coefficient value $i$ and the summation is taken over all nonzero $p_i$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plhaar_forward(A, B, involution=False):
    """
    Performs the Piecewise-Linear Haar transform on a pair of integer values.
    
    Args:
        A (int): First input value.
        B (int): Second input value.
        involution (bool): If True, negates the second row of the rotation matrix 
                           to enable a single LUT for forward and inverse passes.
                           
    Returns:
        tuple: (H, L) coefficients.
    """
    # Determine octant and compute coefficients based on Eq 9.4 and 9.5
    if B >= 0 and A >= 0:
        if B <= A:
            # Oct 1
            H = A + B
            L = -B
        else:
            # Oct 2
            H = A
            L = A + B
    elif B >= 0 and A < 0:
        if B <= -A:
            # Oct 4
            H = B
            L = A - B
        else:
            # Oct 3
            H = A - B
            L = A
    elif B < 0 and A < 0:
        if -B <= -A:
            # Oct 5
            H = A + B
            L = -B
        else:
            # Oct 6
            H = A
            L = A + B
    else: # B < 0 and A >= 0
        if -B <= A:
            # Oct 8
            H = B
            L = A - B
        else:
            # Oct 7
            H = A - B
            L = A
            
    # Apply involution configuration if enabled
    if involution:
        L = -L
        
    return H, L
```

**Parameters:**
*   **Bit Depth ($n$):** The number of bits per sample. The transform is strictly $n$-bit to $n$-bit [S1, unofficial].
*   **Involution Flag:** A boolean parameter determining whether the second row of the rotation matrix is negated [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Average Preservation:** PLHaar does not preserve averages [S1, unofficial]. For example, with original values $A=42$ and $B=50$, Haar produces $L=65.05$ and $H=-5.66$. If $H$ is thresholded to zero, the reconstructed $A$ and $B$ values are both $46$ (the average of $42$ and $50$) [S1, unofficial]. This causes a "fade to gray" artifact in multiscale decompositions when coefficient thresholding is significant [S1, unofficial].
*   **Continuity:** Unlike the S-Transform, PLHaar has no discontinuities or out-of-range values in its lookup table, ensuring smooth transitions for lossy coding [S1, unofficial].
*   **Octant Boundaries:** The transform is continuous across octant boundaries (e.g., $A=B$), but consistent matrix selection must be maintained at these boundaries [S1, unofficial].

## Subtopics

### S-Transform
The S-Transform is an integer-to-integer transform closely related to the Haar transform that eliminates dynamic range expansion (DRE) in the low-pass coefficients by "squashing" the range using the extra space in the non-normalized Haar range [S1, unofficial]. It exploits the fact that $H$ and $L$ share the same least-significant bit (LSB), allowing the low-pass values to be squashed without loss of information [S1, unofficial]. It is extremely fast and easy to implement, but produces high-pass coefficients with an expanded range, which is undesirable since high-pass coefficients are of greater interest when the transform terminates [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The transform operates in $O(1)$ time per sample pair [S1, unofficial]. The memory complexity for the lookup table is not given in the sources [S1, unofficial].

**Measured Performance:**
PLHaar results in a reduction in normalized zero-order entropy compared to S, TLHaar, and CFH transforms in all tested cases [S1, unofficial]. For images with narrow histograms enhanced by histogram expansion (e.g., 'WashSat'), PLHaar reduces entropy while CFH and S transforms actually increase it [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Continuous without discontinuities, suitable for both lossless and lossy coding, $n$-bit to $n$-bit (no dynamic range expansion), and can be implemented as an involution using a single lookup table for forward and inverse operations [S1, unofficial].
*   **Limitations:** Does not preserve averages, which causes a "fade to gray" artifact when high-pass coefficients are thresholded to zero [S1, unofficial].

**When to Use:**
Use PLHaar when a continuous, integer-to-integer transform is required for lossy compression, or when a single lookup table for forward and inverse transforms is desired for encoding/decoding efficiency [S1, unofficial].

## Background
The Piecewise-Linear Haar transform was introduced as a contribution to $n$-bit to $n$-bit transform research [S1, unofficial]. The name derives from the property that the transformation is linear within each octant [S1, unofficial]. It is interpreted as an involution involving rotations and flips [S1, unofficial].

## Sources
[S1] Length-Limited Data Transformation and Compression, https://digital.library.unt.edu/ark:/67531/metadc874691/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)

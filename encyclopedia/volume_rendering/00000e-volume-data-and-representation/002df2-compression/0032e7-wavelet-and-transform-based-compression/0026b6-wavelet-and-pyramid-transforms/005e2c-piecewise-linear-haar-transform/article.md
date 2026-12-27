# Piecewise-Linear Haar Transform

Also called: PLHaar, PLHaar Transform, Piecewise-Linear Haar

## Overview
The Piecewise-Linear Haar (PLHaar) transform is an $n$-bit to $n$-bit reversible wavelet transform used for volume data compression that eliminates dynamic range expansion while preserving continuity [S2]. Unlike the standard Haar transform, which expands the dynamic range of coefficients, PLHaar maps input values directly to output values within the same bit-width, making it suitable for hardware-constrained environments [S2]. It is distinct from its siblings, such as the [S-Transform](5377-b-spline-wavelet-compression.md) and [CFH Transform](5381-biorthogonal-wavelet-compression.md), because it is continuous and an involution, allowing it to be used for both lossy and lossless compression without the discontinuities or aliasing artifacts that plague other integer-to-integer methods [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
The transform operates on pairs of input values $(A, B)$ [S2]. It produces a pair of output coefficients $(L, H)$, where $L$ is the low-pass (approximation) coefficient and $H$ is the high-pass (detail) coefficient [S2]. The inputs and outputs are $n$-bit signed integers in the range $[-2^{n-1}, 2^{n-1} - 1]$ or unsigned integers in $[0, 2^n - 1]$ [S2].

**Data Structures:**
The transform is defined by a set of $2 \times 2$ matrices $R$ selected based on the octant of the input point $(A, B)$ in the $L_\infty$ space [S2]. The domain is divided into 8 octants [S2]. For the involution variant, the second row of each matrix is negated [S1, unofficial][S2].

**Parameters:**
- $n$: The bit width of the input values [S2].
- $c$: A bias parameter used in the discrete integer implementation to handle domains with an even number of integers (e.g., $[0, 255]$) [S2]. For $n$-bit inputs in $[0, 2^n - 1]$, $c = 2^{n-1}$ [S2].

**Step-by-Step Method:**
1. **Determine Octant:** Identify which of the 8 octants the input pair $(A, B)$ falls into based on the signs and relative magnitudes of $A$ and $B$ [S2].
2. **Select Matrix:** Choose the rotation matrix $R$ corresponding to the identified octant [S2]. For the involution variant, use the matrices with the second row negated [S1, unofficial][S2].
3. **Compute Coefficients:** Apply the matrix multiplication:
   $$
   \begin{bmatrix} L \\ H \end{bmatrix} = R \begin{bmatrix} A \\ B \end{bmatrix}
   $$
   The specific matrices for the involution variant are [S2]:
   - **Octant 1 or 5** ($0 \leq +B \leq +A$ or $0 \leq -B \leq -A$):
     $$ R = \begin{bmatrix} 1 & 0 \\ 1 & -1 \end{bmatrix} \implies L = A, \quad H = A - B $$
   - **Octant 2 or 6** ($0 \leq +A \leq +B$ or $0 \leq -A \leq -B$):
     $$ R = \begin{bmatrix} 0 & 1 \\ 1 & -1 \end{bmatrix} \implies L = B, \quad H = A - B $$
   - **Octant 3 or 7** ($0 \leq -A \leq +B$ or $0 \leq +A \leq -B$):
     $$ R = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix} \implies L = A + B, \quad H = -B \text{ (if } |B| > |A|) $$
   - **Octant 4 or 8** ($0 \leq +B \leq -A$ or $0 \leq -B \leq +A$):
     $$ R = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix} \implies L = A + B, \quad H = A \text{ (if } |A| > |B|) $$
4. **Inverse Transform:** Because the involution variant is self-inverse ($R^{-1} = R$), the same procedure is used for reconstruction [S2]. Pass $L$ as parameter $a$ and $H$ as parameter $b$ [S2]. The outputs $A$ and $B$ are taken from the resulting parameters [S2].

**Pseudocode (Continuous Float, Involution):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plhaar_float(a: float, b: float) -> tuple[float, float]:
    """
    Continuous PLHaar transform (involution variant).
    Returns (L, H).
    """
    sign_a = -1 if a < 0 else 1
    sign_b = -1 if b < 0 else 1
    
    if sign_a == sign_b:
        if abs(a) > abs(b):
            L = a
            H = a - b
        else:
            L = b
            H = a - b
    else:
        L = a + b
        if abs(a) > abs(b):
            H = a
        else:
            H = -b
            
    return L, H

def plhaar_inverse(L: float, H: float) -> tuple[float, float]:
    """
    Inverse PLHaar transform (same as forward for involution).
    Returns (A, B).
    """
    return plhaar_float(L, H)
```

**Pseudocode (Discrete Integer, Involution with Bias):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def plhaar_int(a: int, b: int, c: int) -> tuple[int, int]:
    """
    Discrete PLHaar transform (involution variant) with bias.
    a, b: Input values.
    c: Bias parameter (e.g., 2^(n-1) for unsigned n-bit).
    Returns (L, H).
    """
    s = 1 if a < c else 0
    t = 1 if b < c else 0
    
    a += s
    b += t
    
    if s == t:
        a = a - (b - c)  # H = A - B (biased)
        if (a < c) == s:  # |A| > |B| check in biased space
            b = b + (a - c)  # L = A
    else:
        b = b + (a - c)  # L = A + B
        if (b < c) == t:  # |B| > |A| check in biased space
            a = a - (b - c)  # H = -B
            
    a -= s
    b -= t
    
    return b, a  # L, H
```

**Edge Cases and Pitfalls:**
- **Even-sized domains:** If the input range has an even number of integers (e.g., $[0, 255]$), there is no unique origin [S2]. The bias parameter $c$ and the "nudge" steps ($s, t$) are required to handle this [S2]. If the domain has an odd number of integers (e.g., $[0, 254]$), these steps can be removed [S2].
- **No Average Preservation:** PLHaar does not preserve the average of the input pair [S1, unofficial]. If high-pass coefficients are thresholded to zero, the reconstructed values converge to the average of the original inputs, which can cause "fade to gray" artifacts in multiscale decompositions with significant thresholding [S1, unofficial].
- **Continuity:** Unlike TLHaar and CFH, PLHaar is continuous [S2]. This ensures that small changes in coefficients result in small changes in reconstructed values, making it robust for lossy compression [S2].

## Subtopics

### S-Transform
The S-Transform is an integer-to-integer transform closely related to the Haar transform that eliminates dynamic range expansion in the low-pass coefficients by "squashing" the non-normalized Haar range [S1, unofficial]. It is extremely fast and easy to implement but produces high-pass coefficients with an expanded range, which is undesirable as high-pass coefficients are of greater interest when the transform terminates [S1, unofficial]. It is discontinuous and limited to lossless methods [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The transform is $O(1)$ per pair of values [S2]. It requires no large lookup tables (unlike TLHaar which requires $2^{2n}$ entries) and can be computed via direct arithmetic operations [S2]. The involution property allows the same code to be used for both forward and inverse transforms, reducing implementation complexity [S2].

**Measured Performance:**
- On the 'Wedding' photo quantized to 4 bits, PLHaar achieved a PSNR of 21.88, compared to 25.17 for the S-Transform and 11.75 for CFH [S2].
- On the 'Barbara' image quantized to 3 bits, PLHaar achieved a PSNR of 16.48, compared to 19.06 for CFH [S2]. However, PLHaar reconstruction is visually more appealing despite the lower PSNR, as CFH suffers from aliasing artifacts [S2].
- PLHaar reduces zero-order entropy in all tested cases, though CFH and S transforms may increase entropy on images with narrow histograms enhanced by contrast expansion [S1, unofficial]. For line art images like 'France', PLHaar performs worse than the S-Transform [S2].

**Strengths and Limitations:**
- **Strengths:** Continuous, suitable for both lossy and lossless compression, no dynamic range expansion, involution (self-inverse), no aliasing artifacts [S2].
- **Limitations:** Does not preserve averages, which can lead to blurring in highly thresholded multiscale decompositions [S1, unofficial]. PSNR may be lower than S-Transform for some continuous-tone images [S2].

**When to Use:**
Use PLHaar when hardware constraints limit bit-width or when lossy compression is required without the artifacts associated with discontinuous transforms like CFH [S2].

## Background
The Piecewise-Linear Haar transform was introduced by Kenneth I. Joy and colleagues as a contribution to $n$-bit to $n$-bit transforms [S1, unofficial][S2]. It is based on the Haar wavelet transform but interprets the transformation as a rotation in $L_\infty$ space rather than $L_2$ space [S2]. The method was developed to address the dynamic range expansion issue in integer wavelet transforms and the discontinuities in existing integer-to-integer methods like TLHaar and CFH [S2]. It is particularly suited for digital video channels and graphics hardware where channel width is limited [S2].

## Sources
[S1] Length-Limited Data Transformation and Compression, https://digital.library.unt.edu/ark:/67531/metadc874691/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
[S2] An Improved N-Bit to N-Bit Reversible Haar-Like Transform, https://digital.library.unt.edu/ark:/67531/metadc1405449/?q=volume data compression wavelet, fetched 2026-10-28

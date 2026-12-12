# B-spline Wavelet Basis Construction

Also called: Cardinal B-spline wavelet construction, Chui and Wang B-spline wavelets

## Overview
This method constructs the spatial basis functions (scaling and wavelet functions) for Chui and Wang cardinal B-spline wavelets of order $j$, which are used for volume data compression and rendering [S1, unofficial]. It differs from interpolating wavelets by providing strict local support and smoothness through semi-orthogonal bases, where reconstruction uses primary functions and decomposition uses dual functions [S1, unofficial].

## How it works
**Inputs:**
- Order of the B-spline wavelet $j$ (integer, $j \geq 1$) [S1, unofficial].

**Outputs:**
- Analytic expressions or numerical values for the scaling function $\phi^{[j]}(x)$, the wavelet function $\psi^{[j]}(x)$, and the frequency domain representation $\Phi^{[j]}(f)$ [S1, unofficial].

**Data Structures:**
- No persistent data structures are required for the definition itself; the functions are defined analytically [S1, unofficial]. For implementation, coefficients $q_{j,k}$ are precomputed [G].

**Steps:**
1. **Define the Mother Scaling Function (Order 1):** The base case is the Haar scaling function (order 1):
   $$
   \phi^{[1]}(x) = \begin{cases} 1 & \text{if } 0 \leq x < 1 \\ 0 & \text{otherwise} \end{cases}
   $$
   [S1, unofficial]

2. **Generate Higher Order Scaling Functions:** For $j > 1$, compute $\phi^{[j]}(x)$ recursively using the cardinal B-spline recurrence relation:
   $$
   \phi^{[j]}(x) = \frac{x}{j-1} \phi^{[j-1]}(x) + \frac{j-x}{j-1} \phi^{[j-1]}(x-1)
   $$
   [S1, unofficial] The support of $\phi^{[j]}$ is $[0, j]$ [S1, unofficial].

3. **Compute Frequency Domain Representation (Optional for Splatting):** The Fourier transform of the scaling function is a sinc-polynomial:
   $$
   \Phi^{[j]}(f) = \left( \frac{1 - e^{-i2\pi f}}{i2\pi f} \right)^j
   $$
   where $f$ is frequency and $i$ is the imaginary unit [S1, unofficial]. This form is fundamental for splat computation in the Fourier domain [S1, unofficial].

4. **Calculate Wavelet Coefficients $q_{j,k}$:** The wavelet function is a linear combination of scaled and shifted scaling functions [S1, unofficial]. The coefficients $q_{j,k}$ are determined by:
   $$
   q_{j,k} = \frac{(-1)^k}{2^{j-1}} \sum_{l=0}^j \binom{j}{l} \phi^{[2j]}(k+1-l)
   $$
   for $k = 0, \dots, 3j-2$ [S1, unofficial]. Note that this requires evaluating the scaling function of order $2j$ [S1, unofficial].

5. **Construct the Wavelet Function:** Combine the coefficients with the scaling functions of order $j$:
   $$
   \psi^{[j]}(x) = \sum_{k=0}^{3j-2} q_{j,k} \phi^{[j]}(2x-k)
   $$
   [S1, unofficial] The support of $\psi^{[j]}$ is $[0, 2j-1]$ [S1, unofficial].

6. **Extension to 3D:** For volume rendering, 3D wavelets are obtained by non-standard tensor-product extensions of the 1D wavelets [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from math import comb

def b_spline_order_j(x, j):
    """
    Computes the cardinal B-spline of order j at point x.
    Uses recursive definition.
    """
    if j == 1:
        if 0 <= x < 1:
            return 1.0
        else:
            return 0.0
    
    # Recursive step: phi^[j](x) = (x/(j-1)) * phi^[j-1](x) + ((j-x)/(j-1)) * phi^[j-1](x-1)
    term1 = (x / (j - 1)) * b_spline_order_j(x, j - 1)
    term2 = ((j - x) / (j - 1)) * b_spline_order_j(x - 1, j - 1)
    return term1 + term2

def compute_wavelet_coefficients(j):
    """
    Computes coefficients q_{j,k} for the wavelet function of order j.
    Returns a list of coefficients for k = 0 to 3j-2.
    """
    coeffs = []
    # The sum runs for k from 0 to 3j-2
    for k in range(3 * j - 1):
        # q_{j,k} = ((-1)^k / 2^(j-1)) * sum_{l=0}^j (binom(j, l) * phi^[2j](k + 1 - l))
        inner_sum = 0.0
        for l in range(j + 1):
            # Evaluate phi^[2j] at argument (k + 1 - l)
            val = b_spline_order_j(k + 1 - l, 2 * j)
            inner_sum += comb(j, l) * val
        
        sign = (-1) ** k
        factor = sign / (2 ** (j - 1))
        q_jk = factor * inner_sum
        coeffs.append(q_jk)
    return coeffs

def wavelet_function(x, j, coeffs):
    """
    Evaluates the wavelet function psi^[j](x) using precomputed coefficients.
    psi^[j](x) = sum_{k=0}^{3j-2} q_{j,k} * phi^[j](2x - k)
    """
    result = 0.0
    for k, q in enumerate(coeffs):
        # Evaluate phi^[j] at 2x - k
        phi_val = b_spline_order_j(2 * x - k, j)
        result += q * phi_val
    return result
```

**Parameters:**
- $j$: Order of the B-spline [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** The recursive definition of B-splines can suffer from numerical instability for very high orders $j$ [G].
- **Dual Functions:** The method above defines the *primary* functions [S1, unofficial]. Decomposition (projection) requires the *dual* functions, which are not identical to the primary functions [S1, unofficial]. The sources do not provide the explicit formula for the dual functions in this article, noting that semi-orthogonality requires them [S1, unofficial].
- **3D Extension:** The "non-standard tensor-product" implies that the standard separable tensor product might not apply directly or requires specific handling for the wavelet space $U_m$ [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The recursive evaluation of $\phi^{[j]}$ is $O(j)$ per point if memoized, or $O(j^2)$ naively [G]. Computing coefficients is $O(j^3)$ [G]. The fast wavelet transform can be implemented in linear time $O(N)$, though additional basis transforms may be required [S1, unofficial].
- **Memory Complexity:** Storage of coefficients is $O(j^2)$ [G].
- **Strengths:** Smoothness, vanishing moments ($j-1$), compact support for primary functions, and analytic frequency domain expressions facilitate efficient splatting [S1, unofficial].
- **Limitations:** Semi-orthogonality requires dual functions for decomposition [S1, unofficial].

## Background
Chui and Wang B-spline wavelets were introduced by Chui and Wang [3] (cited in [S1, unofficial]) for their useful properties in volume data compression and rendering, including smoothness and vanishing moments [S1, unofficial]. They are widely used in computer graphics for wavelet splatting and hierarchical volume rendering [S1, unofficial].

## Sources
[S1] Compression Domain Volume Rendering for Distributed ..., https://cgl.ethz.ch/Downloads/Publications/Tutorials/1998/tu_Gro98-4.pdf, fetched 2026-10-26 (unofficial)

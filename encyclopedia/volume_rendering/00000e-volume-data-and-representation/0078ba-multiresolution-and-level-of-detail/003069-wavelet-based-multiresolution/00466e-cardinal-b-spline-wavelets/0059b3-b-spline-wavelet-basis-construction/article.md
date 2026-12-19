# B-spline Wavelet Basis Construction

Also called: Cardinal B-spline wavelet construction, Chui and Wang B-spline wavelets

## Overview
This method constructs the spatial-domain basis functions for the Chui and Wang cardinal B-spline wavelets, which form a semi-orthogonal multiresolution analysis (MRA) [S1, unofficial]. It solves the problem of defining the explicit scaling and wavelet functions required for volume data decomposition and reconstruction, providing analytic expressions that ensure smoothness and vanishing moments [S1, unofficial]. It differs from [Endpoint-Interpolating B-spline MRA](11775-endpoint-interpolating-b-spline-mra.md) by using non-interpolating, semi-orthogonal bases, and from [3D Wavelet Construction via Tensor Product](23730-3d-wavelet-construction-via-tensor-product.md) by defining the 1D core functions recursively before extension [S1, unofficial].

## How it works
**Inputs:**
*   Order of the B-spline, $j$ (integer, $j \ge 1$) [S1, unofficial].

**Outputs:**
*   Scaling function $\phi^{[j]}(x)$ [S1, unofficial].
*   Wavelet function $\psi^{[j]}(x)$ [S1, unofficial].
*   Wavelet coefficients $q_{j,k}$ [S1, unofficial].

**Data Structures:**
*   No persistent data structures are required for the definition itself; the functions are evaluated analytically [S1, unofficial]. For implementation, the recursive definition requires access to $\phi^{[j-1]}$ [G].

**Steps:**

1.  **Define the Base Scaling Function ($j=1$):**
    The mother-scaling function of order 1 is defined as:
    $$ \phi^{[1]}(x) = \begin{cases} 1 & 0 \leq x < 1 \\ 0 & \text{otherwise} \end{cases} $$
    [S1, unofficial]

2.  **Recursively Generate Scaling Functions ($j > 1$):**
    For any order $j \ge 2$, the compactly supported scaling function is generated from the previous order $j-1$:
    $$ \phi^{[j]}(x) = \frac{x}{j-1} \phi^{[j-1]}(x) + \frac{j-x}{j-1} \phi^{[j-1]}(x-1) $$
    [S1, unofficial]
    The support of $\phi^{[j]}$ is $[0, j]$ [S1, unofficial].

3.  **Compute Wavelet Coefficients ($q_{j,k}$):**
    The wavelet function is a linear combination of scaled and shifted scaling functions. The coefficients $q_{j,k}$ are computed for $k = 0, \dots, 3j-2$ using:
    $$ q_{j,k} = \frac{(-1)^k}{2^{j-1}} \sum_{l=0}^j \binom{j}{l} \phi^{[2j]}(k+1-l) $$
    [S1, unofficial]
    Note that this requires evaluating the scaling function of order $2j$ [G].

4.  **Construct the Wavelet Function:**
    The wavelet function $\psi^{[j]}(x)$ is defined as:
    $$ \psi^{[j]}(x) = \sum_{k=0}^{3j-2} q_{j,k} \phi^{[j]}(2x-k) $$
    [S1, unofficial]
    The support of $\psi^{[j]}$ is $[0, 2j-1]$ [S1, unofficial].

5.  **Frequency Domain Representation (Optional for Splatting):**
    For applications requiring Fourier domain computation, the scaling function transforms to:
    $$ \Phi^{[j]}(f) = \left( \frac{1 - e^{-i2\pi f}}{i2\pi f} \right)^j $$
    where $f$ is the frequency and $i$ is the complex operator [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from math import comb

def b_spline_order_j(x, j):
    """
    Computes the cardinal B-spline scaling function phi^[j](x) recursively.
    """
    if x < 0 or x >= j:
        return 0.0
    if j == 1:
        return 1.0
    term1 = (x / (j - 1)) * b_spline_order_j(x, j - 1)
    term2 = ((j - x) / (j - 1)) * b_spline_order_j(x - 1, j - 1)
    return term1 + term2

def compute_wavelet_coefficients(j):
    """
    Computes the coefficients q_{j,k} for the wavelet function of order j.
    Returns a list of coefficients for k = 0 to 3j-2.
    """
    coeffs = []
    for k in range(3 * j - 1):
        inner_sum = 0.0
        for l in range(j + 1):
            val = b_spline_order_j(k + 1 - l, 2 * j)
            inner_sum += comb(j, l) * val
        coefficient = ((-1) ** k / (2 ** (j - 1))) * inner_sum
        coeffs.append(coefficient)
    return coeffs

def wavelet_function(x, j):
    """
    Computes the wavelet function psi^[j](x).
    """
    coeffs = compute_wavelet_coefficients(j)
    result = 0.0
    for k, q in enumerate(coeffs):
        phi_val = b_spline_order_j(2 * x - k, j)
        result += q * phi_val
    return result
```

**Edge Cases and Pitfalls:**
*   **Precision:** The recursive definition of $\phi^{[j]}$ can accumulate floating-point errors for high $j$ [G]. Analytic evaluation or stable recurrence relations are preferred for high orders [G].
*   **Support Boundaries:** The functions are zero outside their compact supports [S1, unofficial]. Evaluating $\phi^{[j]}(x)$ for $x < 0$ or $x > j$ should return $0$ immediately to avoid unnecessary computation [G].
*   **Dual Functions:** The basis is semi-orthogonal for $j > 1$ [S1, unofficial]. Decomposition requires the dual functions $\tilde{\phi}$ and $\tilde{\psi}$, which have linear phase and fast exponential decay rather than compact support [S1, unofficial]. Volume decomposition is carried out with the duals, whereas reconstruction is performed using the primary functions [S1, unofficial].

## Operating characteristics
*   **Complexity:** The computational complexity is not given in the sources.
*   **Memory:** The memory requirements are not given in the sources.
*   **Strengths:** Analytic expressions in both spatial and frequency domains facilitate efficient splatting and compression [S1, unofficial]. Smoothness and vanishing moments are key properties [S1, unofficial].
*   **Limitations:** Semi-orthogonality necessitates dual functions for decomposition, complicating the transform [S1, unofficial]. Implementations of linear time algorithms can be more challenging since additional basis transforms might be required [S1, unofficial].
*   **When to use:** The specific use cases are not given in the sources.

## Background
The method is based on the work of Chui and Wang, who introduced B-spline wavelet bases of order $j$ for volume data compression and rendering [S1, unofficial]. These bases were selected for their useful properties, including smoothness, vanishing moments, and analytic expressions in the frequency and spatial domains [S1, unofficial]. The semi-orthogonality of the system for $j > 1$ requires the use of dual functions, which have linear phase and allow for rational coefficients in the fast wavelet transform [S1, unofficial].

## Sources
[S1] Compression Domain Volume Rendering for Distributed ..., https://cgl.ethz.ch/Downloads/Publications/Tutorials/1998/tu_Gro98-4.pdf, fetched 2026-10-26 (unofficial)

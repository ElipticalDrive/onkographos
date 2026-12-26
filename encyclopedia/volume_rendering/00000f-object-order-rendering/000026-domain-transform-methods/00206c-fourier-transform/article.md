# Fourier Transform
Also called: DFT, Discrete Fourier Transform

## Overview
The Fourier Transform is a classical multiresolution decomposition method that maps a signal from the spatial domain to the frequency domain, providing a measure of high-frequency content without spatial localization [S1, unofficial]. It enables efficient convolution via the Convolution Theorem, which states that the Fourier transform of a convolution of two functions equals the product of their individual Fourier transforms [S2, unofficial]. It is distinguished from its siblings, such as the [Hartley Transform](6324-hartley-transform.md) and [DCT-based Volume Rendering](5396-dct-based-volume-rendering.md), by its use of complex exponentials and the inherent lack of spatial locality, which necessitates specific handling for boundary artifacts and aliasing [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A discrete 1D sequence of samples $h_k$ representing a signal [S2, unofficial].
*   **Output:** A discrete frequency spectrum $H_n$ representing the amplitude and phase of frequency components [S2, unofficial].

**Data Structures:**
*   Input array $h$: Size $N$, containing real-valued samples $h_k$ [S2, unofficial].
*   Output array $H$: Size $N$, containing complex-valued coefficients $H_n$ [S2, unofficial].

**Parameters:**
*   $N$: Number of samples. Assumed to be even for standard frequency point derivation [S2, unofficial].
*   $\Delta$: Sampling interval (time or space between consecutive samples) [S2, unofficial].
*   $f_c$: Nyquist critical frequency, defined as $1/(2\Delta)$ [S2, unofficial].

**Formulas:**
The Discrete Fourier Transform (DFT) of a sequence $h_k$ is defined as [S2, unofficial]:

$$ H_n = \sum_{k=0}^{N-1} h_k e^{2\pi i k n/N} $$

The relationship between the continuous Fourier transform $H(f)$ and the discrete result $H_n$ is approximated by scaling with the sampling interval [S2, unofficial]:

$$ H(f_n) \approx \Delta H_n $$

The frequency points $f_n$ corresponding to indices $n$ in the range $-N/2$ to $N/2$ are calculated as [S2, unofficial]:

$$ f_n = \frac{n}{N\Delta} $$

The DFT is periodic with period $N$, satisfying the symmetry property [S2, unofficial]:

$$ H_{-n} = H_{N-n} $$

**Steps:**
1.  **Sampling:** Sample the continuous function $h(t)$ at intervals $\Delta$ to obtain $h_k = h(k\Delta)$ for $k = 0, \dots, N-1$ [S2, unofficial].
2.  **Frequency Grid Definition:** Define the frequency indices $n$ ranging from $-N/2$ to $N/2$ (or $0$ to $N-1$ for implementation) and compute corresponding physical frequencies $f_n$ [S2, unofficial].
3.  **DFT Computation:** Compute $H_n$ for each $n$ using the summation formula [S2, unofficial].
4.  **Scaling:** Multiply the result $H_n$ by $\Delta$ to approximate the continuous transform magnitude [S2, unofficial].
5.  **Periodicity Handling:** Ensure indices wrap around correctly using $H_{N-n} = H_{-n}$ for negative indices [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_dft(h, delta):
    """
    Computes the Discrete Fourier Transform of a 1D signal.
    
    Args:
        h: List of N real-valued samples.
        delta: Sampling interval.
        
    Returns:
        H: List of N complex-valued coefficients.
        frequencies: List of N physical frequencies matching standard DFT output order.
    """
    N = len(h)
    H = [0] * N
    frequencies = [0] * N
    
    # Compute physical frequencies for standard DFT output order (0 to N-1)
    # Maps indices to the centered range [-N/2, N/2) for frequency calculation
    for n in range(N):
        idx = n if n < N // 2 else n - N
        frequencies[n] = idx / (N * delta)
        
    # Compute DFT using the summation formula
    for n in range(N):
        sum_val = 0 + 0j
        for k in range(N):
            exponent = 2 * math.pi * 1j * k * n / N
            sum_val += h[k] * math.exp(exponent)
        H[n] = sum_val * delta  # Scale by delta to approximate continuous transform
        
    return H, frequencies
```

**Edge Cases and Pitfalls:**
*   **Aliasing:** If the signal contains frequencies higher than the Nyquist critical frequency $f_c = 1/(2\Delta)$, aliasing occurs, folding high-frequency power into the range $-f_c < f < f_c$ [S2, unofficial].
*   **Boundary Artifacts:** The DFT assumes periodic boundary conditions [G]. Discontinuities at the volume boundaries cause high-frequency artifacts (ghosting) [G]. Mitigation includes zero-padding the volume by a factor of $k_2$ (typically $4/3$) and applying vignetting correction [G].
*   **Complexity:** The naive DFT is $O(N^2)$; FFT is required for practical volume rendering [G].

## Subtopics

### [Windowed Fourier Transform](6084-windowed-fourier-transform.md)
Applies a sliding window to provide joint time-frequency localization, addressing the lack of spatial localization in the classical FT.

### [Centered DFT](6328-centered-dft.md)
Shifts the zero-frequency component to the center of the array to align with Cartesian conventions, reducing visual discontinuity.

## Operating characteristics
*   **Time Complexity:** $O(N^3 \log N)$ for a 3D volume using FFT [G].
*   **Memory Complexity:** $O(N^3)$ to store the complex frequency domain data [G].
*   **Strengths:** Enables efficient convolution via the Convolution Theorem ($g * h \Leftrightarrow G(f)H(f)$) [S2, unofficial].
*   **Limitations:** Information is not spatially localized, making it difficult to locate irregularities [S1, unofficial]. Parameters like opacity and lighting cannot be changed interactively once transformed [S1, unofficial].
*   **When to use:** When global frequency analysis or convolution is required [G].
*   **When not to use:** When spatial locality or interactive parameter adjustment is needed [G].

## Background
The Fourier Transform is a classical theory for multiresolution decomposition [S1, unofficial]. In volume rendering, it is used as the global transformation step in domain-transform methods, leveraging the Projection-Slice Theorem to extract projections [S2, unofficial]. The method relies on the property that the Fourier transform of the convolution of two functions is equal to the product of their individual Fourier transforms [S2, unofficial].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] Fourier volume rendering, https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/95/HPL-95-73.pdf, fetched 2026-10-31 (unofficial)

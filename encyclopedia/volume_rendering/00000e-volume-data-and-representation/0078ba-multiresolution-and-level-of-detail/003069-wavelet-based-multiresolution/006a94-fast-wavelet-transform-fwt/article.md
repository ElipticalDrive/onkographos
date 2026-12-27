# Fast Wavelet Transform (FWT)
Also called: Discrete Wavelet Transform (DWT) using Haar basis

## Overview
The Fast Wavelet Transform (FWT) is an efficient algorithm for computing the discrete wavelet coefficients of a signal or volume by exploiting the hierarchical structure of Multi-Resolution Analysis (MRA) [S1]. It solves the problem of redundant computation inherent in direct projection by iteratively filtering and downsampling coefficients, reducing the complexity to $O(N)$ for finite-support wavelets [S1].

## How it works
**Inputs:** A discrete signal or volume $f$ sampled at $N$ points [G].
**Outputs:** A set of coarse scaling coefficients $a_{Jk}$ and detail (wavelet) coefficients $d_{jk}$ for scales $j$ from the finest level down to a target coarse level $J$ [G].

**Data Structures:**
The algorithm maintains two arrays of coefficients at each scale:
1.  `scaling_coeffs`: Array of size $N_j$ containing approximation coefficients $a_{jk}$ [G].
2.  `detail_coeffs`: Array of size $N_{j+1}$ (or $N_j/2$) storing wavelet coefficients $d_{jk}$ for the current decomposition step [G].

**Steps:**
1.  **Initialization:** Project the input signal $f$ onto the scaling functions at the finest scale ($j=0$) to obtain initial scaling coefficients $a_{0k}$ [S1].
    $$ a_{0k} = \int_{-\infty}^{\infty} f(x) \phi(x - k) dx $$
    For discrete data, this is approximated by sampling or averaging [S1].
2.  **Iterative Decomposition:** For each scale $j$ from $0$ to $J-1$:
    a.  **Filtering:** Convolve the current scaling coefficients $a_{jk}$ with the low-pass filter $h$ to produce the next level's scaling coefficients, and with the high-pass filter $g$ to produce the detail coefficients [S1].
    b.  **Downsampling:** Downsample the filtered results by a factor of 2 to obtain $a_{j+1, k}$ and $d_{j+1, k}$ [S1].
    c.  Store $d_{j+1, k}$ in the output structure.
3.  **Termination:** Repeat until only one scaling coefficient remains or a desired number of levels is reached [S1].

**Formulas:**
The wavelet coefficient $d_{jk}$ is defined as the projection of $f$ onto the wavelet basis:
$$ d_{jk} = \sum_{x=-\infty}^{\infty} f(x) \frac{1}{2^j} \psi\left(\frac{x - 2^j k}{2^j}\right) $$
For real-valued domains, the summation is replaced by an integral [S1].

The scaling function $\phi_{jk}$ and wavelet function $\psi_{jk}$ are defined as:
$$ \phi_{jk}(x) = 2^{j/2} \phi(2^j x - k) $$
$$ \psi_{jk}(x) = 2^{j/2} \psi(2^j x - k) $$
Both functions are normalized to preserve energy across scales [S1].

**Parameters:**
*   $N$: Number of input samples [S1].
*   $J$: Target coarsest scale (typically $\log_2 N$) [G].
*   Filter coefficients $h_p$ (low-pass) and $g_p$ (high-pass) derived from the scaling function $\phi$ and wavelet function $\psi$ [G]. For the Haar basis, these are simple averages and differences [G].

**Edge Cases and Pitfalls:**
*   **Boundary Effects:** The FWT assumes infinite support or specific boundary extensions [G]. For finite signals, edge artifacts may occur [G]. The Haar wavelet's small spatial support makes extending FWT to regions-of-interest or single cells straightforward and efficient [S1].
*   **Degenerate Input:** If the signal length is not a power of two, padding or truncation is required [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_wavelet_transform(signal, num_levels, low_pass_filter, high_pass_filter):
    """
    Computes the Fast Wavelet Transform of a 1D signal.
    
    Args:
        signal: List of floats, input signal of length N.
        num_levels: Integer, number of decomposition levels.
        low_pass_filter: List of floats, coefficients h_p.
        high_pass_filter: List of floats, coefficients g_p.
        
    Returns:
        coeffs: List of lists, where coeffs[i] contains detail coefficients at level i.
        approx: List of floats, final coarse approximation coefficients.
    """
    current_scaling = list(signal)
    coeffs = []
    
    for level in range(num_levels):
        if len(current_scaling) < 2:
            break
            
        filtered_low = convolve(current_scaling, low_pass_filter)
        filtered_high = convolve(current_scaling, high_pass_filter)
        
        next_scaling = filtered_low[0::2]
        detail = filtered_high[0::2]
        
        coeffs.append(detail)
        current_scaling = next_scaling
        
    approx = current_scaling
    return coeffs, approx

def convolve(signal, kernel):
    """
    Zero-padded convolution for finite signals.
    """
    result = []
    kernel_len = len(kernel)
    half_k = kernel_len // 2
    padded_signal = [0.0] * half_k + signal + [0.0] * half_k
    
    for i in range(len(signal)):
        val = 0.0
        for j in range(kernel_len):
            val += padded_signal[i + j] * kernel[j]
        result.append(val)
    return result
```

## Subtopics

### [Multiscale Singularity Detection via Wavelet Maxima Lines](23630-multiscale-singularity-detection-via-wavelet-maxima-lines.md)
Detects singular points and local regularity by tracking wavelet coefficient magnitudes across scales. Chosen when precise localization of discontinuities is required.

## Operating characteristics
*   **Time Complexity:** $O(N)$ for wavelets with finite spatial support and functions sampled at $N$ points [S1].
*   **Memory Complexity:** $O(N)$ to store the coefficients [G].
*   **Strengths:** Linear and orthogonal for orthogonal wavelets; exploits hierarchical MRA to remove redundant operations; efficient for regions-of-interest due to small support of wavelets like Haar [S1].
*   **Limitations:** Requires power-of-two lengths for standard dyadic decomposition; boundary effects need careful handling [G].

## Background
The Fast Wavelet Transform was developed to efficiently compute the Discrete Wavelet Transform (DWT) by leveraging the Multi-Resolution Analysis (MRA) framework [S1].

## Sources
[S1] Efficient volumetric mapping of multi-scale environments ..., https://www.roboticsproceedings.org/rss19/p065.pdf, fetched 2026-10-26

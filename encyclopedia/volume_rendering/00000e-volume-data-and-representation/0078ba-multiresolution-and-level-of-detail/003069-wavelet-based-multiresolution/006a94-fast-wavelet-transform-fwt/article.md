# Fast Wavelet Transform (FWT)
Also called: Discrete Wavelet Transform (DWT) using Haar basis
## Overview
The Fast Wavelet Transform (FWT) is an efficient algorithm for computing the discrete wavelet decomposition of a signal or volume by exploiting the hierarchical structure of Multiresolution Analysis (MRA) [S1]. It projects input data onto integer scalings and translations of a wavelet function to produce coarse scaling coefficients and detail coefficients at multiple scales [S1]. Unlike direct computation of wavelet coefficients, the FWT reduces computational redundancy by using iterative filtering and downsampling [S1].
## How it works
### Inputs and Outputs
The method takes a discrete signal or volume $f$ sampled at $N$ points as input [S1]. It requires a chosen wavelet basis defined by a scaling function $\phi$ and a wavelet function $\psi$ [S1]. The number of decomposition levels $J$ is an optional parameter that defaults to $\log_2 N$ [S1]. The algorithm outputs a set of wavelet coefficients $d_{jk}$ for scales $j=1 \dots J$ and positions $k$ [S1], along with a final set of coarse scaling coefficients $a_{Jk}$ [S1].

### Data Structures
The output coefficients are stored in arrays corresponding to each scale [S1]. Scaling coefficients $a_{jk}$ and detail coefficients $d_{jk}$ at scale $j$ occupy arrays of size proportional to $N/2^j$ [G]. For $n$-dimensional domains, orthogonal wavelet bases are extended to separable orthogonal bases by combining scaling and wavelet functions along each dimension [S1].

### Algorithm Steps
1. Initialize the transform by projecting $f$ onto the scaling functions at the finest scale to obtain $a_{0k}$ [S1].
2. At each iteration, filter and downsample the current scaling coefficients to obtain wavelet and scaling coefficients at the next coarser scale [S1].
3. Repeat iterations until only one scaling coefficient remains or a desired number of levels is reached [S1].

### Formulas
The wavelet coefficient $d_{jk}$ is defined as the projection of $f$ onto the wavelet basis function $\psi_{jk}$ [S1]:
$$ d_{jk} = \sum_{x=-\infty}^{\infty} f(x) \frac{1}{2^j} \psi\left(\frac{x - 2^j k}{2^j}\right) $$
If the domain of $f$ is real-valued, the summation is replaced by an integral [S1].

The scaling function $\phi_{jk}$ and wavelet function $\psi_{jk}$ are defined as [S1]:
$$ \phi_{jk}(x) = 2^{j/2} \phi\left(\frac{x - 2^j k}{2^j}\right) $$
$$ \psi_{jk}(x) = 2^{j/2} \psi\left(\frac{x - 2^j k}{2^j}\right) $$

### Parameters
The wavelet basis determines the choice of $\phi$ and $\psi$ [S1]. The Haar wavelet is noted for its small spatial support, making it efficient for region-of-interest operations [S1]. The number of levels $J$ is typically $\log_2 N$ for a signal of length $N$, or a user-defined value [S1].

### Edge Cases and Pitfalls
Extending the FWT to regions-of-interest or single cells is straightforward and efficient only if the spatial support of the wavelet is small, such as with the Haar wavelet [S1]. The transform is linear and orthogonal for orthogonal wavelets [S1]. Boundary handling for finite signals is not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_wavelet_transform(signal, low_pass_filter, high_pass_filter, num_levels):
    """
    Computes the Fast Wavelet Transform using iterative filtering and downsampling.
    
    Args:
        signal: List of floats, input data f.
        low_pass_filter: List of floats, filter coefficients for scaling function.
        high_pass_filter: List of floats, filter coefficients for wavelet function.
        num_levels: Integer, number of decomposition levels.
        
    Returns:
        coeffs: List of lists, detail coefficients at each level.
        approx: List of floats, final approximation coefficients.
    """
    current = list(signal)
    coeffs = []
    for _ in range(num_levels):
        if len(current) < 2:
            break
        new_approx = []
        new_detail = []
        # Convolve with filters and downsample by 2 [G]
        for i in range(0, len(current) - len(low_pass_filter) + 1, 2):
            a = sum(current[i + k] * low_pass_filter[k] for k in range(len(low_pass_filter)))
            d = sum(current[i + k] * high_pass_filter[k] for k in range(len(high_pass_filter)))
            new_approx.append(a)
            new_detail.append(d)
        coeffs.append(new_detail)
        current = new_approx
    return coeffs, current
```
## Subtopics

### [Multiscale Singularity Detection via Wavelet Maxima Lines](23630-multiscale-singularity-detection-via-wavelet-maxima-lines.md)
Detects singular points and determines local regularity by analyzing the decay of wavelet coefficients along maxima lines across scales. It distinguishes itself by tracking geometric evolution in scale-space, unlike global frequency analysis.

## Operating characteristics
- **Time Complexity:** $O(N)$ for wavelets with finite spatial support and functions sampled at $N$ points [S1].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Linear and orthogonal for orthogonal wavelets [S1]. Exploits hierarchical MRA to remove redundant operations compared to direct computation [S1]. Efficient for regions-of-interest if the wavelet support is small, such as with the Haar wavelet [S1].
- **Limitations:** Not given in the sources.
## Background
The Fast Wavelet Transform is based on the discrete wavelet transform, which projects a function onto integer scalings and translations of the wavelet function [S1]. The algorithm exploits the hierarchical Multiresolution Analysis (MRA) structure, where the signal's representation $V_j$ combined with wavelet details $W_j$ yields the representation at the next higher resolution $V_{j-1}$ [S1]. The scaling and wavelet functions act as complementary low-pass and high-pass filters [S1].
## Sources
[S1] Efficient volumetric mapping of multi-scale environments ..., https://www.roboticsproceedings.org/rss19/p065.pdf, fetched 2026-10-26

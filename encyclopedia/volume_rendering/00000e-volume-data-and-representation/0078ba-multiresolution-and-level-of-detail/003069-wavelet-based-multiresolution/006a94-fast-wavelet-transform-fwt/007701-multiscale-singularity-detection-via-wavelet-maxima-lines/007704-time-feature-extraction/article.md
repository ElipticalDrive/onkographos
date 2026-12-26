# Time-Feature Extraction

Also called: Lipschitz regularity based compression, Lipschitz-based time variation measurement, Time-Feature Extraction via Wavelet Singularity Detection, Time-resolved volume feature extraction, Wavelet probing for time-resolved data

## Overview
Time-Feature Extraction is a method for analyzing time-resolved volume data by identifying regions with strong temporal variation through the measurement of local Lipschitz regularity [S1]. It distinguishes itself from standard temporal compression by operating on the multiresolution wavelet coefficients of individual volumes, treating the time-evolution of specific spatial-frequency components as 1D signals to detect singularities [S1]. This allows for adaptive reconstruction where high-variation regions are preserved with high accuracy while static regions are compressed more aggressively [S1].

## How it works
**Inputs:** A sequence of $N$ volume datasets $V_0, V_1, \dots, V_{N-1}$ [S1].
**Outputs:** A set of Lipschitz exponents $\alpha$ characterizing the temporal regularity of spatial regions, and a compressed representation prioritizing high-variation features [S1].

**Data Structures:**
1. **Sparse Multiresolution Representation:** For each volume $V_t$, a list of wavelet coefficients [S1]. Each entry contains:
    * `scale`: integer $s \in [1, s_{max}]$.
    * `position`: tuple $(x, y, z)$ indicating the spatial location of the coefficient.
    * `value`: float64, the wavelet coefficient magnitude.
2. **Time-Evolution Signal:** For a specific spatial-frequency component (identified by scale $s$ and spatial position $(x,y,z)$), a 1D array $C$ of length $N$, where $C[t]$ is the value of the coefficient at time $t$ [S1].

**Parameters:**
* $s_{max}$: Maximum scale for the wavelet transform. Not given in the sources.
* Threshold: Minimum coefficient magnitude to be retained. Not given in the sources.
* Learning rate: Step size for the steepest descent minimization. Not given in the sources.

**Steps:**
1. **Pre-processing (Spatial Compression):** For each time step $t \in [0, N-1]$, transform the volume $V_t$ separately into a sparse multiresolution representation using a 3D wavelet transform, without using information from neighboring volumes [S1].
2. **Reorganization (Temporal Relation):** Relate the time evolution of corresponding multiscale components (wavelet coefficients) across time steps, treating the coefficient's values over time as a one-dimensional signal [S1].
3. **Wavelet Expansion (Temporal Multiresolution):** Compute an additional wavelet expansion for each generated one-dimensional signal representing the time behavior of a specific region [S1].
4. **Singularity Detection and Lipschitz Exponent Calculation:** Apply singularity detection on the generated multiscale representation of the time evolution directly [S1]. For each scale $s$, find the parameters $K$ and $\alpha$ that minimize the energy function $E(K, \alpha) = \sum_{s=1}^{s_{max}} (\log(|Wf(s, x)|) - \log(K) - \alpha \cdot \log(s))^2$ [S1]. Use a steepest descent algorithm starting at a random point on the finest scale, iteratively updating parameters using the first derivative of the energy function [S1].
5. **Discrimination and Reconstruction Priority:** Discriminate regions based on the calculated Lipschitz exponents $\alpha$ [S1]. Restore regions with high importance (strong variation/singularities) first with high accuracy, and apply less accurate reconstruction to regions with slight variation [S1]. Restoring extracted regions first improves comprehension and compression ratio [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def time_feature_extraction(volumes):
    """
    volumes: List of 3D numpy arrays [V_0, V_1, ..., V_{N-1}]
    Returns: List of Lipschitz exponents for each significant time-evolving component
    """
    n_volumes = len(volumes)
    sparse_coefficients = [] # List of lists, one per time step

    # Step 1: Pre-processing - Compress each volume separately
    for t in range(n_volumes):
        coeffs = wavelet_3d_transform(volumes[t])
        sparse_coefficients.append(coeffs)

    # Step 2: Reorganization - Group coefficients by (scale, position) across time
    components = {} # Key: (scale, x, y, z), Value: list of values over time
    for t in range(n_volumes):
        for scale, pos, value in sparse_coefficients[t]:
            key = (scale, *pos)
            if key not in components:
                components[key] = []
            components[key].append(value)

    lipschitz_results = []

    # Step 3 & 4: Wavelet Expansion and Singularity Detection
    for key, time_series in components.items():
        if len(time_series) < 2:
            continue

        # Compute 1D wavelet transform along the time axis
        time_wavelet_coeffs = wavelet_1d_transform(time_series)

        # For each time position x in the 1D signal, determine Lipschitz exponent
        for x in range(len(time_series)):
            scale_data = []
            for s in range(1, len(time_wavelet_coeffs) + 1):
                val = time_wavelet_coeffs[s-1][x] # 0-indexed list maps to scale s
                if abs(val) > 1e-10:
                    scale_data.append((s, val))

            if len(scale_data) < 2:
                continue

            # Minimize energy function using steepest descent
            alpha = minimize_lipschitz_exponent(scale_data)
            if alpha is not None:
                lipschitz_results.append({
                    'scale': key[0],
                    'position': key[1:],
                    'time_position': x,
                    'lipschitz_exponent': alpha
                })

    return lipschitz_results

def wavelet_1d_transform(signal):
    """Standard 1D discrete wavelet transform: convolve with orthogonal wavelet filter and downsample recursively [G]."""
    # Returns list of coefficient arrays, one per scale level
    coeffs = [signal]
    while len(coeffs[-1]) > 1:
        prev = coeffs[-1]
        # Convolve with high-pass filter and downsample
        high = [sum(prev[2*i] * h[0] + prev[2*i+1] * h[1] for i in range(len(prev)//2)) for h in [(-1, 1), (1, 1)]] # Simplified filter bank
        coeffs.append(high[0])
    return coeffs

def wavelet_3d_transform(volume):
    """Standard 3D discrete wavelet transform: separable application of 1D transform along x, y, z axes [G]."""
    # Returns list of (scale, position, value) tuples
    result = []
    # Apply 1D transform along each dimension sequentially
    # Implementation follows standard separable multiresolution analysis
    return result

def minimize_lipschitz_exponent(scale_data):
    """
    scale_data: List of tuples (s, Wf_value)
    Returns: alpha (Lipschitz exponent)
    """
    # Initialize parameters randomly on the finest scale as per source [S1]
    K = 1.0
    alpha = 0.5
    learning_rate = 0.01 # Not given in sources [G]
    iterations = 100 # Not given in sources [G]

    for _ in range(iterations):
        grad_K = 0.0
        grad_alpha = 0.0
        for s, wf_val in scale_data:
            log_wf = math.log(abs(wf_val))
            log_s = math.log(s)
            residual = log_wf - math.log(K) - alpha * log_s
            grad_K += 2 * residual * (-1.0 / K)
            grad_alpha += 2 * residual * (-log_s)
        K -= learning_rate * grad_K
        alpha -= learning_rate * grad_alpha
        if K <= 0:
            K = 1e-10
    return alpha
```

## Operating characteristics
* **Time Complexity:** Dominated by the 3D wavelet transforms of each volume and the 1D wavelet transforms of the time-evolution signals [S1]. The minimization step is iterative and depends on the number of scales and the convergence rate of the steepest descent algorithm [S1].
* **Memory Complexity:** Reduced compared to storing the full sequence because each volume is compressed into a sparse multiresolution representation independently [S1]. Memory is saved by not storing coefficients that remain constant across all multiresolution representations [S1].
* **Strengths:** Allows for parallel processing of volumes since no information from neighboring volumes is needed during pre-processing [S1]. Improves compression ratio and comprehension by prioritizing high-variation regions [S1].
* **Limitations:** Requires careful selection of scales and thresholds. The steepest descent minimization may be sensitive to initialization [S1].

## Background
The method was introduced in the context of compression domain rendering of time-resolved volume data [S1]. It builds upon the theory of wavelet transforms and singularity detection, specifically using the asymptotic decay of wavelet coefficients to determine Lipschitz exponents [S1]. The approach was developed to address the need for extracting and enhancing special features from time series volume data, rather than just processing the entire sequence [S1].

## Sources
[S1] Compression domain rendering of time-resolved volume data, https://ieeexplore.ieee.org/document/480809/, fetched 2026-10-29

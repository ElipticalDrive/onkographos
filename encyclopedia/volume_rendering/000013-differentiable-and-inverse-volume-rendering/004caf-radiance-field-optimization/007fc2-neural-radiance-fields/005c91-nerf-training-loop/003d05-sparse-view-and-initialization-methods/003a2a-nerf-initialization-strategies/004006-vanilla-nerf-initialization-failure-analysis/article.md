# Vanilla-NeRF Initialization Failure Analysis

Also called: ReLU initialization failure

## Overview
This analysis identifies the root causes of random training failures in standard (Vanilla) NeRF implementations, attributing them to poor initial weight distributions and the specific behavior of the ReLU activation function on density parameters [S1]. It contrasts this failure mode with robust initialization strategies that guarantee consistent convergence [S1].

## How it works
**Inputs:**
*   Scene data (camera poses, images) [G].
*   MLP weights $W$ initialized from a standard zero-mean distribution (e.g., Kaiming uniform) [G].

**Outputs:**
*   Trained NeRF model (converged or failed) [S1].

**Data Structures:**
*   Standard fully connected MLP layers [G].
*   The density output $\sigma_{\text{raw}}$ is the final layer output before activation [G].
*   Exact layouts, sizes, and bit packing: Not given in the sources [S1].

**Method Steps:**
1. Initialize MLP weights from a zero-mean distribution, resulting in an initial output distribution for density with 0 mean and 0 variance [S1].
2. Apply ReLU activation to the raw density output: $\sigma = \max(0, \sigma_{\text{raw}})$ [S1].
3. Compute volume rendering transmittance $T$ and alpha $\alpha$ using $\sigma$ [G].
4. Update weights via gradient descent [G].

**Formulas:**
*   Standard parametrization: $\sigma = \max(0, \sigma_{\text{raw}})$, where $\sigma_{\text{raw}}$ is the raw MLP output [S1].
*   Robust parametrization: $\sigma = \exp(\sigma_{\text{raw}} + b)$, where $b$ is a transmittance offset bias [S1].
*   Volume rendering: $T(t_1, t_2) = \exp\left(-\int_{t_1}^{t_2} \sigma(t) \, dt\right)$ and $\alpha(t_1, t_2) = T(t_1, t_2) \left(1 - \exp\left(-\sigma(t_1, t_2) \Delta t\right)\right)$ [G].

**Parameters:**
*   Transmittance offset $b$: Set to a high positive value to ensure initial $\sigma$ is small but non-zero, enabling smooth gradient flow [S1]. Typical values are not given in the sources [S1].
*   Learning rate: Not given in the sources [S1].

**Edge Cases:**
*   **Zero Variance:** Initial weights have 0 mean and 0 variance, clustering $\sigma_{\text{raw}}$ near 0 [S1].
*   **ReLU Dead Zone:** ReLU maps negative values to 0; with $\sigma_{\text{raw}}$ centered at 0, many outputs clamp to 0, preventing a smooth transition from low to high $\alpha$ values [S1].
*   **Low $k$ values:** Failure modes are observed across tested $k$ values in Plenoxels comparisons, though the root cause is initialization rather than scene complexity [S1].
*   **Precision:** Standard float32 is assumed; no specific precision issues are noted beyond standard numerical stability [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vanilla_density_output(raw_sigma: float) -> float:
    """Standard ReLU parametrization prone to initialization failure [S1]."""
    return max(0.0, raw_sigma)

def robust_density_output(raw_sigma: float, transmittance_offset: float) -> float:
    """exp activation with high transmittance offset guarantees convergence [S1]."""
    return math.exp(raw_sigma + transmittance_offset)
```

## Subtopics

### ReLU vs No-ReLU Variant
An ablation study removing the ReLU activation function to assess its impact on geometry capture and histogram consistency [S2]. Removing ReLU causes artifacts around sharp edges and drops all image metrics (PSNR, SSIM, LPIPS) due to inconsistent histograms and larger standard deviation in density values [S2]. Evaluated on the Mip-NeRF 360 dataset to verify ReLU's necessity for capturing fine geometry [S2].

### Low-Rank vs Random Initialization Ablation
A comparison between low-rank weight initialization and Kaiming uniform random initialization for distilled NeRF models [S3, unofficial]. Training a distilled NeRF with rank 40 using random weights (NeRF-rand) leads to poor reconstruction quality (severe blurriness) because the weight distribution differs significantly from low-rank weights (NeRF-lr) [S3, unofficial]. NeRF-lr has more values around 0 with long tails, while NeRF-rand has fewer values around 0 and weights mostly within $[-0.25, 0.25]$ without long tails [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Training Vanilla-NeRF on chair and ship scenes 5 times per $k$-value shows random failure modes with default ReLU, whereas the proposed method converges consistently [S1]. The robust parametrization on $\sigma$ guarantees convergence on all runs across all tested $k$ values, even with poorly initialized MLPs [S1].

## Background
Originated from analysis of Vanilla NeRF training instability [S1]. The failure modes were attributed to the interaction between zero-mean weight initialization and ReLU activation [S1]. The robust solution involves using `exp` activation and high transmittance initialization [S1].

## Sources
[S1] Alpha Invariance: On Inverse Scaling Between Distance and Volume Density in Neural Radiance Fields, https://www.youtube.com/watch?v=YQhBEXC464w, fetched 2026-10-31
[S2] Analyzing the Internals of Neural Radiance Fields, https://doi.org/10.1109/cvprw63382.2024.00288, fetched 2026-10-26
[S3] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)

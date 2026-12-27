# Bjøntegaard Delta PSNR (BD-PSNR) and BD-BR

Also called: BD-BR, BD-PSNR, Bjøntegaard Delta

## Overview
BD-PSNR and BD-BR are metrics used to evaluate lossy compression performance by calculating the average difference in quality (BD-PSNR) or bit-rate (BD-BR) between two rate-distortion (RD) curves [S1]. They set themselves apart from point-wise comparisons by integrating the area between two continuous RD curves, providing a single value that represents the overall efficiency gain or loss [S1, S3].

## How it works
**Inputs:** Two sets of rate-distortion points for a reference method and a test method, where each point consists of a quality metric (e.g., PSNR in dB) and a rate metric (e.g., bit-rate or log file size) [S3].
**Outputs:** A single scalar value representing the average difference in quality (dB) for BD-PSNR, or the average relative difference in bit-rate (%) for BD-BR [S1].

**Data Structures:**
*   **RD Points:** A list of tuples $(R_i, Q_i)$, where $R$ is the rate and $Q$ is the quality [G].
*   **Interpolated Curves:** Continuous functions $Q(R)$ and $R(Q)$ derived from the discrete points [G].

**Steps:**
1.  **Preprocessing:** Remove dominated RD points from both curves [S3].
2.  **Interpolation:** Fit shape-preserving piecewise cubic Hermite interpolation (PCHIP) to the RD curves [S3].
    *   For BD-PSNR, interpolate Quality ($Q$) as a function of Rate ($R$), using log file size as the rate axis [S3].
    *   For BD-BR, interpolate Rate ($R$) as a function of Quality ($Q$), using log file size as the rate axis [S3].
3.  **Determine Common Interval:** Identify the intersection of the rate ranges (for BD-PSNR) or quality ranges (for BD-BR) covered by both curves [S3]. If no valid common interval exists, the metric is undefined [S3].
4.  **Integration:**
    *   **BD-PSNR:** Integrate the difference between the test curve $Q_{test}(R)$ and the reference curve $Q_{ref}(R)$ over the common rate interval $[R_{min}, R_{max}]$ [S3].
        $$ \Delta Q = \frac{1}{R_{max} - R_{min}} \int_{R_{min}}^{R_{max}} (Q_{test}(R) - Q_{ref}(R)) \, dR $$
    *   **BD-BR:** Integrate log file size over the common PSNR interval $[Q_{min}, Q_{max}]$ [S3].
        $$ \Delta R = \frac{1}{Q_{max} - Q_{min}} \int_{Q_{min}}^{Q_{max}} (\log R_{test}(Q) - \log R_{ref}(Q)) \, dQ $$
5.  **Normalization:** Divide the integrated area by the width of the common interval to obtain the average difference [G].

**Parameters:**
*   **Interpolation Method:** PCHIP is specified to preserve the shape of the curve and avoid overshoots common in standard cubic splines [S3].
*   **Rate Axis:** Logarithmic scale for file size is used for both metrics to align with perceptual bitrate savings [S3].

**Pitfalls:**
*   **No Common Interval:** If the two methods do not share a comparable range of rates or qualities, the metric cannot be calculated [S3].
*   **Dominated Points:** Failing to remove dominated points before interpolation can skew the area calculation [S3].
*   **Axis Selection:** Using linear rate for BD-BR vs. log rate can yield different interpretations of efficiency; the sources specify log file size for the rate axis [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def calculate_bd_psnr(rd_points_ref, rd_points_test):
    """
    Calculate BD-PSNR between reference and test rate-distortion curves.
    rd_points: List of tuples (log_rate, psnr)
    """
    # 1. Sort points by rate
    ref_sorted = sorted(rd_points_ref, key=lambda x: x[0])
    test_sorted = sorted(rd_points_test, key=lambda x: x[0])
    
    # 2. Remove dominated points
    ref_clean = remove_dominated(ref_sorted)
    test_clean = remove_dominated(test_sorted)
    
    # 3. Determine common rate interval
    r_min = max(ref_clean[0][0], test_clean[0][0])
    r_max = min(ref_clean[-1][0], test_clean[-1][0])
    
    if r_min >= r_max:
        return None # No common interval
        
    # 4. Interpolate using PCHIP (standard library implementation)
    ref_r = np.array([p[0] for p in ref_clean])
    ref_q = np.array([p[1] for p in ref_clean])
    test_r = np.array([p[0] for p in test_clean])
    test_q = np.array([p[1] for p in test_clean])
    
    interp_ref = PchipInterpolator(ref_r, ref_q)
    interp_test = PchipInterpolator(test_r, test_q)
    
    # 5. Integrate over common interval
    r_fine = np.linspace(r_min, r_max, 1000)
    q_ref_fine = interp_ref(r_fine)
    q_test_fine = interp_test(r_fine)
    
    # Calculate area difference
    diff = q_test_fine - q_ref_fine
    area = np.trapz(diff, r_fine)
    
    # Normalize by interval width
    bd_psnr = area / (r_max - r_min)
    
    return bd_psnr

def remove_dominated(points):
    """
    Remove points dominated by others.
    Assumes points are sorted by rate ascending.
    """
    if not points:
        return []
    
    filtered = []
    max_q = -np.inf
    for r, q in points:
        if q > max_q:
            filtered.append((r, q))
            max_q = q
    return filtered

class PchipInterpolator:
    """Minimal PCHIP implementation for self-contained pseudocode."""
    def __init__(self, x, y):
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.n = len(x)
        self.h = np.diff(self.x)
        self.d = np.diff(self.y) / self.h
        self.m = self._compute_slopes()
        
    def _compute_slopes(self):
        m = np.zeros(self.n)
        for i in range(self.n - 1):
            if self.h[i] == 0 or self.d[i] == 0:
                m[i] = 0
            else:
                w1 = 2 * self.h[i] + self.h[i+1] if i < self.n - 2 else 3 * self.h[i]
                w2 = self.h[i] + 2 * self.h[i+1] if i < self.n - 2 else 3 * self.h[i]
                m[i] = (w1 + w2) / (w1 / self.d[i] + w2 / (self.d[i+1] if i < self.n - 2 else self.d[i]))
        m[-1] = self.d[-1]
        return m
        
    def __call__(self, x):
        idx = np.searchsorted(self.x, x) - 1
        idx = np.clip(idx, 0, self.n - 2)
        h = self.x[idx+1] - self.x[idx]
        t = (x - self.x[idx]) / h
        t2 = t * t
        t3 = t2 * t
        y0, y1 = self.y[idx], self.y[idx+1]
        m0, m1 = self.m[idx], self.m[idx+1]
        return (2*t3 - 3*t2 + 1)*y0 + (t3 - 2*t2 + t)*h*m0 + (3*t2 - 2*t3)*y1 + (t3 - t2)*h*m1
```

## Subtopics

### PSNR Difference Metric for Compression
A metric to quantify rendering quality loss due to compression, calculated as the difference between compressed and uncompressed PSNR values ($\Delta PSNR = PSNR_c - PSNR_o$) [S2]. It is typically negative, representing a quality downgrade after compression, but can be positive if additional optimization improves quality [S2].

### BD-rate and BD-PSNR Calculation Protocol
A protocol for evaluating performance using PSNR, SSIM, LPIPS, and compressed file size [S3]. It mandates removing dominated RD points, fitting shape-preserving PCHIP interpolation using log file size as the rate axis, and integrating over common intervals [S3]. If no valid common interval exists, the metric is marked undefined [S3].

## Operating characteristics
*   **Complexity:** The calculation involves sorting, filtering dominated points, interpolation, and numerical integration. Complexity is dominated by the interpolation and integration steps, typically $O(N \log N)$ for sorting and $O(M)$ for integration on a grid of size $M$ [G].
*   **Performance:** Provides a single scalar value that facilitates objective comparison of compression techniques across multiple scenes or settings, avoiding the impracticality of displaying numerous RD curves [S1].
*   **Strengths:** PCHIP interpolation prevents artificial oscillations in the RD curve [S3].
*   **Limitations:** If insufficient comparable RD points are available, the metric is marked undefined rather than calculated [S3]. If curves do not overlap significantly, the metric is undefined [S3].
*   **When to use:** When comparing two compression methods across a range of bitrates/qualities, especially in ablation studies or benchmarking [S1, S3].
*   **When not to use:** When only a single operating point is available or when the RD curves do not share a common interval [S3].

## Background
BD-PSNR and BD-BR were originally designed within the Video Coding Experts Group (VCEG) – ITU SG 16 – for comparing various video coding techniques [S1]. They were adopted in volumetric and 3D rendering compression research to provide a standardized summary of rate-distortion performance beyond representative operating points [S1, S3]. Implementation has been historically done in Excel VBA [S1].

## Sources
[S1] Wavelet based volumetric medical image compression, https://doi.org/10.1016/j.image.2014.12.007, fetched 2026-10-26
[S2] EntropyGS: An Efficient Entropy Coding on 3D Gaussian Splatting, https://doi.org/10.1109/icassp55912.2026.11462744, fetched 2026-10-30
[S3] Compressing 3D Gaussian Splatting via Cross-Representation Priors, https://doi.org/10.1109/tip.2026.3734453, fetched 2026-10-26

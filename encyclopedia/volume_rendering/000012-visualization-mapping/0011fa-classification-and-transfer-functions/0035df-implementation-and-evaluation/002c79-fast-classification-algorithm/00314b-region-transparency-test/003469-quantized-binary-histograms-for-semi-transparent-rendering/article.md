# Quantized Binary Histograms for Semi-Transparent Rendering

Also called: Brick Histogram Transparency Check, Histogram-based Space Leaping, Quantized Binary Histograms

## Overview
Quantized Binary Histograms are a pre-classification technique used to determine if a spatial region (brick) in a volume dataset is fully transparent, allowing the renderer to skip rendering that region [S1][S3, unofficial]. The method builds conservative histograms of voxel density values and transfer function opacity values, quantized into buckets, to avoid the false negatives (skipping visible regions) associated with simple min-max encoding in pre-classification scenarios [S2][S3, unofficial]. It sets itself apart from min-max encoding by being more sensitive to largely varying data values, making it particularly suitable for segmentation volumes where interpolation is not applicable [S2].

## How it works
### Inputs and Outputs
*   **Inputs:** A volume brick (sub-cube of the volume) [S1][S3, unofficial], a transfer function mapping density values (Hounsfield units or similar) to opacity $\alpha$ [S1], and the domain range $H$ [S2].
*   **Outputs:** A quantized binary histogram for the brick's data, $\sigma$ [S2], a quantized binary histogram for the transfer function's opacity, $\lambda$ [S2], and a boolean result indicating if the brick is transparent [S1].

### Data Structures
Two arrays of size 32 are stored per brick [S2]. The domain $H$ is quantized into 32 buckets of size 128 [S2].
1.  **Brick Histogram ($\sigma$):** An array of 32 integers (or bits) [S2].
    *   $\sigma_i$ indicates if any voxel in the brick has a density value in the interval $[128 \cdot i, 128 \cdot (i+1)]$ [S2].
2.  **Transfer Function Histogram ($\lambda$):** An array of 32 integers (or bits) [S2].
    *   $\lambda_i$ indicates if the transfer function produces non-zero opacity for any density value in the interval $[128 \cdot i, 128 \cdot (i+1)]$ [S2].

### Steps
1.  Initialize two arrays of size 32 with zeros for $\sigma$ and $\lambda$ [S1][S2].
2.  Iterate over each voxel value $v$ in the brick and set $\sigma_{\lfloor v / 128 \rfloor} = 1$ [S1][S2].
3.  Iterate over the transfer function's domain and set $\lambda_{\lfloor x / 128 \rfloor} = 1$ if $\text{opacity}(x) \neq 0$ [S2].
4.  Iterate over all 32 buckets and check if $\lambda_i \wedge \sigma_i = 0$ for every $i$ [S1][S2].
5.  Return `True` if the condition holds for all buckets, otherwise return `False` [S1].

### Formulas
The quantization divides the domain $H = [0..4095]$ into 32 intervals $I_i = [128 \cdot i, 128 \cdot (i+1)]$ for $i \in [0, 31]$ [S2].

**Brick Histogram Definition:**
$$
\sigma_i(B) = \begin{cases} 
1, & \exists x : x \in B, x \in [128 \cdot i..128 \cdot (i+1)] \\
0, & \text{otherwise}
\end{cases}
$$
Where $B$ is the set of all density values present in the brick [S2].

**Transfer Function Histogram Definition:**
$$
\lambda_i = \begin{cases} 
1, & \exists x : \text{opacity}(x) \neq 0, x \in [128 \cdot i..128 \cdot (i+1)] \\
0, & \text{otherwise}
\end{cases}
$$
Where $x \in H$ [S2].

**Transparency Test:**
A brick is considered transparent if and only if:
$$
\forall i \in [0..31] : \lambda_i \wedge \sigma_i = 0
$$
This logical AND operation checks if there is any overlap between the density values present in the brick and the density values that produce opacity [S2].

### Parameters
*   **Bucket Size:** 128 (derived from domain range 4096 / 32 buckets) [S2].
*   **Number of Buckets:** 32 [S2].
*   **Domain Range:** $H = [0..4095]$ (Hounsfield units) [S2]. Note: [S1] describes a generic 8-bit case with a range of 255 and quantization into buckets of size 32, while [S2] specifies the 128/32 structure for Hounsfield units [S1][S2].

### Edge Cases and Pitfalls
*   **Conservative Estimate:** The test is conservative. It may report a brick as visible (opaque) even if all contained values are classified as transparent, due to the coarse granularity of the buckets [S2]. It will never report a visible brick as transparent [S1][S3, unofficial].
*   **Pre-classification Only:** This method is intended for pre-classification. In post-classification, interpolation can introduce values between the sampled points, making min-max encoding more accurate [S2].
*   **Granularity Issues:** If the range of non-transparent values is narrow but falls within a single bucket, the bucket will be marked as 1, potentially causing the brick to be rendered even if the specific values are transparent, provided other values in the brick fall into other buckets or the TF histogram is non-zero in that bucket [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_brick_histogram(brick_voxels, bucket_size=128, num_buckets=32):
    """
    Builds the quantized binary histogram for a brick's voxel values.
    brick_voxels: list of density values in the brick.
    Returns: list of 32 integers (0 or 1).
    """
    sigma = [0] * num_buckets
    for v in brick_voxels:
        idx = v // bucket_size
        if 0 <= idx < num_buckets:
            sigma[idx] = 1
    return sigma

def build_tf_histogram(opacity_func, bucket_size=128, num_buckets=32):
    """
    Builds the quantized binary histogram for the transfer function.
    opacity_func: function mapping density value to opacity.
    Returns: list of 32 integers (0 or 1).
    """
    lambda_hist = [0] * num_buckets
    for x in range(num_buckets * bucket_size):
        if opacity_func(x) != 0:
            idx = x // bucket_size
            if 0 <= idx < num_buckets:
                lambda_hist[idx] = 1
    return lambda_hist

def is_brick_transparent(sigma, lambda_hist):
    """
    Checks if a brick is transparent using the histograms.
    sigma: brick histogram.
    lambda_hist: transfer function histogram.
    Returns: True if transparent, False otherwise.
    """
    for i in range(len(sigma)):
        if lambda_hist[i] and sigma[i]:
            return False
    return True
```

## Operating characteristics
*   **Time Complexity:** Pre-processing requires $O(N)$ per brick, where $N$ is the number of voxels in the brick, to build the histogram [S3, unofficial]. The runtime transparency test requires $O(1)$ time, consisting of 32 iterations or bitwise operations [S2].
*   **Memory Complexity:** $O(1)$ per brick, storing two fixed-size arrays of 32 integers or bits each [S2].
*   **Strengths:** The method is efficient for pre-classification [S2]. It is more sensitive to largely varying data values than min-max encoding [S2]. It is suitable for segmentation volumes where labels differ largely and interpolation is not applicable [S2]. It is conservative and never skips visible regions [S1][S3, unofficial].
*   **Limitations:** The method is conservative and may render some transparent regions (false positives) [S2]. It is less accurate than min-max encoding for post-classification [S2].

## Background
The technique was proposed by Grimm et al. in 2004 [S2][S3, unofficial] as part of a hybrid transparent region removal and skipping technique for CPU-based volume raycasting. It addresses the limitations of min-max encoding in pre-classification scenarios, particularly for segmentation data [S2].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Memory efficient acceleration structures and techniques for CPU-based volume raycasting of large data, https://doi.org/10.1109/svvg.2004.8, fetched 2026-10-26
[S3] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)

## Subtopics

### Min-Max Encoding
Stores only the minimum and maximum density values in a brick [S2]. It sets itself apart by being exact for post-classification but too granular for large pre-classification regions [S2]. Choose for post-classification where interpolation applies [S2]. [Min-Max Encoding](min-max-encoding.md)

### Summed Area Table (SAT)
Encodes the opacity integral to allow constant-time approximation of opacity over an interval [S2]. It sets itself apart by providing exact integral sums rather than binary existence flags [S2]. Choose for post-classification [S2]. [Summed Area Table](summed-area-table.md)



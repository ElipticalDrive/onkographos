# Masked Distance Field Histogram Analysis

Also called: Masked Distance Field Histogram

## Overview
Masked Distance Field Histogram Analysis is a technique for quantifying the geometric overlap between a target volume (e.g., a resident's drilled cavity) and a reference volume (e.g., an expert's drilled cavity) by comparing the distributions of distance field values within and outside the target region [S1]. It differs from mutual information-based approaches like Bruckner and Möller by employing a masking strategy on expert-derived distance fields and using Earth-Mover’s Distance (EMD) for the interior distribution [S1].

## How it works
The method constructs a high-dimensional feature vector representing the similarity between a test volume and one or more reference volumes [S1]. It operates on binary volumetric data where a voxel is either occupied (part of the cavity) or empty [S1].

### Inputs and Outputs
**Inputs:**
1. **Reference Volume ($R$):** The expert's ground-truth binary volume [S1].
2. **Test Volume ($T$):** The target binary volume to be evaluated [S1].
3. **Distance Field ($D_R$):** The signed distance field computed from $R$ [S1].
4. **Histogram Parameters:** Number of bins $n$, penalty scaling parameter $s$ [S1].

**Outputs:**
1. **Feature Vector:** A vector containing $\omega_{in}$ and $\omega_{out}$ scores for the test volume against the reference [S1].

### Data Structures
* **Distance Field ($D_R$):** A 3D grid of floating-point values. $D_R(v) = 0$ on the surface, positive inside, negative outside [S1].
* **Histogram ($H$):** A 1D array of size $n$. Each bin $i$ (where $i=1 \dots n$) stores the count of voxels whose distance field value falls within the bin's range [S1].
* **Mask:** The binary test volume $T$, used to select voxels from $D_R$ [S1].

### Steps
1. **Generate Reference Distance Field:** Compute the Euclidean distance field $D_R$ for the reference volume $R$ [S1].
2. **Mask Distance Field:** Apply the test volume $T$ as a mask to $D_R$ [S1].
3. **Compute Histograms:** Compute histograms from the masked distance field to extract features representing overlap [S1].
4. **Construct Feature Vector:** Combine the computed distance measures to form the final feature vector [S1].

### Formulas
**Inside Score:**
$$ \omega_{in}(A_{in}, B_{in}) = EMD(A_{in}, B_{in}) $$
Where $A_{in}$ is the histogram of the reference distance field masked by the test volume, and $B_{in}$ is the histogram of the same distance field masked by the reference volume [S1].

**Outside Score:**
$$ \omega_{out}(A_{out}) = \frac{\sum_{i=1}^{n} (n-i) \cdot s \cdot A_{out}[i]}{\sum_{i=1}^{n} i \cdot s} $$
Where $n$ is the number of bins in histogram $A_{out}$, $s$ is a penalty scaling parameter, and $A_{out}[i]$ is the count in the $i$-th bin [S1].

**Parameters:**
* $n$: Number of bins in the histogram [S1].
* $s$: Penalty scaling parameter. Typical value: $1.2$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def masked_distance_field_histogram_analysis(reference_volume, test_volume, num_bins=100, s=1.2):
    """
    Computes the feature vector for a test volume against a reference volume.
    
    Args:
        reference_volume: Binary 3D array (1 for occupied, 0 for empty).
        test_volume: Binary 3D array (1 for occupied, 0 for empty).
        num_bins: Number of histogram bins (n).
        s: Penalty scaling parameter.
        
    Returns:
        feature_vector: List containing omega_in and omega_out scores.
    """
    # Step 1: Generate Reference Distance Field [G]
    dist_field_ref = compute_signed_distance_field(reference_volume)

    # Step 2: Mask Distance Field with Test Volume [S1]
    masked_dist_field = dist_field_ref * test_volume

    # Step 3: Compute Histograms [S1]
    # [S1] specifies positive values represent the inside region, and negative values represent the outside region.
    inside_vals = [v for v in masked_dist_field.flatten() if v > 0]
    outside_vals = [v for v in masked_dist_field.flatten() if v < 0]

    # Determine bin range from data [G]
    all_vals = inside_vals + outside_vals
    min_val = min(all_vals) if all_vals else -1.0
    max_val = max(all_vals) if all_vals else 1.0
    bin_width = (max_val - min_val) / num_bins

    def compute_histogram(values, n, min_v, bw):
        hist = [0.0] * n
        for v in values:
            idx = int((v - min_v) / bw)
            if 0 <= idx < n:
                hist[idx] += 1.0
        return hist

    hist_in = compute_histogram(inside_vals, num_bins, min_val, bin_width)
    hist_out = compute_histogram(outside_vals, num_bins, min_val, bin_width)

    # Reference baseline histograms [S1]
    masked_ref_dist = dist_field_ref * reference_volume
    ref_inside_vals = [v for v in masked_ref_dist.flatten() if v > 0]
    ref_hist_in = compute_histogram(ref_inside_vals, num_bins, min_val, bin_width)
    # Reference outside histogram is all zeros because the reference mask excludes outside voxels [S1]
    ref_hist_out = [0.0] * num_bins

    # Step 4: Calculate Inside Score (EMD) [S1]
    omega_in = earth_movers_distance_1d(hist_in, ref_hist_in)

    # Step 5: Calculate Outside Score (Weighted Sum) [S1]
    numerator = 0.0
    denominator = 0.0
    for i in range(1, num_bins + 1):
        weight = (num_bins - i) * s
        numerator += weight * hist_out[i - 1]
        denominator += i * s

    omega_out = numerator / denominator if denominator != 0 else 0.0

    # Step 6: Construct Feature Vector [S1]
    feature_vector = [omega_in, omega_out]
    return feature_vector

def compute_signed_distance_field(binary_volume):
    # [G] Computes Euclidean distance field: positive inside, negative outside, zero on surface.
    pass

def earth_movers_distance_1d(hist1, hist2):
    # [G] 1D EMD is L1 distance between cumulative distribution functions.
    cdf1 = [0.0] * len(hist1)
    cdf2 = [0.0] * len(hist2)
    sum1, sum2 = 0.0, 0.0
    for i in range(len(hist1)):
        sum1 += hist1[i]
        sum2 += hist2[i]
        cdf1[i] = sum1
        cdf2[i] = sum2
    norm1 = cdf1[-1] if cdf1[-1] != 0 else 1.0
    norm2 = cdf2[-1] if cdf2[-1] != 0 else 1.0
    cdf1 = [x / norm1 for x in cdf1]
    cdf2 = [x / norm2 for x in cdf2]
    return sum(abs(a - b) for a, b in zip(cdf1, cdf2))
```

### Edge Cases and Pitfalls
* **Undefined EMD for Outside Histograms:** Direct EMD on outside histograms fails because the reference baseline histogram ($B_{out}$) contains only zero-valued bins, making EMD undefined or trivial. A weighted sum is used instead [S1].

## Subtopics

### Histogram Distance Scoring
This variant specifically refers to the calculation of the $\omega_{in}$ and $\omega_{out}$ scores. $\omega_{in}$ uses Earth-Mover’s Distance to compare the interior distance distributions, while $\omega_{out}$ uses a weighted sum to penalize errors in the exterior region of the test volume relative to the expert's distance field. The weighting function $(n-i) \cdot s$ assigns weights based on the bin index [S1].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Captures shape information effectively by using distance fields. The masking approach allows for comparing a test volume against a reference even if the test volume is smaller or incomplete [S1].
* **Limitations:** Requires pre-processing to generate distance fields. It is designed for binary volumes (occupied/empty) [S1].
* **When to use:** Suitable for evaluating performance in virtual surgery or training scenarios where a resident's action (e.g., drilling) is compared to an expert's reference [S1].

## Background
The method was introduced in the context of virtual mastoidectomy performance evaluation [S1]. It was developed to provide a quantitative measure of the overlap between a resident's drilled cavity and an expert's drilled cavity [S1]. The approach was inspired by the work of Bruckner and Möller, who used distance fields and mutual information for isosurface comparison [S1]. However, this method diverges by using a masking strategy and Earth-Mover’s Distance to construct a high-dimensional feature vector for interactive visualization and analysis of multi-volume datasets [S1].

## Sources
[S1] Virtual mastoidectomy performance evaluation through multi-volume analysis., https://doi.org/10.1007/s11548-012-0687-4, fetched 2026-11-08

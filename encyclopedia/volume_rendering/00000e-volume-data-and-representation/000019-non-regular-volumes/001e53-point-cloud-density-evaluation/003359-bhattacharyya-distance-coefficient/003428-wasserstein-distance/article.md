# Wasserstein Distance
Also called: Wasserstein Distance Volumes, Wasserstein Distance for Volumes

## Overview
Computes the 1D Wasserstein distance between the distribution of voxel values inside a target object and those outside, serving as a shape and alignment metric for non-regular volumes [S1, unofficial]. It differs from sibling methods like the Isosurface Similarity Map (ISM) by operating directly on voxel value distributions rather than surface geometry [12840-isosurface-similarity-map-ism.md].

## How it works
**Inputs:**
- Target volume array [S1, unofficial].
- Binary mask identifying the target object (voxels > 0) [S1, unofficial].

**Outputs:**
- Scalar distance value [G]. (Not given in the sources.)

**Data Structures:**
- Two 1D arrays of scalar values: $P$ for voxels inside the mask, $Q$ for voxels outside the mask [S1, unofficial].

**Steps:**
1. Flatten the target volume array [S1, unofficial].
2. Create a binary mask where target values are greater than 0 [S1, unofficial].
3. Extract voxel values into array $P$ (inside mask) and array $Q$ (outside mask) [S1, unofficial].
4. Compute the 1D Wasserstein distance between $P$ and $Q$ [S1, unofficial].

**Formula:**
The exact computation is not given in the sources [S1, unofficial]. For discrete distributions, the 1D Wasserstein distance ($W_1$) is computed as the integral of the absolute difference between their empirical cumulative distribution functions (CDFs) [G]:
$$ W_1(P, Q) = \int_{-\infty}^{\infty} |F_P(x) - F_Q(x)| \, dx $$
where $F_P$ and $F_Q$ are the step functions representing the sorted cumulative mass of $P$ and $Q$ respectively.

**Parameters:**
- Exponent $p$: Set to 1 for the $W_1$ metric [S2].

**Edge Cases:**
- If comparing two distinct volumes with unequal non-overlapping sets, a transportation problem with penalties for unassigned elements is required [S3].
- High memory and computation requirements for the transportation variant necessitate down-sampling both volumes to 1/3 of their original resolution before processing [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wasserstein_1d(volume, mask):
    """
    Computes the 1D Wasserstein distance between voxel values
    inside and outside a binary mask [S1, unofficial].
    """
    # Flatten volume and mask to 1D arrays
    flat_volume = volume.flatten()
    flat_mask = mask.flatten()
    
    # Extract values inside (P) and outside (Q) the mask
    inside_mask = flat_mask > 0
    P = flat_volume[inside_mask]
    Q = flat_volume[~inside_mask]
    
    # Sort both arrays to compute empirical CDFs
    sorted_P = sorted(P)
    sorted_Q = sorted(Q)
    
    # Compute empirical CDFs: step functions at each unique value
    all_values = sorted(set(sorted_P + sorted_Q))
    if not all_values:
        return 0.0
        
    cdf_P = []
    cdf_Q = []
    idx_P = 0
    idx_Q = 0
    n_P = len(sorted_P)
    n_Q = len(sorted_Q)
    
    for val in all_values:
        # Advance indices to include all elements <= val
        while idx_P < n_P and sorted_P[idx_P] <= val:
            idx_P += 1
        while idx_Q < n_Q and sorted_Q[idx_Q] <= val:
            idx_Q += 1
        cdf_P.append(idx_P / n_P if n_P > 0 else 0.0)
        cdf_Q.append(idx_Q / n_Q if n_Q > 0 else 0.0)
        
    # Integrate absolute difference of CDFs
    total_distance = 0.0
    for i in range(1, len(all_values)):
        dx = all_values[i] - all_values[i-1]
        total_distance += dx * abs(cdf_P[i] - cdf_Q[i])
        
    return total_distance
```

## Subtopics

### [Interval Distortion Metric](7945-interval-distortion-metric.md)
Computes the mean absolute distance between two uniform distributions defined by intervals $[t0_{lo}, t0_{hi}]$ and $[t1_{lo}, t1_{hi}]$. It serves as a shape and alignment metric by evaluating the 1D Wasserstein distance between the distribution of voxel values inside a target object and those outside, building on the Wasserstein Distance method [Parent]. Unlike the Wasserstein Distance which operates on full histograms, this metric focuses specifically on the distortion between interval bounds [Parent].

### [Masked Distance Field Histogram Analysis](20959-masked-distance-field-histogram-analysis.md)
Masked Distance Field Histogram Analysis is a technique for quantifying the geometric overlap between a target volume (e.g., a resident's drilled cavity) and a reference volume (e.g., an expert's drilled cavity) by comparing the distributions of distance field values within and outside the target region. It differs from mutual information-based approaches like Bruckner and Möller by employing a masking strategy on expert-derived distance fields and using Earth-Mover’s Distance (EMD) for the interior distribution.

### Histogram Matching via Wasserstein Distance
An optimization objective that minimizes the difference between rendered ($H'$) and reference ($H_{gt}$) histograms using the Wasserstein distance, computed via cumulative distribution functions (CDF) [S2].
**Steps:**
1. Compute the CDF for both rendered and reference histograms at each pixel and scale [S2].
2. Sum the errors $E$ over all scales ($\alpha, \beta, \sigma$) to get the total error $E_{total}$ [S2].
**Formula:**
$$ E(\theta, \alpha, \beta, \sigma) = \int_{R^2} \int_0^1 |cdf_{H'}(x, k; \theta, \alpha, \beta, \sigma) - cdf_{H_{gt}}(x, k; \alpha, \beta, \sigma)|^{1/p} \, dk \, dx $$ [S2].
where $cdf_H(x, k; \cdot) = \int_0^k H(x, j; \cdot) \, dj$ [S2].
**Parameter:**
- $p$: Exponent for the Wasserstein distance; set to 1 in experiments [S2].

### Sanchez-Cruz & Bribiesca Distance Method
Computes distances between two volumes $A$ (reference) and $B$ (test) using their non-overlapping voxel sets [S3].
**Steps:**
1. Compute non-overlapping voxel sets $A - B$ and $B - A$ [S3].
2. Solve the transportation problem to assign elements between the two sets with the smallest distance between corresponding elements [S3].
3. Assign a penalty to unassigned elements if set sizes are unequal [S3].
**Pitfall:**
- High memory and computation requirements necessitate down-sampling both volumes to 1/3 of their original resolution before processing [S3].

## Operating characteristics
The base 1D method's time and memory complexity are not given in the sources [S1, unofficial]. The transportation variant requires high memory and computation, requiring down-sampling to 1/3 resolution [S3]. It provides a closed-form solution for 1D distributions [S2]. It is computationally expensive for large 3D volumes without down-sampling [S3]. It is used for evaluating shape fidelity in tomographic volumetric additive manufacturing [S1, unofficial], differentiable rendering optimization [S2], and mastoidectomy evaluation [S3]. It should not be used when down-sampling to 1/3 resolution is unacceptable due to precision requirements, or when mutual information is preferred for distance field comparison [S3].

## Background
The method computes 1D Wasserstein distances between voxel value distributions for shape and alignment metrics in tomographic volumetric additive manufacturing [S1, unofficial]. It is applied in differentiable rendering to match rendered and reference histograms across multiple scales [S2]. A variant using non-overlapping voxel sets and a transportation problem was introduced for virtual mastoidectomy performance evaluation [S3].

## Sources
[S1] Dr. TVAM – Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://github.com/rgl-epfl/drtvam, fetched 2026-10-26 (unofficial)
[S2] Locally Orderless Images for Optimization in Differentiable Rendering, https://doi.org/10.1109/cvpr52734.2025.00541, fetched 2026-10-26
[S3] Virtual mastoidectomy performance evaluation through multi-volume analysis., https://doi.org/10.1007/s11548-012-0687-4, fetched 2026-11-08

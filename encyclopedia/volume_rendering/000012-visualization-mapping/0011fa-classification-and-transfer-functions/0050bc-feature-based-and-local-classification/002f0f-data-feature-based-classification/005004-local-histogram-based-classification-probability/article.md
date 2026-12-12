# Local Histogram-based Classification Probability

Also called: Classification Probability (Local Histogram-based Tissue Separation), neighborhood histogram classification

## Overview
Local Histogram-based Classification Probability is a feature-based classification method that resolves ambiguity in volume rendering when distinct materials share identical intensity values but differ in their local neighborhood context [S1]. By computing a classification probability $P$ derived from local histogram range weights, it enables a 2D Transfer Function to distinguish overlapping tissues, such as contrast-filled vessels and spongy bone in CT angiographies, which intensity-only classification cannot separate [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A volume dataset (typically 12-bit precision), a set of $n$ tissue criteria $\Phi_i$, and user-defined confidence weights for each criterion [S1].
*   **Output:** A classification probability $P$ per voxel, stored in the unused upper bits of the voxel data, alongside the original intensity value [S1].

**Data Structures and Layout**
The method utilizes the unused precision in 12-bit voxel datasets [S1]. The classification probability $P$ is stored in the top 4 bits of the 12-bit integer, leaving the lower 8 bits for the original intensity value [S1]. This allows the probability to be transmitted or stored without additional memory overhead [S1].

**Algorithm Steps**
1.  **Define Criteria:** For each tissue type $i$ (where $i=1 \dots n$), define a criterion range $\Phi_i$ (e.g., the intensity range of muscle tissue) [S1].
2.  **Compute Range Weight:** Calculate the range weight $w_r(\Phi_i)$ for the current voxel [S1]. This weight represents the "narrowness" or density of the local histogram within the range $\Phi_i$ [S1]. The local histogram is computed using a neighborhood structure (e.g., double block neighborhoods with block size $8^3$ voxels) [S1].
3.  **Define Confidence Levels:** For each criterion $i$, the user defines two confidence levels, $w_{Ai}$ and $w_{Bi}$, corresponding to confident classification as material A and material B, respectively [S1]. These weights define the transition zone for the classification certainty [S1].
4.  **Calculate Criterion Certainty ($p_i$):** Compute the signed classification certainty $p_i$ for criterion $i$ using the following formulas:
    $$ \mu_i = \frac{w_{Ai} + w_{Bi}}{2} $$
    $$ \delta_i = \frac{w_{Bi} - w_{Ai}}{2} $$
    $$ p_i = C_2\left( \frac{w_r(\Phi_i) - \mu_i}{\delta_i} \right) $$
    where $C_2$ is a clamping function that limits the result to the interval $[-2.0, 2.0]$ [S1]. The sign of $p_i$ indicates the most likely tissue, and the magnitude indicates confidence [S1].
5.  **Calculate Total Probability ($P$):** Compute the total classification certainty $P$ as a weighted sum of individual criterion certainties:
    $$ P = C_1\left( \sum_{i=1}^n \lambda_i p_i \right) $$
    where $C_1$ clamps the result to $[-1.0, 1.0]$, and $\lambda_i$ are weighting factors such that $\sum \lambda_i = 1$ [S1]. The paper uses equal weighting $\lambda_i = 1/n$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_classification_probability(local_histogram, criteria):
    """
    Computes the classification probability P for a single voxel.
    
    Args:
        local_histogram: list of floats, histogram bin counts indexed by intensity.
        criteria: list of dicts, each containing:
            - 'range': tuple (min_val, max_val), the range Phi_i
            - 'w_A': float, confidence level for material A
            - 'w_B': float, confidence level for material B
            - 'lambda': float, weight lambda_i
            
    Returns:
        float, the total classification probability P clamped to [-1.0, 1.0].
    """
    total_P = 0.0
    
    for criterion in criteria:
        phi_min, phi_max = criterion['range']
        w_A = criterion['w_A']
        w_B = criterion['w_B']
        lambda_i = criterion['lambda']
        
        # Calculate range weight w_r(Phi_i) by summing histogram bin counts in the range.
        # The sources describe a piece-wise constant simplification (12 segments, min width 10)
        # but do not provide the exact algorithm [G].
        w_r = sum(local_histogram[j] for j in range(phi_min, phi_max + 1))
        
        # Calculate mu and delta
        mu_i = (w_A + w_B) / 2.0
        delta_i = (w_B - w_A) / 2.0
        
        # Calculate signed certainty p_i
        if delta_i == 0.0:
            p_i = 0.0
        else:
            raw_p = (w_r - mu_i) / delta_i
            # Clamp to [-2.0, 2.0]
            p_i = max(-2.0, min(2.0, raw_p))
            
        # Accumulate weighted sum
        total_P += lambda_i * p_i
        
    # Clamp total P to [-1.0, 1.0]
    P = max(-1.0, min(1.0, total_P))
    
    return P
```

**Parameters and Edge Cases**
*   **Block Size:** The neighborhood for double block histograms uses a block size of $8^3$ voxels [S1].
*   **Histogram Simplification:** To avoid fully resolved block histograms, the method uses piece-wise constant segments (12 segments, minimum width 10) to preserve histogram peaks efficiently [S1].
*   **Precision:** The method relies on 12-bit data to store $P$ in the top 4 bits. If the data is not 12-bit, this storage scheme is not applicable [S1].
*   **Delta Zero:** If $w_{Ai} = w_{Bi}$, $\delta_i = 0$, leading to division by zero. This case should be handled by setting $p_i = 0$ or ignoring the criterion [G].

## Operating characteristics
*   **Time Complexity:** The complexity depends on the neighborhood size and histogram computation. Using double block neighborhoods with $8^3$ blocks and simplified histograms (12 segments) reduces the cost compared to full histograms [S1].
*   **Memory Complexity:** No additional memory is required for the probability value as it is stored in the unused bits of the 12-bit voxel data [S1].
*   **Strengths:** Effectively separates overlapping tissues with identical intensities but different local structures (e.g., vessels vs. bone) [S1].
*   **Limitations:** Requires user-defined confidence levels ($w_A, w_B$) for each criterion, which can be tedious [S1]. Relies on the assumption that local histogram features are discriminative [S1].
*   **When to Use:** When intensity-based classification fails due to overlapping intensity ranges of distinct materials [S1].

## Background
The method was introduced by C. Lundström, P. Ljung, and A. Ynnerman in 2005 in the paper "Extending and Simplifying Transfer Function Design in Medical Volume Rendering Using Local Histograms" [S1]. It addresses the common problem in medical DVR where tissues like contrast-filled vessels and spongy bone have overlapping intensity ranges [S1]. The approach is based on neighborhood histogram analysis, viewing the classification as a type of morphological filtering [S1].

## Sources
[S1] Extending and Simplifying Transfer Function Design in Medical Volume Rendering Using Local Histograms, https://doi.org/10.2312/vissym/eurovis05/263-270, fetched 2026-10-26

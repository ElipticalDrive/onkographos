# Local Histogram-based Classification Probability

Also called: Classification Probability (Local Histogram-based Tissue Separation), neighborhood histogram classification

## Overview
This method separates overlapping tissues in volume rendering by using local histogram range weights as a second attribute (classification probability) alongside intensity, allowing a 2D Transfer Function to distinguish materials with identical intensity values but different neighborhood contexts [S1]. It extends standard intensity-based classification by evaluating the "narrowness" or concentration of intensity values within a local neighborhood, enabling the differentiation of structures like contrast-filled vessels and spongy bone which share similar scalar values [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset, a set of $n$ tissue criteria $\Phi_i$, and user-defined confidence weights for each criterion [S1].
*   **Output:** A classification probability $P$ for each voxel, stored in the unused upper bits of the voxel data, alongside the original intensity [S1].

**Data Structures and Layout:**
The method utilizes the unused precision in 12-bit datasets [S1]. The classification probability $P$ is stored in the top 4 bits of the 12-bit voxel data, leaving the lower 8 bits for the original intensity value [S1].

**Neighborhood Histogram Calculation:**
To compute the local histogram, the method uses a "double block" neighborhood approach [S1]. The volume is partitioned into blocks of size $8^3$ voxels [S1]. For each voxel, the two adjacent blocks it spans are used to compute an interpolated histogram [S1]. The histogram for the neighborhood is approximated using piece-wise constant segments (12 segments with a minimum width of 10) to preserve peak shapes efficiently [S1]. The interpolation weights $c_1$ and $c_2$ for the two blocks are determined by their distances $d_1$ and $d_2$ to the voxel center:
$$ c_1 = \frac{d_2}{d_1 + d_2}, \quad c_2 = \frac{d_1}{d_1 + d_2} $$
where $c_1 + c_2 = 1$ [S1].

**Classification Probability Calculation:**
For each criterion $i$ (representing a specific tissue type, e.g., "large vessels"), the user defines a criterion range $\Phi_i$ and two confidence levels $w_{Ai}$ and $w_{Bi}$ [S1]. These weights define the range weight $w_r(\Phi_i)$ at which the classification is considered confident for material A and material B, respectively [S1]. The weights can be outside the $[0.0, 1.0]$ interval [S1].

The signed classification certainty $p_i$ for criterion $i$ is calculated as follows:

1.  Calculate the mean and delta for the confidence levels:
    $$ \mu_i = \frac{w_{Ai} + w_{Bi}}{2} $$
    $$ \delta_i = \frac{w_{Bi} - w_{Ai}}{2} $$

2.  Calculate the signed classification certainty $p_i$ using the range weight $w_r(\Phi_i)$ and a clamping function $C_2$ that limits the result to $[-2.0, 2.0]$:
    $$ p_i = C_2\left(\frac{w_r(\Phi_i) - \mu_i}{\delta_i}\right) $$
    The sign of $p_i$ denotes the most likely tissue (e.g., negative for large vessels), and the magnitude represents the confidence [S1].

3.  Calculate the total classification certainty $P$ as a weighted sum of individual criterion certainties $p_i$, clamped to $[-1.0, 1.0]$ by function $C_1$:
    $$ P = C_1\left(\sum_{i=1}^n \lambda_i p_i\right) $$
    where $\sum \lambda_i = 1$. The paper uses equal weighting ($\lambda_i = 1/n$) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_classification_probability(w_r_values, criteria):
    """
    Computes the classification probability P for a voxel.
    
    Args:
        w_r_values: List of range weights w_r(Phi_i) for each criterion.
                    Computed via double-block neighborhood histogram interpolation.
        criteria: List of criterion objects. Each has 'w_A' and 'w_B' fields.
        
    Returns:
        P: The total classification probability clamped to [-1.0, 1.0].
    """
    # [Comment] The range weight w_r(Phi_i) requires constructing the local 
    # histogram using the double-block neighborhood method. The volume is 
    # divided into 8^3 blocks. For each voxel, the two containing blocks are 
    # identified, and their piece-wise constant histograms (12 segments, 
    # min width 10) are interpolated using weights c1 = d2/(d1+d2) and 
    # c2 = d1/(d1+d2). The sum of histogram bins within Phi_i is normalized 
    # to yield w_r. This step is not fully detailed in the source [S1].
    
    total_certainty = 0.0
    n = len(criteria)
    lambda_i = 1.0 / n  # Equal weighting as per source
    
    for i, criterion in enumerate(criteria):
        w_A = criterion['w_A']
        w_B = criterion['w_B']
        mu = (w_A + w_B) / 2.0
        delta = (w_B - w_A) / 2.0
        
        # Avoid division by zero if delta is 0
        if delta == 0.0:
            p_i = 0.0
        else:
            raw_p = (w_r_values[i] - mu) / delta
            # Clamp to [-2.0, 2.0]
            p_i = max(-2.0, min(2.0, raw_p))
            
        # Accumulate weighted certainty
        total_certainty += lambda_i * p_i
        
    # Clamp total certainty P to [-1.0, 1.0]
    P = max(-1.0, min(1.0, total_certainty))
    
    return P
```

**Parameters:**
*   **Block size:** $8^3$ voxels for double block neighborhoods [S1].
*   **Histogram segments:** 12 segments with a minimum width of 10 for the piece-wise constant approximation [S1].
*   **Weights:** $w_{Ai}, w_{Bi}$ are user-defined confidence levels, which can be outside $[0.0, 1.0]$ [S1].
*   **Clamping:** $C_2$ clamps to $[-2.0, 2.0]$; $C_1$ clamps to $[-1.0, 1.0]$ [S1].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $w_{Bi} = w_{Ai}$, then $\delta_i = 0$. The implementation must handle this case, typically by setting $p_i = 0$ or using a small epsilon [G].
*   **Histogram Approximation:** The use of piece-wise constant segments is an approximation [S1]. While efficient, it may lose fine details in the histogram shape compared to fully resolved histograms [S1].

## Operating characteristics
*   **Time Complexity:** The method requires computing local histograms for each voxel, which is computationally expensive [S1]. The piece-wise constant segment approximation simplifies the implementation and efficiently preserves histogram peak shapes [S1].
*   **Memory Complexity:** The method stores the classification probability $P$ in the existing voxel data structure (top 4 bits of 12-bit data), requiring no additional memory per voxel for the probability value [S1].
*   **Strengths:** Effectively separates overlapping tissues that have identical intensity values but different local neighborhood contexts (e.g., vessels vs. bone) [S1].
*   **Limitations:** Requires user-defined criteria and confidence levels, which can be time-consuming to tune [S1]. The approximation of histograms may affect accuracy [S1].
*   **When to use:** When intensity-based classification fails to separate overlapping tissues, particularly in medical imaging (e.g., CT angiographies) [S1].

## Background
The method was introduced by C. Lundström, P. Ljung, and A. Ynnerman in the paper "Extending and Simplifying Transfer Function Design in Medical Volume Rendering Using Local Histograms" (EuroVis 2005) [S1]. It addresses the common problem in medical DVR where tissues with overlapping intensity ranges (e.g., contrast-filled vessels and spongy bone) cannot be separated by intensity alone [S1]. The approach is based on neighborhood histogram analysis, which can be seen as a type of morphological filtering [S1].

## Sources
[S1] Extending and Simplifying Transfer Function Design in Medical Volume Rendering Using Local Histograms, https://doi.org/10.2312/vissym/eurovis05/263-270, fetched 2026-10-26

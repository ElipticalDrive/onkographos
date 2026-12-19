# Histogram Equalization

Also called: Automatic Range Mapping, CDF-based Normalization, Data Equalization

## Overview
Histogram Equalization is an automatic technique that redistributes scalar values in volume data to spread out clustered regions, typically to fit a uniform distribution [S1, unofficial][S2]. It solves the problem of high dynamic range (HDR) data where most values are concentrated in a narrow range, causing loss of detail in visualization due to limited lookup table resolution [S1, unofficial]. Unlike its sibling method [Range Mapping](5650-range-mapping.md), which uses piecewise linear functions to maintain continuity and user control, Histogram Equalization is fully automatic but tends to break the continuity of the scalar range and offers little user control [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field or normalized scalar input value $x$ [S1, unofficial][S2].
*   **Output:** A new normalized output $y$ that is uniformly distributed. The output is essentially the same scalar field fed into it, but data values are changed to fit the specified distribution [S2].

**Data Structures:**
The method relies on a discrete histogram to approximate the Cumulative Distribution Function (CDF), commonly implemented with a lookup table for speed [S1, unofficial].
*   **Histogram:** An array of bins counting the frequency of scalar values [G].
*   **PDF (Probability Density Function):** The normalized frequency of each bin [G].
*   **CDF (Cumulative Distribution Function):** The cumulative sum of the PDF [G].

**Steps:**
1.  **Compute Histogram:** Calculate the frequency of each scalar value in the input data [G].
2.  **Normalize to PDF:** Convert frequencies to probabilities. Let $N$ be the total number of voxels and $n_i$ be the count in bin $i$ [G].
3.  **Compute CDF:** Calculate the cumulative sum of the PDF. For a normalized scalar input $x_i$, the CDF is defined as [S1, unofficial]:
    $$CDF(x_i) = \sum_{x_j < x_i} PDF(x_j)$$
4.  **Map Values:** Map the input value $x$ to the output value $y$ using the CDF [S1, unofficial]:
    $$y = CDF(x)$$

**Parameters:**
*   **Target Distribution:** Default is uniform [S2]. Custom distributions like a normal Gaussian curve can be created [S2].

**Pitfalls:**
*   **Continuity Breaking:** The method tends to break the continuities of the scalar range, which may distort the visual interpretation of smooth gradients [S1, unofficial].
*   **Lack of Control:** It provides very little user control over the redistribution process compared to interactive methods like Range Mapping [S1, unofficial].
*   **Extreme Values:** While useful for reducing extreme values back to a range similar to the majority of data values, it does not inherently suppress outliers without additional clipping steps [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def histogram_equalization(scalar_field, num_bins=256):
    """
    Performs histogram equalization on a scalar field.
    Returns a new scalar field with values mapped to a uniform distribution.
    """
    # 1. Compute histogram frequencies
    histogram = [0] * num_bins
    total_voxels = 0
    for value in scalar_field:
        clamped = max(0.0, min(1.0, value))
        bin_idx = int(clamped * (num_bins - 1))
        histogram[bin_idx] += 1
        total_voxels += 1

    # 2. Compute PDF and CDF: CDF(x_i) = sum_{x_j < x_i} PDF(x_j)
    cdf = [0.0] * num_bins
    current_sum = 0.0
    for i in range(num_bins):
        pdf = histogram[i] / total_voxels
        cdf[i] = current_sum  # Strict inequality sum per formula
        current_sum += pdf

    # 3. Create lookup table mapping input bin to output value y = CDF(x)
    lookup_table = [0.0] * num_bins
    for i in range(num_bins):
        lookup_table[i] = cdf[i]

    # 4. Apply mapping to scalar field
    equalized_field = []
    for value in scalar_field:
        clamped = max(0.0, min(1.0, value))
        bin_idx = int(clamped * (num_bins - 1))
        equalized_field.append(lookup_table[bin_idx])

    return equalized_field
```

## Subtopics

### [Range Mapping](5650-range-mapping.md)
Range mapping redistributes scalar values non-linearly to spread regions of interest evenly across a fixed-size lookup table, addressing resolution limitations for HDR data. Unlike [Histogram Equalization](5642-histogram-equalization.md), which automatically redistributes values and breaks continuity, range mapping uses piecewise linear functions to provide user control while maintaining scalar range continuity and order. Choose it when interactive control over feature magnification is required without resolution artifacts.

### [Histogram Population (Normal & Equalized)](15394-histogram-population-normal-equalized.md)
Histogram Population generates the underlying intensity distribution data structures required for transfer function generation in volume rendering. It converts raw scalar voxel values into a normalized format representing either raw frequency (Normal) or cumulative distribution (Equalized). It differs from [Histogram Equalization](5642-histogram-equalization.md) by focusing on histogram geometry construction rather than remapping logic, and from [Range Mapping](5650-range-mapping.md) by providing binned density data for automatic design [G]. Choose it when constructing the foundational histogram geometry for downstream transfer function algorithms [G].

### [JND Space Histogram Equalization for Transfer Function Generation](19926-jnd-space-histogram-equalization-for-transfer-function-gener.md)
This method automatically generates a perceptually linear transfer function by performing histogram equalization on JND-corrected volume data, mapping interesting data into the visible range. It provides an intuitive starting point for exploring and segmenting volume data. It builds on [Histogram Equalization](5642-histogram-equalization.md) by applying equalization in JND-corrected space rather than raw data space. Choose it when perceptual linearity is prioritized over raw data distribution.

### Histogram Stretching with Percentile Clipping
A post-processing step to create a balanced RGB image by suppressing high intensity outliers caused by constructive interference phenomena inherent to diffraction [S3]. Percentile clipping is applied to suppress high intensity outliers [S3]. The maximum intensity $I_{max}$ per color channel is determined by the maximum intensity value after clipping the higher values belonging to the high 0.15 percentile [S3]. Histogram stretching modifies the intensity range using the formula: $I(x, y) = \frac{I(x, y) - I_{min}}{I_{max} - I_{min}}$, where $I_{min}$ and $I_{max}$ are the minimum and maximum values of the intensity respectively [S3]. Choose it when balancing RGB channels in diffraction-based reconstructions [S3].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Scaling:** Not given in the sources [G].
*   **Strengths and Limitations:** Provides speed and simplicity for automatic redistribution, but tends to break the continuities of the scalar range and gives the user very little control [S1, unofficial]. Useful for reducing extreme values back to a range similar to the majority of data values [S2].
*   **When to use and when not:** Not given in the sources [G].

## Background
Histogram Equalization in the context of volume rendering was described by Kniss et al. [15] (cited in [S1, unofficial]) as a basis for range mapping. It is commonly used in scientific visualization to handle high dynamic range (HDR) data, such as earthquake simulations, where non-linear remapping is necessary to enhance features [S1, unofficial]. The technique is implemented in tools such as the "Equalize" module in Data Explorer, which redistributes data values to fit a specified distribution, typically uniform [S2].

## Sources
[S1] PDF Interactive Transfer Function Specification for Direct Volume Rendering ..., https://www.sci.utah.edu/~stevec/papers/transfer_functions.pdf, fetched 2026-10-28 (unofficial)
[S2] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
[S3] Three-dimensional rendering of computer-generated holograms acquired from point-clouds on light field displays, https://doi.org/10.1117/12.2237581, fetched 2026-11-04

# JND Space Histogram Equalization for Transfer Function Generation

Also called: Automatic transfer function generation based on JND space histogram equalization

## Overview
This method automatically generates a perceptually linear transfer function by performing histogram equalization on JND-corrected volume data, mapping interesting data into the visible range [S1]. It provides an intuitive starting point for exploring and segmenting volume data [S1]. It builds on [Histogram Equalization](5642-histogram-equalization.md) by applying the equalization in JND-corrected space rather than raw data space [S1].

## How it works
**Inputs:** A scalar volume dataset $V$ [S1].
**Outputs:** A transfer function $T(v)$ mapping data values to intensity [S1].

**Data Structures:**
1. **JND-Corrected Data:** A volume where each scalar value $v$ is transformed into a perceptual value $p(v)$ based on a JND model [S1].
2. **Normalized Cumulative Histogram:** An array representing the cumulative distribution of the JND-corrected data, scaled to $[0, 1]$ [S1].

**Steps:**
1. **JND Correction:** Transform the input volume data values into JND-corrected space [S1].
2. **Histogram Construction:** Construct the normalized cumulative histogram of the JND-corrected volume data [S1].
3. **Normalization:** Normalize the histogram such that the intensity distribution becomes uniform in JND space [S1].
4. **Transfer Function Generation:** Map the original data values to the normalized cumulative histogram values [S1].
5. **Operator-Specific Application:** For the summation operator, apply the histogram equalization in data space [S1]. For the maximum operator, apply the histogram equalization in image space after projection, storing one unnormalized value per pixel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_jnd_histogram_equalization_tf(volume_data, jnd_model, num_bins, operator='summation'):
    """
    Generates a transfer function using JND space histogram equalization.
    
    Args:
        volume_data: Array of scalar values representing the volume.
        jnd_model: Function mapping data value v to perceptual value p(v).
                   # JND model implementation not specified in sources [G]
        num_bins: Number of histogram bins.
        operator: 'summation' for data-space equalization, 'maximum' for image-space.
        
    Returns:
        transfer_function: A mapping from data value v to intensity t in [0, 1],
                           or a function for image-space equalization.
    """
    # Step 1: JND Correction
    perceptual_values = [jnd_model(v) for v in volume_data]
    
    # Step 2 & 3: Construct and normalize cumulative histogram
    min_p, max_p = min(perceptual_values), max(perceptual_values)
    bin_width = (max_p - min_p) / num_bins if max_p > min_p else 1.0
    
    hist = [0] * num_bins
    for p in perceptual_values:
        idx = int((p - min_p) / bin_width)
        if idx < 0: idx = 0
        if idx >= num_bins: idx = num_bins - 1
        hist[idx] += 1
        
    cumulative = [0] * num_bins
    cumulative[0] = hist[0]
    for i in range(1, num_bins):
        cumulative[i] = cumulative[i-1] + hist[i]
    total = cumulative[-1] if cumulative[-1] > 0 else 1
    cumulative_normalized = [c / total for c in cumulative]
    
    # Step 4: Transfer function mapping
    def map_to_intensity(p):
        idx = int((p - min_p) / bin_width)
        if idx < 0: idx = 0
        if idx >= num_bins: idx = num_bins - 1
        return cumulative_normalized[idx]
        
    # Step 5: Operator-specific application
    if operator == 'summation':
        # Data-space equalization
        return lambda v: map_to_intensity(jnd_model(v))
    elif operator == 'maximum':
        # Image-space equalization after projection
        # Requires projected pixel values; stores one unnormalized value per pixel
        def equalize_image_space(pixel_values):
            p_hist = [0] * num_bins
            for pv in pixel_values:
                idx = int((pv - min_p) / bin_width)
                if idx < 0: idx = 0
                if idx >= num_bins: idx = num_bins - 1
                p_hist[idx] += 1
            p_cum = [0] * num_bins
            p_cum[0] = p_hist[0]
            for i in range(1, num_bins):
                p_cum[i] = p_cum[i-1] + p_hist[i]
            p_total = p_cum[-1] if p_cum[-1] > 0 else 1
            return [c / p_total for c in p_cum]
        return equalize_image_space
    return lambda v: map_to_intensity(jnd_model(v))
```

**Parameters:**
*   **JND Model:** The specific perceptual model used to convert data values to perceptual space [S1]. The exact mathematical formulation is not given in the sources [G].
*   **Number of Bins:** Not given in the sources [S1].
*   **Operators:** The method is applied to six order-independent operators: summation and maximum applied to original data values, gradient magnitude, and the product of data value and gradient magnitude [S1].

**Edge Cases and Pitfalls:**
*   **Volume Rendering Integral:** The theoretical motivation does not strictly apply to volume rendering because the perceptually linear mapping is followed by a non-linear mapping via exponential fall-off from the volume rendering integral [S1]. However, it still provides a good starting point [S1].
*   **View-Dependence:** For the maximum operator, the histogram of volume densities is not a good predictor for pixel values because the operator is strongly view-dependent [S1]. Thus, image-space equalization is used instead of data space [S1].

## Operating characteristics
*   **Strengths:** Provides a perceptually linear starting point for transfer function generation, mapping interesting data into the visible range effectively [S1].
*   **Limitations:** The theoretical basis is weakened by the non-linear nature of the volume rendering integral [S1]. Data-space equalization is insufficient for view-dependent operators like maximum [S1].
*   **When to use:** When an automatic, perceptually motivated starting point for transfer function generation is needed, particularly for order-independent operators [S1].
*   **When not to use:** When strict perceptual linearity is required throughout the entire rendering pipeline, or when dealing with view-dependent operators without image-space equalization [S1].
*   **Time and Memory Complexity:** Not given in the sources [S1].

## Background
The method builds on prior work analyzing histogram value distributions, sometimes combined with gradients [KD98] [EMRY02] or curvature [KWTM03], to automatically generate transfer functions [S1]. It is applied to six order-independent operators proposed by Mora and Ebert [ME04]: summation and maximum applied to original data values, gradient magnitude, and the product of data value and gradient magnitude [S1].

## Sources
[S1] Volume Rendering for High Dynamic Range Displays, https://vccimaging.org/Publications/Ghosh2005VRH/Ghosh2005VRH.pdf, fetched 2026-10-27

# Uniform Quantization

Also called: Low Bit-Width Quantization, Scalar Quantization (SQ), Uniform scalar quantization

## Overview
Uniform quantization is a lossy compression method that maps a continuous or high-precision range of raw data values to a limited set of discrete levels using equal spacing, typically achieving a 4:1 compression ratio by representing 32-bit data with 8 bits [S2, S3, unofficial]. It sets itself apart from [Non-uniform Quantization](5858-non-uniform-quantization.md) by distributing quantization error uniformly across the data domain rather than allocating more levels to regions of perceptual or functional importance, and from [Fixed-rate Block-coding (VTC/S3TC)](5727-fixed-rate-block-coding-vtc-s3tc.md) by operating on individual scalar attributes independently rather than grouping multiple attributes into shared codebooks [S4].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of raw data values $x$ (e.g., voxel densities, 3D Gaussian attributes) with a known or estimated range $[x_{min}, x_{max}]$ [G].
*   **Output:** A stream of quantized integer indices $q$ and the parameters defining the quantization grid ($x_{min}, x_{max}$, and bit-depth) [G].

**Data Structures:**
The method does not inherently define a complex data structure but produces a compact representation [G]. For a bit-depth of $b$ bits, the number of quantization levels is $M = 2^b$ [G]. The output is typically stored as $b$-bit integers [G]. In the context of [Scalar Quantization](5726-scalar-quantization.md), these indices are stored per block alongside local min/max values [G].

**Parameters:**
*   **Bit-depth ($b$):** The number of bits used per value. 8-bit width is commonly chosen to maintain optimal quality while achieving significant storage reduction [S5]. 6-bit width reduces storage further (e.g., by nearly 1 MB in specific Gaussian Splatting contexts) but causes noticeable quality drops [S5].
*   **Range ($x_{min}, x_{max}$):** The minimum and maximum values of the data domain. These must be computed or provided [G].
*   **Quality Factor ($r$):** In some adaptive implementations, a factor $r \in [0.001, 1.0]$ controls quantization quality based on the standard deviation of coefficients, where larger $r$ results in more quantization [S1, unofficial].

**Formulas:**
The step size $\phi$ between quantization levels is defined as:
$$ \phi = \frac{x_{max} - x_{min}}{M} $$
where $M$ is the number of quantization levels [S2, S3, unofficial].

The quantized index $q$ for a value $x$ is computed as:
$$ q = \left\lfloor \frac{x - x_{min}}{\phi} \right\rfloor $$
Clamped to the range $[0, M-1]$ [G].

The reconstructed value $\hat{x}$ is:
$$ \hat{x} = x_{min} + q \cdot \phi + \frac{\phi}{2} $$
This centers the reconstruction within the quantization bin [G].

For uniformly distributed source data, the mean squared error (MSE) is:
$$ \sigma^2 = \int_{x_{min}}^{x_{max}} \frac{1}{M} (x - \phi_i)^2 f(x) dx $$
where $f(x) = \frac{1}{x_{max} - x_{min}}$ is the probability density function [S2, S3, unofficial].

For visualization tasks, the error measure incorporates an importance function $\alpha(x)$, such as an opacity transfer function:
$$ \sigma^2 = \int_{x_{min}}^{x_{max}} \frac{1}{M} (x - \phi_i)^2 f(x) \alpha(x) dx $$
where $\alpha(x)$ characterizes the user-defined importance of data values [S2, S3, unofficial].

**Numbered Steps:**
1.  **Analyze Data:** Compute the global or block-local minimum $x_{min}$ and maximum $x_{max}$ of the input data values [G].
2.  **Determine Bit-Depth:** Select the bit-depth $b$ (e.g., 8 bits) based on storage constraints and quality requirements. Calculate $M = 2^b$ [G].
3.  **Compute Step Size:** Calculate $\phi = (x_{max} - x_{min}) / M$ [G].
4.  **Quantize:** For each input value $x$:
    a. Calculate the unclamped index: $q_{raw} = (x - x_{min}) / \phi$ [G].
    b. Clamp $q_{raw}$ to the integer range $[0, M-1]$ [G].
    c. Store the integer $q$ [G].
5.  **Store Metadata:** Store $x_{min}$, $x_{max}$, and $b$ (or $M$) alongside the quantized data stream [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def uniform_quantize(values, bit_depth=8):
    """
    Quantizes a list of float values using uniform scalar quantization.
    
    Args:
        values: List of float values to quantize.
        bit_depth: Number of bits per quantized value (default 8).
        
    Returns:
        quantized_indices: List of integers.
        min_val: Minimum value in the input.
        max_val: Maximum value in the input.
        step_size: The distance between quantization levels.
    """
    if not values:
        return [], 0.0, 0.0, 0.0
        
    min_val = min(values)
    max_val = max(values)
    
    # Handle edge case where all values are identical to avoid division by zero
    if min_val == max_val:
        step_size = 0.0
        return [0] * len(values), min_val, max_val, step_size
        
    num_levels = 1 << bit_depth  # 2^bit_depth
    step_size = (max_val - min_val) / num_levels
    
    quantized_indices = []
    for x in values:
        # Calculate raw index
        raw_index = (x - min_val) / step_size
        
        # Clamp to valid range [0, num_levels - 1]
        if raw_index < 0:
            q = 0
        elif raw_index >= num_levels:
            q = num_levels - 1
        else:
            q = int(raw_index)
            
        quantized_indices.append(q)
        
    return quantized_indices, min_val, max_val, step_size

def uniform_dequantize(quantized_indices, min_val, max_val, bit_depth=8):
    """
    Dequantizes a list of integer indices back to float values.
    
    Args:
        quantized_indices: List of integers from uniform_quantize.
        min_val: Minimum value from uniform_quantize.
        max_val: Maximum value from uniform_quantize.
        bit_depth: Number of bits used (default 8).
        
    Returns:
        reconstructed_values: List of float values.
    """
    if not quantized_indices:
        return []
        
    num_levels = 1 << bit_depth
    step_size = (max_val - min_val) / num_levels
    
    reconstructed_values = []
    for q in quantized_indices:
        # Center the reconstruction in the bin
        value = min_val + q * step_size + step_size / 2.0
        reconstructed_values.append(value)
        
    return reconstructed_values
```

**Edge Cases and Pitfalls:**
*   **Wide Dynamic Range:** If the data has a wide dynamic range (e.g., turbulence flow), uniform quantization can cause important features in later time steps or lower magnitude ranges to become invisible because the quantization levels are spread too thinly over the entire range [S2, S3, unofficial].
*   **Non-Uniform Distributions:** For attributes with non-uniform distributions, such as opacity in 3D Gaussian Splatting (which has peaks at both lower and higher levels), uniform SQ suffers from performance drops at lower bit-depths [S4].
*   **Precision Loss:** Reducing bit-depth too aggressively (e.g., to 6 bits) causes noticeable quality degradation [S5].

## Subtopics

### [Non-uniform Quantization](5858-non-uniform-quantization.md)
Allocates quantization levels non-uniformly to enhance specific features and minimize distortion in regions of interest. Choose this when data has a wide dynamic range or non-uniform importance distribution (e.g., opacity peaks).

### [Attribute-specific Bit Allocation](18697-attribute-specific-bit-allocation.md)
Assigns different bit depths to different attribute channels based on their sensitivity to quantization error. Choose this when different attributes (e.g., position vs. opacity) have different precision requirements.

## Operating characteristics
*   **Time Complexity:** $O(N)$ for quantization and dequantization, where $N$ is the number of data values. The operations involve simple arithmetic and clamping [G].
*   **Memory Complexity:** $O(N \cdot b)$ bits, where $b$ is the bit-depth. This is a significant reduction from $O(N \cdot 32)$ for 32-bit floats [G].
*   **Measured Performance:** 8-bit uniform quantization achieves a 4:1 compression ratio for 32-bit data [S2, S3, unofficial]. In 3D Gaussian Splatting, 8-bit width is chosen for optimal quality [S5], while 6-bit width reduces storage by nearly 1 MB but degrades quality [S5].
*   **Strengths:** Hardware-efficient, particularly for edge devices [S4]. Provides predictable compression ratios, such as 4:1 for 32-bit to 8-bit data [S2, S3, unofficial].
*   **Limitations:** Suboptimal for data with non-uniform distributions or wide dynamic ranges, where important features may be lost [S2, S3, unofficial][S4].
*   **When to Use:** When data is uniformly distributed or when simplicity and hardware efficiency are prioritized over perceptual fidelity in specific ranges [G].
*   **When Not to Use:** When data has a wide dynamic range or non-uniform importance distribution (e.g., opacity in 3DGS), where non-uniform or adaptive quantization is required [S2, S3, unofficial][S4].

## Background
Uniform quantization is one of the simplest lossy compression methods, well-studied in signal processing and visualization [S2, S3, unofficial]. It has been applied to volume rendering of time-varying data, such as turbulence flow, where it serves as a baseline for comparison with non-uniform and adaptive quantizers [S2, S3, unofficial]. In recent years, it has been revisited in the context of 3D Gaussian Splatting (3DGS) compression, where scalar quantization is compared against vector quantization for hardware efficiency on edge devices [S4].

## Sources
[S1] Data compression and redndering applied to the oil and gas industry, https://doi.org/10.70675/90ad1f5ez7aaaz4cf2zb392zb5e4634a3b8f, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19980217078: Efficient Encoding and Rendering of Time-Varying Volume Data, https://archive.org/details/NASA_NTRS_Archive_19980217078, fetched 2026-10-26 (unofficial)
[S3] DTIC ADA349761: Efficient Encoding and Rendering of Time-Varying Volume Data, https://archive.org/details/DTIC_ADA349761, fetched 2026-10-26 (unofficial)
[S4] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26
[S5] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29

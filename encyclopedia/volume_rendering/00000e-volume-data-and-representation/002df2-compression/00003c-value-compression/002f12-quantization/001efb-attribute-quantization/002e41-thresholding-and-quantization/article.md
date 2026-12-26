# Thresholding and Quantization
Also called: Coefficient Thresholding and Quantization

## Overview
Thresholding and Quantization is a lossy compression technique that further reduces the data size of a compact volume model by neglecting or approximating its coefficients [S1, S2]. It solves the problem of excessive memory footprint in hierarchical or transform-based representations by allowing the user to define an acceptable error bound [S1, S2].

## How it works
**Inputs and Outputs:**
- **Input:** Coefficients of a compact model (e.g., wavelet coefficients, PCA coefficients, or tensor decomposition coefficients) [S1, S2].
- **Output:** A reduced or quantized representation that approximates the original model within a user-defined error limit [S1, S2].

**Data Structures:**
The method operates on coefficient sets of the compact model [S1, S2]. Coefficients are transformed into integer values or mapped to a limited set of learned dictionary codewords [S1, S2].

**Steps:**
1. **Thresholding:** Identify coefficients that are close to zero and neglect them (set to zero) [S2]. This approach is typical for wavelet transforms [S2].
2. **Truncation:** Sort the coefficients by magnitude and truncate the least significant ones [S2]. This approach is typical for PCA-like models [S2].
3. **Dictionary-Based Quantization:** Use a learned dictionary with a limited number of codewords [S1]. The dictionary explicitly includes a quantization step, and its entries are learned to best approximate the dataset [S1, S2].
4. **Integer Quantization:** Represent the remaining floating-point coefficients with integer values to reduce precision and storage size [S1, S2].
All approaches make the compact model lossy [S1, S2].

**Formulas:**
Not given in the sources [S1, S2].

**Parameters:**
- **Allowed Error:** The user defines the maximum error that can be introduced by the compression [S1, S2].

**Edge Cases and Pitfalls:**
Not given in the sources [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def threshold_and_quantize(coefficients, threshold_val=None, k=None, quantization_step=1.0, dictionary=None):
    """
    Compress coefficients using thresholding, truncation, and quantization.
    
    Args:
        coefficients: List or array of floating-point coefficients.
        threshold_val: Coefficients with |c| < threshold_val are set to zero.
        k: Number of largest-magnitude coefficients to keep for truncation.
        quantization_step: Step size for uniform quantization [G].
        dictionary: Optional list of codewords for dictionary-based quantization.
        
    Returns:
        Compressed coefficients.
    """
    if threshold_val is None:
        threshold_val = 0.0  # [G] Default; typically derived from allowed_error
        
    if k is None:
        k = len(coefficients)  # [G] Default; typically derived from allowed_error
        
    compressed = list(coefficients)
    
    # Step 1 & 2: Threshold or Truncate
    if threshold_val > 0:
        for i in range(len(compressed)):
            if abs(compressed[i]) < threshold_val:
                compressed[i] = 0.0
    elif k < len(coefficients):
        sorted_indices = sorted(range(len(coefficients)), key=lambda i: abs(coefficients[i]), reverse=True)
        for i in range(len(coefficients)):
            if i >= k:
                compressed[sorted_indices[i]] = 0.0
                
    # Step 3: Dictionary-Based Quantization (mapping to learned codewords) [G]
    if dictionary is not None:
        for i in range(len(compressed)):
            if compressed[i] != 0.0:
                best_idx = min(range(len(dictionary)), key=lambda j: abs(compressed[i] - dictionary[j]))
                compressed[i] = dictionary[best_idx]
                
    # Step 4: Integer Quantization
    for i in range(len(compressed)):
        compressed[i] = int(round(compressed[i] / quantization_step)) * quantization_step
        
    return compressed
```

## Subtopics

### [Sensitivity Threshold Clustering](11422-sensitivity-threshold-clustering.md)
Sensitivity Threshold Clustering is a lossy compression technique for 3D Gaussian Splatting that reduces memory footprint by clustering spherical harmonic (SH) coefficients and Gaussian shape parameters based on their rendering impact. It distinguishes itself from uniform quantization by using sensitivity thresholds to exclude a small fraction of high-impact vectors from clustering, storing them explicitly instead.

## Operating characteristics
- **Memory Complexity:** Reduces memory footprint by storing fewer coefficients or lower-precision values [S1, S2].
- **Measured Performance:** Compression ratios of ~13%, ~2%, ~0.4%, and ~0.1% achieved on dental enamel data using biorthogonal 9/7 wavelet and truncated tensor decompositions [S1].
- **Time Complexity:** Not given in the sources [S1, S2].
- **Strengths:** Allows the user to define the allowed error introduced by the compression [S1, S2].
- **Limitations:** Makes the compact model lossy [S1, S2].
- **When to use:** Used to further reduce data size of compact models (e.g., wavelets, PCA, tensors) before additional lossless encoding [S1, S2].
- **When not to use:** Not given in the sources.

## Background
The technique originates from the field of compressed GPU-based direct volume rendering, where compact models (such as wavelet transforms or tensor decompositions) are used to represent volume data [S1, S2]. It is a standard post-processing step for reducing the size of these models before further encoding (e.g., entropy coding) [S1, S2]. The approach is inspired by techniques used in image compression (e.g., JPEG 2000) and linear algebra (e.g., PCA) [S1, S2].

## Sources
[S1] State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27

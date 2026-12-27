# 3DGS Quantization Compression

Also called: Per-Gaussian Quantization, CompGS-style Compression

## Overview
3DGS Quantization Compression reduces the storage footprint of 3D Gaussian Splatting (3DGS) scenes by quantizing per-Gaussian attributes and employing codebooks, achieving approximately 10× smaller file sizes without significant quality loss [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a trained 3DGS scene containing $N$ Gaussians with position, scale, rotation, opacity, and spherical harmonic (SH) coefficients as input, and outputs a compressed binary representation of the scene attributes [G].

**Data Structures:**
The compressed layout replaces standard FP32 storage with the following per-Gaussian fields [S1, unofficial]:
- Position: FP16 (2 bytes per component).
- Scale: FP16 (2 bytes per component).
- Opacity: INT8 (1 byte).
- SH Coefficients: INT8 or codebook-based indices.

**Steps:**
1. Attribute Extraction: Retrieve raw floating-point values for position, scale, opacity, and SH coefficients for all $N$ Gaussians [G].
2. Position and Scale Quantization: Convert position and scale components from FP32 to FP16 [S1, unofficial].
3. Opacity Quantization: Convert opacity values from the [0, 1] range to INT8 using standard scaling and rounding [G].
4. SH Coefficient Quantization: Convert SH coefficients to INT8 or map them to a shared codebook [S1, unofficial].
5. Storage Assembly: Pack the quantized values into a contiguous binary buffer [G].

**Parameters:**
Position and scales use FP16, opacity uses INT8, and SH coefficients use INT8 or codebook indices [S1, unofficial].

**Edge Cases and Pitfalls:**
Quantization reduces precision, which may affect visual fidelity in high-detail scenes [S1, unofficial]. Codebook-based approaches require managing codebook size to avoid offsetting storage gains [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def quantize_3dgs_attributes(gaussians):
    """
    Quantizes 3DGS attributes for storage.
    gaussians: List of Gaussian objects with attributes p (pos), s (scale), alpha (opacity), sh (coeffs).
    Returns: List of compressed attribute dictionaries.
    """
    compressed_data = []
    for g in gaussians:
        # Position: FP16
        p_fp16 = [struct.pack('e', coord) for coord in g.p]
        
        # Scale: FP16
        s_fp16 = [struct.pack('e', coord) for coord in g.s]
        
        # Opacity: INT8 (uint8, range 0-255)
        alpha_int8 = max(0, min(255, int(round(g.alpha * 255))))
        
        # SH Coefficients: INT8 or Codebook
        sh_int8 = []
        for coeff in g.sh:
            # Standard INT8 quantization for coefficients
            coeff_int8 = max(-128, min(127, int(round(coeff * 127))))
            sh_int8.append(coeff_int8)
            
        compressed_data.append({
            'position': p_fp16,
            'scale': s_fp16,
            'opacity': alpha_int8,
            'sh': sh_int8
        })
    return compressed_data
```

## Subtopics

### [Compact format](24623-compact-format.md)
A memory-efficient storage structure that replaces per-splat floating-point attributes with quantized values and shared codebooks, achieving an order-of-magnitude reduction in storage compared to standard PLY files.

## Operating characteristics
- Storage reduction is approximately 10× compared to standard FP32 storage [S1, unofficial].
- The quantization process scales linearly with the number of Gaussians, $O(N)$ [G].
- Reduced data size enables faster loading and lower memory bandwidth requirements during rendering [S1, unofficial].
- Limitations include potential precision loss in position and SH coefficients, which may impact visual fidelity [S1, unofficial].

## Background
The method originated as part of the broader effort to make 3DGS scenes more practical for storage and transmission [S1, unofficial]. Techniques such as CompGS and LightGaussian have popularized attribute-level quantization and pruning strategies within this family [S1, unofficial].

## Sources
[S1] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)

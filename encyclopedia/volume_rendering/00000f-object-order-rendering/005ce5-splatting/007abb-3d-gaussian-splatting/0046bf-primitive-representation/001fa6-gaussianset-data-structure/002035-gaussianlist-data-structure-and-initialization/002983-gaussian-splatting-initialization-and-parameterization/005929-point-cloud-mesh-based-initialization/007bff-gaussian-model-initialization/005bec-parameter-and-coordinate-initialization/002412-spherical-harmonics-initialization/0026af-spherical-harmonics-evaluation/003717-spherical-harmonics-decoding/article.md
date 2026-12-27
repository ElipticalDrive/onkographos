# Spherical Harmonics Decoding

Also called: RGB SH decoding, SH coefficient unpacking

## Overview
Spherical Harmonics (SH) Decoding extracts and converts stored SH coefficients into RGB color values for 3D Gaussian splats [S1, unofficial]. It interprets compressed, packed coefficient data into a format suitable for rendering [S1, unofficial]. It differs from [Spherical Harmonics Evaluation](3848-spherical-harmonics-evaluation.md) by focusing on data layout and unpacking mechanics rather than mathematical basis function evaluation, and from [Spherical Harmonics Rotation](3985-spherical-harmonics-rotation.md) by handling unpacking prior to rotation [S1, unofficial].

## How it works
**Inputs:**
- A flat `Uint32Array` of SH coefficients, packed 4 per 32-bit word [S1, unofficial].
- The maximum SH degree ($L$), typically 0, 1, 2, or 3 [S1, unofficial].
- A mapping table (`SH_KEYS`) that maps coefficient indices to their corresponding SH basis index [S1, unofficial].

**Outputs:**
- An array of RGB color tuples (or equivalent structures), one for each SH coefficient, representing the unpacked color components [S1, unofficial].

**Data Structures:**
- **Packed Coefficient Array:** A flat `Uint32Array` where coefficients are packed 4 per 32-bit word [S1, unofficial].
- **SH Keys Map:** An array `SH_KEYS` where `SH_KEYS[i]` returns the SH basis index for the $i$-th coefficient sequence [S1, unofficial].
- **Result Array:** An array of color objects, initialized to length equal to the number of coefficients [S1, unofficial].

**Number of Coefficients:**
The total number of coefficients $N$ for a given degree $L$ is calculated as:
$$ N = L \times (L + 2) $$
This yields $N=0$ for $L=0$, $N=3$ for $L=1$, $N=8$ for $L=2$, and $N=15$ for $L=3$ [S1, unofficial]. Standard SH theory uses $(L+1)^2$; the source explicitly specifies $L \times (L + 2)$ [S1, unofficial].

**Steps:**
1. **Initialize:** Compute $N = L \times (L + 2)$. Initialize a result array of length $N$ and an RGB accumulator $[0, 0, 0]$ [S1, unofficial].
2. **Iterate Coefficients:** For each coefficient index $c$ from $0$ to $N-1$:
   a. **Determine Source Index:** Calculate `idx = SH_KEYS[c >> 2]` [S1, unofficial].
   b. **Determine Word Offset:** Calculate `base = idx * 4` and `offset = c & 3` [S1, unofficial].
   c. **Read Word:** Access the packed array at `packed_idx = base + offset`. Default to $0$ if the index is out of bounds [S1, unofficial].
   d. **Decode RGB:** Extract RGB components from the 32-bit word using the offset [S1, unofficial].
   e. **Store Color:** Create a new color object from the decoded RGB values and store it in the result array at index $c$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decode_sh_coefficients(packed_coeffs, sh_keys, degree):
    """
    Decodes packed SH coefficients into an array of RGB color tuples.
    """
    num_coeffs = degree * (degree + 2)
    result = []
    
    for c in range(num_coeffs):
        idx = sh_keys[c >> 2]
        base = idx * 4
        offset = c & 3
        packed_idx = base + offset
        
        word = packed_coeffs[packed_idx] if packed_idx < len(packed_coeffs) else 0
        
        # [G] The source mentions decodeShRgbToArray but does not specify the exact bit-packing.
        # Standard little-endian 8-bit per channel unpacking is applied here.
        r = (word >> (offset * 8)) & 0xFF
        g = (word >> ((offset + 1) * 8)) & 0xFF
        b = (word >> ((offset + 2) * 8)) & 0xFF
        
        result.append((r, g, b))
        
    return result
```

**Parameters:**
- `degree`: Integer, typically 0, 1, 2, or 3 [S1, unofficial].
- `sh_keys`: Array of integers mapping coefficient index to packed array index [S1, unofficial].

**Edge Cases:**
- **Missing Coefficients:** If `packed_idx` is out of bounds, the word defaults to $0$ [S1, unofficial].
- **Degree 0:** The source formula yields $0$ coefficients for $L=0$ [S1, unofficial]. Standard SH requires $1$ coefficient ($Y_{0,0}$); implementations may handle this separately or rely on the formula as-is [S1, unofficial].
- **Precision:** The use of `Uint32` implies fixed-point or packed representation; precision loss may occur if unpacking assumptions mismatch the source format [S1, unofficial].

## Subtopics

### [Spherical Harmonics Degree 0 Color Reconstruction](11528-spherical-harmonics-degree-0-color-reconstruction.md)
Reconstructs base diffuse color from the $l=0$ coefficient for fallback rendering. It differs by evaluating only the constant basis function, providing direction-independent color. Choose it for glTF viewers or point-cloud visualization.

## Operating characteristics
- **Time Complexity:** $O(N)$, linear in the number of coefficients [S1, unofficial].
- **Memory Complexity:** $O(N)$ for the result array [S1, unofficial].
- **Performance:** Fast, involving simple array access and bit manipulation [S1, unofficial].
- **Strengths:** Efficient unpacking of packed data [S1, unofficial].
- **Limitations:** Depends on the specific packing scheme; exact bit-packing details are not given in the sources [S1, unofficial].

## Background
Used in 3D Gaussian Splatting implementations to decode SH coefficients stored in a compact format for efficient rendering [S1, unofficial].

## Sources
[S1] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)

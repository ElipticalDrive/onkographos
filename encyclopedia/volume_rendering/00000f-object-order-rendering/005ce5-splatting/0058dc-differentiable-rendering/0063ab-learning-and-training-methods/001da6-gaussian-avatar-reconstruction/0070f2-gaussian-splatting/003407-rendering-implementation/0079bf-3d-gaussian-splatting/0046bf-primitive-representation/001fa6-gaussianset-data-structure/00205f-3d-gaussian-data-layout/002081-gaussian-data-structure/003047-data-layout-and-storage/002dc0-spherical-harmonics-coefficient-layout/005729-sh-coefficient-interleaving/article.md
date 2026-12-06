# SH Coefficient Interleaving

Also called: SH Data Layout Interleaving, SH Interleaving

## Overview
SH Coefficient Interleaving packs spherical harmonic (SH) coefficients into a single contiguous array by grouping coefficients by channel rather than by degree [S1, unofficial]. It solves the problem of efficient memory access during rendering by ensuring that all color channels for a specific SH degree are stored adjacently [S1, unofficial]. It differs from non-interleaved layouts by optimizing for vectorized processing of the RGB triplet during the final color computation step [S1, unofficial].

## How it works
**Inputs:**
- `sh_dc`: A 3-component vector representing the zeroth-degree (DC) spherical harmonic coefficients [S1, unofficial].
- `sh_rest`: A 1D array containing the higher-order SH coefficients, with a total size of `3 * coeffs_per_channel` [S1, unofficial].
- `coeffs_per_channel`: The number of higher-order coefficients per channel [S1, unofficial].

**Outputs:**
- `result`: A 1D array containing the interleaved SH data, with a total size of `3 + (3 * coeffs_per_channel)` [S1, unofficial].

**Data Structure:**
The output array is structured as follows:
1. The first 3 elements are `sh_dc.x`, `sh_dc.y`, `sh_dc.z` [S1, unofficial].
2. The remaining elements are filled by iterating through the SH degrees (indices `i` from `0` to `coeffs_per_channel - 1`) [S1, unofficial]. For each degree `i`, the coefficients for all 3 channels are appended in order: `sh_rest[0 * coeffs_per_channel + i]`, `sh_rest[1 * coeffs_per_channel + i]`, `sh_rest[2 * coeffs_per_channel + i]` [S1, unofficial].

**Algorithm:**
1. Initialize an empty list `result`.
2. Append `sh_dc.x`, `sh_dc.y`, `sh_dc.z` to `result` [S1, unofficial].
3. For `i` from `0` to `coeffs_per_channel - 1`:
    a. For `j` from `0` to `2`:
        i. Calculate the index in the source array: `index = j * coeffs_per_channel + i` [S1, unofficial].
        ii. Append `sh_rest[index]` to `result` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interleave_sh_coefficients(sh_dc, sh_rest, coeffs_per_channel):
    result = []
    result.append(sh_dc[0])
    result.append(sh_dc[1])
    result.append(sh_dc[2])
    for i in range(coeffs_per_channel):
        for j in range(3):
            index = j * coeffs_per_channel + i
            result.append(sh_rest[index])
    return result
```

**Parameters:**
- `coeffs_per_channel`: The number of higher-order coefficients per channel [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Ensure `sh_rest` has exactly `3 * coeffs_per_channel` elements [S1, unofficial]. Accessing `sh_rest[index]` where `index >= len(sh_rest)` will cause an out-of-bounds error [S1, unofficial].
- **Degenerate Input:** If `coeffs_per_channel` is 0, only the DC coefficients are written [S1, unofficial].

## Subtopics

### [Spherical Harmonic Data Creation and Formatting](17044-spherical-harmonic-data-creation-and-formatting.md)
This method converts raw spherical harmonic (SH) coefficients from input splat data into a specific binary format for storage in a Gaussian Splat asset. It supports multiple encoding formats (`Float32`, `Float16`, `Norm11`, `Norm6`) to balance precision and memory usage. It differs from sibling methods by focusing on the final serialization step into a contiguous byte array, rather than the interleaving of coefficients or the optimization of the splat parameters themselves.

## Operating characteristics
**Time Complexity:** Not given in the sources. [S1, unofficial]
**Memory Complexity:** Not given in the sources. [S1, unofficial]
**Performance:** Not given in the sources. [S1, unofficial]
**Strengths:** Not given in the sources. [S1, unofficial]
**Limitations:** Not given in the sources. [S1, unofficial]

## Background
SH Coefficient Interleaving is a data layout strategy used in 3D Gaussian Splatting to pack spherical harmonic coefficients into a single contiguous array [S1, unofficial].

## Sources
[S1] Brush – A new compatible Gaussian splatting engine, https://github.com/ArthurBrussee/brush, fetched 2026-10-26 (unofficial)

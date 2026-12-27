# Unquantization Functions

Also called: Unquantize10, Unquantize7, Unquantize9

## Overview
Unquantization functions convert integer quantized values back to half-precision float range [S1, unofficial]. They serve as the inverse operation to the quantization step in transform-based volume data compression [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Quantized integer value $\text{Int}(x)$ [S1, unofficial].
*   Output: Half-precision floating-point value $\text{Half}(x)$ [S1, unofficial].

**Data Structures:**
The input is a signed integer [G]. The output is a 16-bit IEEE 754 half-precision float [G].

**Numbered Steps:**
1. Retrieve the quantized integer value $\text{Int}(x)$ and the encoding scale factor $\text{Scale}$ [S1, unofficial].
2. Compute the numerator by scaling the integer and adding the rounding offset: $\text{numerator} = \text{Int}(x) \times 65536 + 32768$ [G].
3. Divide the numerator by $\text{Scale}$ to obtain the half-precision float $\text{Half}(x)$ [S1, unofficial].

**Formula:**
$$ \text{Half}(x) = \frac{\text{Int}(x) \times 65536 + 32768}{\text{Scale}} $$ [S1, unofficial].

Where:
*   $\text{Int}(x)$ is the quantized integer value [S1, unofficial].
*   $65536$ is $2^{16}$, scaling the integer to the full half-precision dynamic range numerator [G].
*   $32768$ is $2^{15}$, added to implement rounding to the nearest integer during the fixed-point to float conversion [G].
*   $\text{Scale}$ is the quantization scale factor determined during the encoding phase [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def unquantize(int_val: int, scale: float) -> float:
    """Converts a quantized integer to a half-precision float."""
    numerator = (int_val * 65536) + 32768
    return numerator / scale
```

**Parameters:**
*   `scale`: The quantization scale factor. Typical values depend on the specific compression block and bit-depth (7-bit or 10-bit) [G]. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `scale` is zero, the result is undefined [G]. The encoder must ensure `scale` is non-zero [G].
*   **Precision Loss:** Converting the result to a true 16-bit half-precision float may introduce additional rounding errors if the intermediate calculation is done in higher precision [G].
*   **Overflow:** If `int_val` is large and `scale` is small, the result may exceed the representable range of half-precision floats ($\pm 65504$) [G].

## Subtopics

### Finish Unquantize
Interpolates between two unquantized endpoints using a weight and converts to final float3 [S1, unofficial]. It is used to reconstruct 3D color vectors from quantized endpoints and interpolation weights [G].
Formula:
$$ \text{Result} = \text{f16tof32}\left( \frac{(\text{endpoint0Unq} \times (64 - \text{weight}) + \text{endpoint1Unq} \times \text{weight} + 32) \times 31}{4096} \right) $$ [S1, unofficial].
Where:
*   $\text{endpoint0Unq}$ and $\text{endpoint1Unq}$ are the unquantized endpoint values [S1, unofficial].
*   $\text{weight}$ is the interpolation weight (0-63) [S1, unofficial].
*   $31/4096$ is the scaling factor for the interpolation [G].
*   $\text{f16tof32}$ converts the half-precision result to a 32-bit float [G].

## Operating characteristics
**Time and Memory Complexity:**
The operation is $O(1)$ per coefficient [G]. Memory usage is minimal, requiring only the storage of the scale factor and the integer values [G].

**Measured Performance:**
Performance depends on the hardware's ability to perform fast integer-to-float conversions and division [G]. On GPUs, these operations are often optimized in hardware for BC6H/BC7 decompression [G].

**Strengths and Limitations:**
*   **Strengths:** Simple, fast, and deterministic [G]. Preserves the dynamic range of the original data when the scale factor is chosen correctly [G].
*   **Limitations:** Precision is limited by the quantization bit-depth [G]. The choice of scale factor is critical for quality [G].

**When to Use:**
Use when decoding block-compressed volume data or textures that were encoded using transform-based quantization (e.g., BC6H) [G].

**When Not to Use:**
Do not use for data that was not quantized using this specific scheme [G]. Do not use if the scale factor is unknown or incorrect [G].

## Background
Unquantization functions are integral to the decoding process of block-compressed formats like BC6H, which are used for high-quality texture and volume data compression [S1, unofficial]. The specific formulas and variants (Unquantize10, Unquantize7) are derived from the BC6H specification and its implementation in real-time graphics pipelines [G].

## Sources
[S1] Real-time BC6H compression on GPU, https://github.com/knarkowicz/GPURealTimeBC6H, fetched 2026-10-27 (unofficial)

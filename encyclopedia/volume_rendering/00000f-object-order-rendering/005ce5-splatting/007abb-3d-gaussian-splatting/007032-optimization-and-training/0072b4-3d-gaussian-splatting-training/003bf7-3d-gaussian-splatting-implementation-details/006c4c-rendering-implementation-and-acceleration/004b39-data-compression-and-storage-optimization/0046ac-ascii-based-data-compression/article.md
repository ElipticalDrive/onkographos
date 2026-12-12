# ASCII-Based Data Compression
Also called: Anywhere Compression, Base 94 Floating-Point Compression, Base 95 Integer Compression

## Overview
ASCII-Based Data Compression is a method for optimizing data transmission speed during the training of 3D Gaussian Splatting models by encoding numerical values into ASCII strings [S1, unofficial]. It uses base-95 integer and base-94 floating-point encoding to reduce payload size and improve throughput, though it introduces decoding overhead [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Numerical data structures (integers, floating-point numbers, color matrices) generated during the training loop of 3D Gaussian Splatting [S1, unofficial].
- Output: ASCII-encoded strings for transmission; decoded numerical values upon receipt [S1, unofficial].

**Data Structures:**
The method transforms standard numerical types into variable-length ASCII strings [S1, unofficial].
- **Integer String:** A single character from the ASCII range [32, 126] [S1, unofficial].
- **Floating-Point String:** A sequence of characters containing an encoded integer part, a separator, and an encoded decimal places part [S1, unofficial].

**Steps:**

1. **Integer Compression (Base 95):**
   - Map each integer value $v$ in the range $[0, 95]$ to a single ASCII character [S1, unofficial].
   - The character set is ASCII codes 32 to 126 (inclusive) [S1, unofficial].
   - Encoding: $c = \text{chr}(v + 32)$ [S1, unofficial].
   - Decoding: $v = \text{ord}(c) - 32$ [S1, unofficial].

2. **Floating-Point Compression (Base 94):**
   - Decompose the floating-point number into an integer component $I$ and a decimal place count $d$ [S1, unofficial].
   - The integer component $I$ must be in the range $[0, 94]$ [S1, unofficial].
   - Map $I$ to an ASCII character using codes 32 to 125 [S1, unofficial].
   - Use ASCII character 126 (`~`) as a separator between the integer part and the fractional part [S1, unofficial].
   - Encoding:
     - Integer part character: $c_I = \text{chr}(I + 32)$ [S1, unofficial].
     - Separator: $c_{sep} = \text{chr}(126)$ [S1, unofficial].
     - Decimal places character: $c_d = \text{chr}(d + 32)$ [S1, unofficial].
     - Result: $c_I + c_{sep} + c_d$ [S1, unofficial].
   - Decoding:
     - Split the ASCII string at the separator character (ASCII 126) [S1, unofficial].
     - Let the left part be the integer ASCII string and the right part be the decimal places string [S1, unofficial].
     - Convert the integer ASCII string to decimal integer $I$ [S1, unofficial].
     - Convert the decimal places string to integer $d$ [S1, unofficial].
     - Calculate $f = I \times 10^{-d}$ [S1, unofficial].

3. **Color Matrix Optimization:**
   - Constrain color matrix values to the range $[0.0, 2.0]$ [S1, unofficial].
   - Round each value to one decimal place, yielding 21 discrete alternatives ($0.0, 0.1, \dots, 2.0$) [S1, unofficial].
   - Map each quantized value to an integer index $k \in [0, 20]$ via $k = \text{round}(v, 1) \times 10$ [S1, unofficial].
   - Encode each index using the Base 95 integer compression algorithm [S1, unofficial].
   - This significantly reduces the data size of the color matrix during transmission [S1, unofficial].

4. **Implementation Considerations:**
   - Avoid using line break characters in the ASCII strings, as they add extra operators in writing and decoding [S1, unofficial].
   - For large matrix traversals, standard loops are too slow; use optimized internal functions (e.g., `torch.where`, `torch.index_select`) to accelerate traversal, though full replacement with compression may not be fast enough [S1, unofficial].
   - Adjusting the `densify_and_prune` process (e.g., removing `densify_and_split`) can improve speed without impacting rendering quality [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_integer_base95(value: int) -> str:
    """Encodes an integer in [0, 95] to a single ASCII character."""
    if not (0 <= value <= 95):
        raise ValueError("Integer out of range [0, 95]")
    return chr(value + 32)

def decode_integer_base95(char: str) -> int:
    """Decodes a single ASCII character back to an integer in [0, 95]."""
    code = ord(char)
    if not (32 <= code <= 126):
        raise ValueError("Invalid ASCII character for base 95 encoding")
    return code - 32

def encode_float_base94(integer_part: int, decimal_places: int) -> str:
    """Encodes a float as I~d using base 94 for I and d."""
    if not (0 <= integer_part <= 94):
        raise ValueError("Integer component out of range [0, 94]")
    if not (0 <= decimal_places <= 94):
        raise ValueError("Decimal places out of range [0, 94]")
    return chr(integer_part + 32) + chr(126) + chr(decimal_places + 32)

def decode_float_base94(s: str) -> float:
    """Decodes an ASCII string back to a floating-point number."""
    sep_idx = s.find(chr(126))
    if sep_idx == -1:
        raise ValueError("Missing separator character")
    i_str = s[:sep_idx]
    d_str = s[sep_idx + 1:]
    I = decode_integer_base95(i_str)
    d = decode_integer_base95(d_str)
    return I * (10 ** -d)

def compress_color_matrix(matrix: list) -> list:
    """Compresses a color matrix by quantizing to 1 decimal place [0.0, 2.0] and encoding."""
    compressed = []
    for val in matrix:
        quantized = round(val, 1)
        index = int(quantized * 10)
        if not (0 <= index <= 20):
            raise ValueError("Color value out of range [0.0, 2.0]")
        compressed.append(encode_integer_base95(index))
    return compressed
```

**Parameters:**
- Integer Base: 95.
- Floating-Point Integer Component Base: 94.
- Color Quantization: 1 decimal place, range $[0.0, 2.0]$.

**Edge Cases and Pitfalls:**
- **Precision and Range:** The integer component $I$ is strictly limited to $[0, 94]$; values outside this range must be scaled or quantized before encoding [S1, unofficial].
- **Matrix Traversal Speed:** Compressing large color matrices is difficult because traversing the matrix takes significant processing time [S1, unofficial].
- **Line Breaks:** Using line break characters in ASCII strings adds extra operators in writing and decoding, which should be avoided [S1, unofficial].
- **Decoding Overhead:** The split and character-to-integer conversion steps introduce CPU overhead that may offset transmission gains for very small payloads [S1, unofficial].

## Operating characteristics
- **Training Speed Improvement:** Gains approximately 6% or less improvement in training speed [S1, unofficial].
- **Data Size Reduction:** Significantly reduces the data size of the color matrix due to quantization and ASCII encoding [S1, unofficial].
- **Limitations:** The method is not fast enough to fully replace standard transmission for large matrices due to traversal overhead [S1, unofficial]. It is primarily effective for small numerical payloads or specific components like color indices [S1, unofficial].
- **When to Use:** Suitable for scenarios where data transmission is a bottleneck and the numerical values can be quantized or fit within the specified ranges [S1, unofficial]. Not suitable for high-precision arbitrary floating-point data without pre-processing [S1, unofficial].

## Background
- **Origin:** Proposed in the paper "I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions" [S1, unofficial].
- **History:** The method is part of a broader effort to improve the training speed of 3D Gaussian Splatting models by optimizing various dimensions including color, learning, structure, and compression [S1, unofficial].
- **Usage:** Used in the training pipeline of 3D Gaussian Splatting to accelerate data transmission between components [S1, unofficial].

## Sources
[S1] I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions, https://arxiv.org/abs/2405.06408v1, fetched 2026-10-26 (unofficial)

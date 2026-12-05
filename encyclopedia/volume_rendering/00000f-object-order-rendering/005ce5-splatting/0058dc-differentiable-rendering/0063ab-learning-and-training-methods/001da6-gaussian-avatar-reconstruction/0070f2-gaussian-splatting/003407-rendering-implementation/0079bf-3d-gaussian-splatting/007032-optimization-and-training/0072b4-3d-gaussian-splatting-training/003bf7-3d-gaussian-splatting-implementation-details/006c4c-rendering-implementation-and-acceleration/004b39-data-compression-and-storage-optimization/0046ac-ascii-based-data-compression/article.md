# ASCII-Based Data Compression
Also called: Anywhere Compression, Base 94 Floating-Point Compression, Base 95 Integer Compression

## Overview
ASCII-Based Data Compression is a method for optimizing data transmission speed during the training of 3D Gaussian Splatting models by encoding numerical values into ASCII strings [S1, unofficial]. It addresses the bottleneck of data transfer between CPU and GPU or across network nodes in distributed training setups. Unlike binary serialization, this method uses base-95 integer and base-94 floating-point encoding to reduce payload size and potentially improve throughput, though it introduces decoding overhead [S1, unofficial]. It is distinct from sensitivity-aware clustering or compact representation methods by focusing on the serialization format rather than the geometric or algebraic structure of the Gaussians [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Numerical data structures (integers, floating-point numbers, color matrices) generated during the training loop of 3D Gaussian Splatting.
- Output: ASCII-encoded strings for transmission; decoded numerical values upon receipt.

**Data Structures:**
The method does not define a new binary data structure but transforms standard numerical types into variable-length ASCII strings.
- **Integer String:** A sequence of characters from the ASCII range [32, 126].
- **Floating-Point String:** A sequence of characters from the ASCII range [32, 126], containing an integer part, a separator, and a fractional part.

**Steps:**

1.  **Integer Compression (Base 95):**
    - Map each integer value $v$ in the range $[0, 95]$ to a single ASCII character.
    - The character set is ASCII codes 32 to 126 (inclusive).
    - Encoding: $c = \text{chr}(v + 32)$.
    - Decoding: $v = \text{ord}(c) - 32$.

2.  **Floating-Point Compression (Base 94):**
    - Decompose the floating-point number into an integer component $I$ and a decimal place count $d$.
    - The integer component $I$ must be in the range $[0, 94]$.
    - Map $I$ to an ASCII character using codes 32 to 125.
    - Use ASCII character 126 (`~`) as a separator between the integer part and the fractional part.
    - Encoding:
        - Integer part character: $c_I = \text{chr}(I + 32)$.
        - Separator: $c_{sep} = \text{chr}(126)$.
        - Fractional part representation: The source describes splitting the string into integer part $I$ and decimal places $d$. The final value is reconstructed as $f = I \times 10^{-d}$. Note: The source implies $d$ is encoded or derived from the string structure, but explicitly states the formula $f = I 10^{-d}$ [S1, unofficial]. The exact encoding of $d$ into the ASCII string is not fully detailed beyond the split mechanism.
    - Decoding:
        - Split the ASCII string at the separator character (ASCII 126).
        - Let the left part be the integer ASCII string and the right part be the decimal places string.
        - Convert the integer ASCII string to decimal integer $I$.
        - Determine $d$ from the decimal places string (source implies $d$ is the number of decimal places or a specific encoding thereof).
        - Calculate $f = I \times 10^{-d}$.

3.  **Color Matrix Optimization:**
    - The color matrix values are constrained to the range $[0.0, 2.0]$.
    - Each value is rounded to one decimal place, resulting in 21 possible alternative numbers ($0.0, 0.1, \dots, 2.0$).
    - These quantized values are then compressed using the ASCII compression algorithm described above.
    - This significantly reduces the data size of the color matrix during transmission [S1, unofficial].

4.  **Implementation Considerations:**
    - Avoid using line break characters in the ASCII strings, as they add extra operators in writing and decoding [S1, unofficial].
    - For large matrix traversals, standard loops are too slow. Use optimized internal functions (e.g., `torch.where`, `torch.index_select`) to accelerate traversal, although full replacement with compression may not be fast enough [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_integer_base95(value: int) -> str:
    """
    Encodes an integer in [0, 95] to a single ASCII character.
    """
    if not (0 <= value <= 95):
        raise ValueError("Integer out of range [0, 95]")
    # ASCII 32 to 126
    return chr(value + 32)

def decode_integer_base95(char: str) -> int:
    """
    Decodes a single ASCII character back to an integer in [0, 95].
    """
    code = ord(char)
    if not (32 <= code <= 126):
        raise ValueError("Invalid ASCII character for base 95 encoding")
    return code - 32

def encode_float_base94(value: float) -> str:
    """
    Encodes a floating-point number into an ASCII string.
    Assumes value can be represented as I * 10^-d where I in [0, 94].
    """
    # Note: The source does not specify how to handle arbitrary floats.
    # It implies a specific range or quantization.
    # We assume the input has been pre-quantized or fits the I * 10^-d model.
    
    # Determine I and d. 
    # Example: if value = 12.34, this method might not apply directly 
    # unless I is the integer part and d is the decimal precision.
    # The source says: "integer component of the floating-point number ... range [0, 94]"
    # and "f = I * 10^-d". This suggests I is the significant integer part 
    # and d is the scale factor.
    
    # For implementation, we need to extract I and d from the float.
    # This is ambiguous in the source. We assume a simplified case where
    # the float is already scaled such that I is the integer part.
    
    # Let's assume the value is small enough or scaled such that:
    # I = int(value)
    # d = number of decimal places required to represent the fractional part accurately?
    # The source says: "split into two part ... integer part I ... decimal places d"
    # and "f = I * 10^-d". This formula is mathematically unusual for standard floats.
    # It likely means the string represents I and d separately.
    
    # Re-reading: "integer component ... range [0, 94]"
    # "ASCII(126) is used to connect the ASCII strings of the integer part and fractional part"
    # "final floating-point value f will be gained by f = I * 10^-d"
    
    # This implies the string is: [Char(I)] + "~" + [Char(d)]?
    # Or is d encoded as a string of digits?
    # "one part is the ASCII string for the integer part ... the other part is the ASCII string for the decimal places d"
    
    # Let's assume d is a single digit or small integer encoded similarly?
    # The source doesn't specify the encoding of d.
    # We will leave the exact encoding of d as a gap [G].
    
    # Placeholder for implementation gap:
    # The source does not specify how 'd' (decimal places) is encoded into the ASCII string.
    # It only says the string is split into integer part I and decimal places d.
    # We assume d is also encoded using the base 94 scheme or a simpler scheme.
    
    # For the purpose of this article, we define the structure:
    # String = EncodeChar(I) + "~" + EncodeChar(d)
    
    # However, without knowing the range of d, we cannot define EncodeChar(d).
    # We will assume d is in [0, 94] for consistency.
    
    # Extract I and d from value.
    # This step is ambiguous. We assume the value is pre-processed.
    # Let's assume value = I * 10^-d.
    # We need to find I and d.
    
    # This is a significant implementation gap.
    # We will note it.
    pass

def decode_float_base94(s: str) -> float:
    """
    Decodes an ASCII string back to a floating-point number.
    """
    # Split by separator
    parts = s.split('~')
    if len(parts) != 2:
        raise ValueError("Invalid floating-point ASCII string")
    
    # Decode integer part I
    I = decode_integer_base95(parts[0])
    
    # Decode decimal places d
    # Again, the encoding of d is not specified.
    # Assuming d is also a single character in base 94?
    # Or is d the length of the second part?
    # The source says "ASCII string for the decimal places d".
    # This implies d is encoded.
    
    # Implementation gap: How is d encoded?
    # We assume d is decoded similarly to I.
    d = decode_integer_base95(parts[1])
    
    # Calculate final value
    f = I * (10 ** -d)
    return f

def compress_color_matrix(matrix: list) -> list:
    """
    Compresses a color matrix by quantizing to 1 decimal place [0.0, 2.0]
    and encoding using ASCII.
    """
    compressed = []
    for val in matrix:
        # Quantize to 1 decimal place
        quantized = round(val, 1)
        # Map to integer index: 0.0 -> 0, 0.1 -> 1, ..., 2.0 -> 20
        # Range [0.0, 2.0] with step 0.1 has 21 values.
        # index = quantized * 10
        index = int(quantized * 10)
        if not (0 <= index <= 20):
            raise ValueError("Color value out of range [0.0, 2.0]")
        # Encode index using base 95 (since 20 < 95)
        compressed.append(encode_integer_base95(index))
    return compressed
```

**Parameters:**
- Integer Base: 95.
- Floating-Point Integer Component Base: 94.
- Color Quantization: 1 decimal place, range [0.0, 2.0].

**Edge Cases and Pitfalls:**
- **Matrix Traversal Speed:** Compressing large color matrices is difficult because traversing the matrix takes significant processing time. Using optimized tensor operations (e.g., `torch.where`) helps but may not be fast enough to fully replace standard transmission [S1, unofficial].
- **Line Breaks:** Using line break characters in ASCII strings adds extra operators in writing and decoding, which should be avoided [S1, unofficial].
- **Densification:** Adjusting the `densify_and_prune` process (e.g., removing `densify_and_split`) can improve speed without impacting rendering quality, but this is a training loop optimization, not a compression step [S1, unofficial].

## Operating characteristics
- **Training Speed Improvement:** Gains approximately 6% or less improvement in training speed [S1, unofficial].
- **Data Size Reduction:** Significantly reduces the data size of the color matrix due to quantization and ASCII encoding [S1, unofficial].
- **Limitations:** The method is not fast enough to fully replace standard transmission for large matrices due to traversal overhead [S1, unofficial]. It is primarily effective for small numerical payloads or specific components like color indices.
- **When to Use:** Suitable for scenarios where data transmission is a bottleneck and the numerical values can be quantized or fit within the specified ranges. Not suitable for high-precision arbitrary floating-point data without pre-processing.

## Background
- **Origin:** Proposed in the paper "I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions" [S1, unofficial].
- **History:** The method is part of a broader effort to improve the training speed of 3D Gaussian Splatting models by optimizing various dimensions including color, learning, structure, and compression [S1, unofficial].
- **Usage:** Used in the training pipeline of 3D Gaussian Splatting to accelerate data transmission between components [S1, unofficial].

## Sources
[S1] I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions, https://arxiv.org/abs/2405.06408v1, fetched 2026-10-26 (unofficial)

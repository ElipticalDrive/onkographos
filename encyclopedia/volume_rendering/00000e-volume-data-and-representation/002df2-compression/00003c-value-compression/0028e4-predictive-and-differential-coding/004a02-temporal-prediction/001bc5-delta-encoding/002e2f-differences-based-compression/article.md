# Differences-based Compression
Also called: Smelyanskiy, Smelyanskiy differences scheme
## Overview
Differences-based Compression is a value compression method that stores quantized differences relative to a block base value, expanding them to 16-bit integers during decompression to reconstruct final data [S1][S2]. It distinguishes itself from sibling methods by utilizing pre-computed shift patterns to handle variable bit-depths efficiently during SIMD-based decompression, avoiding runtime bit-manipulation overhead [S1][S2].
## How it works
**Inputs:** A block of volume data with a known bit-depth per element ($i_{bits}$), a minimum value ($min$), and a maximum value ($max$) for the block [S1][S2].
**Outputs:** A block of reconstructed volume data values [S1][S2].

**Data Structures:**
1. **Block Header:** Contains $min$, $max$, and $i_{bits}$ (the number of bits used to represent the index/difference values) [S1][S2].
2. **Compressed Data:** A bit-stream where each element is stored using $i_{bits}$ bits [S1][S2].
3. **Shift Pattern Table:** A pre-computed lookup table mapping $i_{bits}$ to specific SIMD shuffle/mask instructions required to extract and align the variable-length fields into 16-bit registers [S1][S2].

**Steps:**
1. **Pre-computation (Offline):** For each supported bit-depth $i_{bits}$, compute the SIMD shuffle patterns (masks and indices) required to extract $i_{bits}$-bit chunks from the compressed bit-stream and align them into 16-bit slots [S1][S2]. Store these patterns in the Shift Pattern Table [S1][S2].
2. **Decompression Load:** Load the compressed data for a block [S2]. For SIMD efficiency, load data for multiple elements (e.g., eight elements for 128-bit SSE) into a register [S1][S2].
3. **Pattern Lookup:** Retrieve the appropriate shuffle pattern from the Shift Pattern Table based on the block's $i_{bits}$ [S1][S2].
4. **Expansion:** Apply the shuffle pattern to expand the stored $i_{bits}$-bit differences into 16-bit integer values [S1][S2]. This effectively unpacks the variable-length data into fixed-width 16-bit slots [S1][S2].
5. **Reconstruction:** Add the expanded 16-bit difference values to the block's base value ($min$) to obtain the final volume data values [S1][S2].

**Formula:**
The decompressed value $v_{ijk}$ is computed as:
$$ v_{ijk} = min + (max - min) \times \frac{index}{2^{i_{bits}} - 1} $$
Where:
* $min$ and $max$ are the block boundary values used in the reconstruction formula [S1][S2].
* $index$ is the integer value represented by the $i_{bits}$ bits stored for the element [S1][S2].
* $i_{bits}$ is the number of bits used to represent the index values [S1][S2].

**Parameters:**
* $i_{bits}$: Variable, determined per block [S1][S2].
* SIMD Width: The method processes eight elements per instruction using 128-bit SSE [S1][S2].

**Edge Cases and Pitfalls:**
* **Variable Bit-Depth:** The method must handle blocks with different $i_{bits}$ values [S1][S2]. The pre-computed table ensures that the correct expansion logic is applied without runtime branching for bit manipulation [S1][S2].
* **Precision:** The expansion to 16-bit integers preserves the quantization error introduced by the $i_{bits}$-bit storage [S1][S2].
* **Lookup Overhead:** The overhead of looking up shuffle patterns is negligible in practice [S1][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompress_block(compressed_data, min_val, i_bits, shift_pattern_table):
    # Load data for multiple elements (e.g., eight for 128-bit SSE) [S2]
    num_elements = 8
    loaded_values = compressed_data[:num_elements]

    # Lookup pre-computed shift pattern for the block's bit depth [S1][S2]
    pattern = shift_pattern_table[i_bits]

    # Expand stored differences into 16-bit values using the pattern [S1][S2]
    # The exact bit-packing layout of the compressed stream is not given in the sources [G]
    expanded_values = apply_shuffle_pattern(loaded_values, pattern, i_bits)

    # Add expanded values to the base value to obtain final values [S1][S2]
    final_values = [val + min_val for val in expanded_values]
    return final_values

def apply_shuffle_pattern(values, pattern, i_bits):
    # Simulates the SIMD shuffle expansion to 16-bit values [G]
    return [val for val in values]
```
## Subtopics

### [Differences-based Compression (Mensmann)](5733-differences-based-compression-mensmann.md)
Differences-based Compression (Mensmann) is a hybrid compression scheme that resolves variable-length coding, delta encoding, and brick assembly during decompression. It sets itself apart from its siblings by implementing individual kernels for each supported bit length to handle the variable-length coding addressing modes, while performing delta encoding by adding calculated values to existing volume data rather than overwriting it.

## Operating characteristics
Decompression is efficient due to SIMD parallelism, with lookup table overhead being negligible [S1][S2]. The method requires storage for a small, constant-size shift pattern table relative to the number of supported bit depths [S1][S2]. The method processes eight elements per instruction using 128-bit SSE [S1][S2]. Efficient handling of variable bit-depths via pre-computed patterns provides low overhead [S1][S2].
## Background
Differences-based Compression was employed by Smelyanskiy et al. [SHC* 09] in the context of compressed GPU-based direct volume rendering [S1][S2]. It is part of the broader family of predictive and differential coding methods for volume data [S1][S2].
## Sources
[S1] State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27

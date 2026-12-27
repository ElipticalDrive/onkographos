# Entropy Coding Implementation

Also called: Arithmetic Coding Implementation, Huffman Coding Implementation

## Overview
Entropy Coding Implementation refers to the concrete algorithmic procedures used to map compressed syntax elements into a bitstream using lossless entropy coding schemes [S1, S2]. It solves the problem of efficiently representing the output of predictive or quantization stages by assigning shorter codes to more probable symbols [G]. This method is distinct from the abstract concept of Entropy Encoding by focusing on the specific data structures and state management required for arithmetic or Huffman coding [G]. The implementation typically involves one of two primary paradigms: Arithmetic Coding or Huffman Coding [G]. The choice depends on the statistical properties of the input data and the computational constraints [G].

## How it works
### Inputs and Outputs
*   **Inputs:** A sequence of syntax elements (e.g., coarse residuals, fine residuals, reference indexes [S1], or quantized MLP weights and biases [S2]) and a probability model (static or adaptive) [G].
*   **Outputs:** A compressed bitstream [S1, S2].

### Data Structures
1.  **Arithmetic Coding State:**
    *   `current_range`: A 64-bit integer representing the current interval $[L, H)$ within $[0, 2^{64})$ [G].
    *   `current_value`: A 64-bit integer representing the midpoint or lower bound of the current interval, used for outputting bits [G].
    *   `pending_bits`: A counter for bits deferred due to underflow/overflow handling [G].
2.  **Huffman Coding State:**
    *   `symbol_table`: A mapping from symbol values to their corresponding codewords (bit sequences) [G].
    *   `bit_buffer`: An accumulator for bits not yet aligned to byte boundaries [G].

### Numbered Steps (Arithmetic Coding Variant)
This variant is used for syntax elements like coarse residuals, fine residuals, and reference indexes [S1].
1.  **Initialize:** Set `current_range` to $[0, 2^{64})$ [G]. Initialize `current_value` to 0 [G]. Initialize `pending_bits` to 0 [G].
2.  **Symbol Selection:** For each input symbol $s$:
    *   Retrieve the cumulative probability distribution $P(s)$ for the symbol $s$ from the current probability model [G].
    *   *Optimization:* Rearrange reference candidates so the most recently selected candidate is in the first position to improve coding efficiency [S1].
3.  **Interval Subdivision:**
    *   Calculate the total range $R = H - L$ [G].
    *   Calculate the sub-interval for symbol $s$:
        $$ L_{new} = L + R \times P_{cumulative\_start}(s) $$
        $$ H_{new} = L + R \times P_{cumulative\_end}(s) $$
    *   Update `current_range` to $[L_{new}, H_{new})$ [G].
4.  **Normalization and Output:**
    *   While the most significant bits of $L$ and $H$ are identical:
        *   Output the common bit [G].
        *   Shift both $L$ and $H$ left by 1 bit [G].
        *   If the bit was 0, increment `pending_bits` [G].
        *   If the bit was 1, decrement `pending_bits` [G].
    *   Handle underflow/overflow by detecting when $L$ and $H$ are in the second and third quarters of the range respectively, and shifting accordingly while managing `pending_bits` [G].
5.  **Finalization:** Output the remaining bits of `current_value` to flush the encoder [G].

### Numbered Steps (Huffman Coding Variant)
This variant is used for compressing model files containing quantized weights and biases [S2].
1.  **Frequency Count:** Scan the input data to count the frequency of each unique symbol [G].
2.  **Tree Construction:** Build a Huffman tree by repeatedly combining the two nodes with the lowest frequencies until one root node remains [G].
3.  **Code Assignment:** Traverse the tree to assign binary codes (0 for left, 1 for right) to each leaf node (symbol) [G].
4.  **Encoding:** For each input symbol, append its precomputed binary code to the `bit_buffer` [G].
5.  **Byte Alignment:** When `bit_buffer` contains 8 or more bits, output the most significant byte and shift the buffer [G].
6.  **Finalization:** Output any remaining bits in the buffer, padded with zeros to complete the last byte [G].

### Pseudocode (Arithmetic Coding)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def arithmetic_encode(symbols, prob_model):
    L, H = 0, 2**64
    current_value = 0
    pending_bits = 0
    bit_buffer = 0
    bits_in_buffer = 0

    def output_bit(bit):
        nonlocal bit_buffer, bits_in_buffer, pending_bits
        bit_buffer = (bit_buffer << 1) | bit
        bits_in_buffer += 1
        if bits_in_buffer == 8:
            yield bit_buffer
            bit_buffer = 0
            bits_in_buffer = 0
        if bit == 0:
            pending_bits += 1
        else:
            pending_bits -= 1

    def flush_pending():
        for _ in range(pending_bits):
            yield 0
        nonlocal pending_bits
        pending_bits = 0

    for s in symbols:
        # Optimization: Rearrange reference candidates so the most recently selected is first [S1]
        p_start, p_end = prob_model.cumulative_range(s)
        R = H - L
        L_new = L + R * p_start
        H_new = L + R * p_end
        L, H = L_new, H_new

        while L >= H >> 1:
            yield from output_bit(0)
            L <<= 1
            H <<= 1
        while H <= L >> 1:
            yield from output_bit(1)
            L = (L << 1) | 1
            H = (H << 1) | 1

    yield from output_bit(0)
    yield from flush_pending()
    yield from output_bit(1)
    yield from flush_pending()
```

### Parameters
*   **Arithmetic Coding:** Range size (typically 32-bit or 64-bit integers) [G]. Probability model update frequency (adaptive vs. static) [G].
*   **Huffman Coding:** Symbol alphabet size [G].

### Edge Cases and Pitfalls
*   **Precision Loss:** In arithmetic coding, insufficient bit-width for the range can lead to precision loss and decompression errors. 64-bit integers are recommended for modern implementations [G].
*   **Probability Zero:** If a symbol with zero probability is encountered in an adaptive arithmetic coder, the interval collapses. A smoothing technique (e.g., adding 1 to all counts) is required [G].

## Subtopics

### [Entropy-Based Compression Estimation](15737-entropy-based-compression-estimation.md)
Calculates information entropy to estimate byte count.

### [Table-Lookup Encoding/Decoding](17548-table-lookup-encoding-decoding.md)
Uses precomputed tables for speed.

### [Entropy Coding from Learned Distribution](24345-entropy-coding-from-learned-distribution.md)
Uses neural network outputs for probabilities.

## Operating characteristics
*   **Time Complexity:** Arithmetic coding is $O(N)$ where $N$ is the number of symbols, with a higher constant factor due to arithmetic operations and probability updates [G]. Huffman coding is $O(N)$ for encoding after an $O(K \log K)$ tree construction phase, where $K$ is the alphabet size [G].
*   **Memory Complexity:** Arithmetic coding requires minimal state (few integers) [G]. Huffman coding requires memory proportional to the alphabet size to store the tree and code table [G].
*   **Measured Performance:** Entropy encoding brings an additional 10% model size reduction in neural volumetric representations [S2].
*   **Strengths:** Arithmetic coding achieves near-optimal compression for adaptive sources [G]. Huffman coding is faster and simpler to implement for static distributions [G].
*   **Limitations:** Arithmetic coding is computationally intensive and patent-encumbered in some jurisdictions (though largely expired) [G]. Huffman coding is suboptimal for symbols with probabilities not inverse powers of 2 [G].

## Background
Entropy coding has been a fundamental component of data compression since the work of Shannon and Huffman. In the context of volume rendering and neural representations, it is applied to compress the quantized parameters of neural networks (weights, biases) and the residuals of voxel-based features. Recent implementations, such as those in SPC-NeRF, use arithmetic coding for syntax elements like residuals and reference indexes, while Huffman coding is used for the final model file compression [S1, S2].

## Sources
[S1] SPC-NeRF: Spatial Predictive Compression for Voxel-Based Radiance Field, https://doi.org/10.1145/3795528, fetched 2026-10-26
[S2] ECNR: Efficient Compressive Neural Representation of Time-Varying Volumetric Datasets, https://doi.org/10.1109/pacificvis60374.2024.00017, fetched 2026-10-26

# Table-Lookup Encoding/Decoding
Also called: Direct Lookup Table Method
## Overview
Table-Lookup Encoding/Decoding is a method for implementing entropy codes by replacing complex parsing logic with direct memory access to a precomputed table [S1, unofficial]. It solves the problem of computational overhead in parse-tree-based codes (such as BV, VB, and VV codes) by allowing the encoder or decoder to determine the consumed input bits and the resulting codeword in a single memory lookup [S1, unofficial]. It differs from its siblings by prioritizing speed through cache-friendly table sizes over the theoretical optimality of variable-length parsing without fixed windows, and it avoids the state-tracking complexity of arithmetic coding [S1, unofficial].
## How it works
**Inputs:** An input bit stream and a window size parameter $W$ [S1, unofficial].
**Outputs:** An output bit stream containing the encoded codewords (encoding) or the decoded symbols (decoding) [S1, unofficial].

**Data Structures:**
*   **Lookup Table:** An array of size $2^W$ [S1, unofficial]. Each entry is a fixed-size record (e.g., 32 bits) containing three fields: $l$ (number of bits consumed from the input), $c$ (length of the codeword), and `code` (the bit pattern of the codeword) [S1, unofficial].

**Parameters:**
*   $W$: The window size in bits. It must be at least as long as the longest string on the parse tree (for encoding) or the longest codeword (for decoding) [S1, unofficial].
*   Table Entry Size: Typically 32 bits, though this affects cache performance [S1, unofficial].

**Algorithm Steps:**
1.  Examine the next $W$ bits on the input, using them as an index into the lookup table [S1, unofficial].
2.  Retrieve $l$, $c$, and the codeword from the table entry [S1, unofficial].
3.  Shift $l$ bits off of the input stream [S1, unofficial].
4.  Shift the output buffer by $c$ bits [S1, unofficial].
5.  Place the codeword from the table entry onto the output stream [S1, unofficial].
6.  Repeat until the input stream is exhausted [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def table_lookup_encode(input_bits, lookup_table, W):
    output_bits = []
    input_pos = 0
    input_len = len(input_bits)
    while input_pos + W <= input_len:
        # 1. Examine next W bits, use as index
        index = 0
        for k in range(W):
            index = (index << 1) | input_bits[input_pos + k]
        # 2. Retrieve l, c, code
        l, c, code = lookup_table[index]
        # 3. Shift l bits off input
        input_pos += l
        # 4. Shift output buffer by c bits
        # 5. Place codeword on output
        for k in range(c):
            output_bits.append((code >> (c - 1 - k)) & 1)
    # Handle remaining bits or EOF marker if input_pos < input_len [G]
    return output_bits
```

**Edge Cases and Pitfalls:**
*   **Table Size:** The table size grows exponentially with $W$ ($2^W$ entries) [S1, unofficial]. If the longest code length is excessively long, the table becomes too large for cache [S1, unofficial]. For example, with 32-bit entries, a 16-bit code length yields a 256 KB table, while a 20-bit length yields a 4 MB table, a 1600% increase [S1, unofficial].
*   **Worst Case:** If there are $N$ possible inputs, the longest possible code length is $N-1$ bits, making the table size unmanageable [S1, unofficial].
*   **Cache Misses:** If the table exceeds cache capacity, performance degrades significantly due to memory latency [S1, unofficial].
*   **Input Alignment:** The input stream must be processed in a way that allows reading $W$ bits for lookup, even if only $l$ bits are consumed [S1, unofficial].

## Subtopics

### [Bin Coder](17560-bin-coder.md)
The Bin Coder is a zero-order entropy coding method that partitions a memoryless source into multiple sub-sources (bins) based on bit probability, encoding each with a specialized coder optimized for that specific probability range. It solves the problem of efficiently encoding nonstationary or skewed bit streams by avoiding the computational overhead of arithmetic coding while maintaining high compression ratios through specialized codes (VV and Golomb). It differs from State-Tree Codes by dividing bits by probability rather than switching codes after parsing a string, and from Boliek et al.'s hardware bin coder by eliminating output interleaving overhead.

## Operating characteristics
*   **Time Complexity:** Encoding and decoding are $O(1)$ per codeword, dominated by memory access and bit manipulation. The coding loop is described as "very tight" [S1, unofficial].
*   **Memory Complexity:** $O(2^W)$, where $W$ is the window size. Each entry typically requires 32 bits [S1, unofficial].
*   **Performance:** Extremely fast due to minimal computational overhead, provided the lookup table fits in cache [S1, unofficial].
*   **Strengths:** High speed, simple implementation, low computational overhead compared to arithmetic coding or complex parsing [S1, unofficial].
*   **Limitations:** High memory usage for large $W$; table size explosion with long codewords; requires precomputation of the table [S1, unofficial].
*   **When to Use:** When speed is critical and the code lengths are short enough to fit the lookup table in cache (e.g., $W \le 16$) [S1, unofficial].
*   **When Not to Use:** When memory is constrained, or when code lengths are very long (e.g., $W > 20$), leading to cache misses or excessive memory usage [S1, unofficial].

## Background
The method was explored in the context of length-limited data transformation and compression, specifically for parse-tree-based codes like BV, VB, and VV [S1, unofficial]. The author noted that while arithmetic codes provide the best compression rates, they are too slow, and run-length codes (like Golomb) are fast but only efficient under specific probability distributions [S1, unofficial]. The table-lookup method was designed to achieve a balance between speed and compression efficiency by minimizing computational overhead [S1, unofficial].

## Sources
[S1] Length-Limited Data Transformation and Compression, https://digital.library.unt.edu/ark:/67531/metadc874691/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)

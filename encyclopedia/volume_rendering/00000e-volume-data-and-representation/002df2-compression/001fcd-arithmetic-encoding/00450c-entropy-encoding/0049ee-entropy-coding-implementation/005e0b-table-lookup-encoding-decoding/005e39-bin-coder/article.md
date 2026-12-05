# Bin Coder

Also called: Hybrid Bin Coder Utilizing VV Codes, Hybrid Bin Scheme

## Overview
The Bin Coder is a zero-order entropy coding method that partitions a memoryless source into multiple sub-sources (bins) based on bit probability, encoding each with a specialized coder optimized for that specific probability range [S1, unofficial]. It solves the problem of efficiently encoding nonstationary or skewed bit streams by avoiding the computational overhead of arithmetic coding while maintaining high compression ratios through specialized codes (VV and Golomb) [S1, unofficial]. It differs from State-Tree Codes by dividing bits by probability rather than switching codes after parsing a string, and from Boliek et al.'s hardware bin coder by eliminating output interleaving overhead [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of bits where each bit $i$ has an associated probability $q_i$ of being 1 [S1, unofficial].
*   **Output:** A single compressed bitstream [S1, unofficial].

**Data Structures:**
The coder uses a fixed set of bins. The primary implementation described uses 22 bins [S1, unofficial]. Each bin is defined by the following fields: Bin Number (1–22), Bin Type (VV or Golomb), Code q (probability threshold), W (maximum parse tree string length), and C (maximum code length) [S1, unofficial]. Bins 1–18 are VV bins, and bins 19–22 are Golomb bins [S1, unofficial].

**Parameters:**
*   $q$: Probability of encountering a 1-bit [S1, unofficial].
*   $W$: Maximum parse tree string length for VV codes. Range: $7 \le W \le 15$ [S1, unofficial].
*   $C$: Maximum code length for VV codes. Range: $7 \le C \le 13$ [S1, unofficial].
*   Bins are defined at granularity 0.01 for $0.01 \le q \le 0.49$ [S1, unofficial].

**Algorithm Steps:**
1.  **Read Input:** Read a bit of input [S1, unofficial].
2.  **Determine Probability:** The probability modeler determines which bin the bit should be placed into based on its probability $q$ [S1, unofficial].
3.  **Bin Assignment:** Assign the bit to the appropriate bin based on $q$ [S1, unofficial].
    *   If $q \ge 0.04$, the bit is assigned to a VV bin [S1, unofficial].
    *   If $0 < q \le 0.04$, the bit is assigned to a Golomb bin [S1, unofficial].
4.  **Encode:** Accumulate bits in the assigned bin [S1, unofficial]. When a bin accumulates a sufficient number of input bits, it outputs a codeword [S1, unofficial].
5.  **Output:** Output the codewords directly to the final stream without interleaving [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bin_coder_encode(input_bits, probability_model):
    """
    Encodes a stream of bits using the Hybrid Bin Coder.
    
    Args:
        input_bits: List of integers (0 or 1).
        probability_model: Function that takes bit index i and returns probability q of bit being 1.
        
    Returns:
        List of integers representing the compressed bitstream.
    """
    # Initialize bins: 18 VV bins for q in [0.04, 0.49], 4 Golomb bins for q in (0, 0.04]
    # Bins are defined at granularity 0.01 [S1, unofficial]
    vv_bins = {q: [] for q in [i * 0.01 for i in range(4, 50)]}
    golomb_bins = {q: [] for q in [i * 0.01 for i in range(1, 4)]}
    output_stream = []

    for i, bit in enumerate(input_bits):
        # 1. Read a bit of input
        # 2. The probability modeler determines which bin the bit should be placed into based on its probability
        q = probability_model(i)
        q_rounded = round(q * 100) / 100.0

        if q_rounded >= 0.04:
            buffer = vv_bins[q_rounded]
        else:
            buffer = golomb_bins[q_rounded]

        buffer.append(bit)
        # 3. When a bin accumulates a sufficient number of input bits, it outputs a codeword
        if len(buffer) >= 8: # Sufficient number threshold [G]
            if q_rounded >= 0.04:
                # VV encoding uses precomputed parse trees with W in [7, 15] and C in [7, 13] [S1, unofficial]
                # Exact encoding algorithm not specified in sources [G]
                codeword = []
            else:
                # Golomb encoding optimizes for expected run lengths in low-probability range [S1, unofficial]
                # Exact encoding algorithm not specified in sources [G]
                codeword = []
            output_stream.extend(codeword)
            buffer.clear()
    return output_stream
```

**Edge Cases and Pitfalls:**
*   **Precision at q ≈ 0.04:** At probabilities around 0.04, the inefficiency of merged VV codes exceeds 1% [S1, unofficial]. This necessitates the switch to Golomb coding for $0 < q \le 0.04$ to maintain efficiency below 1% [S1, unofficial].
*   **Skewed Distributions:** Skewed probability distributions cause experimental error in inefficiency measurements, particularly resulting in negative inefficiency for arithmetic coders due to insufficient measurement bits [S1, unofficial].
*   **Interleaving:** The hybrid bin scheme explicitly avoids interleaving to reduce overhead, which differs from other bin coder implementations [S1, unofficial].

## Subtopics

### [Bin Output Interleaving with Priority and Flushing](17602-bin-output-interleaving-with-priority-and-flushing.md)
A variant that addresses the handling of multiple bin outputs by interleaving them into a single stream using priority and flushing mechanisms, unlike the non-interleaving hybrid bin scheme.

## Operating characteristics
*   **Time Complexity:** Execution time is generally constant regardless of bit distribution, assuming incoming bits' probabilities are reasonably modeled [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Tested on a 1-GHz Intel Pentium III running Red Hat Linux. Execution time is an average over 5 runs [S1, unofficial]. The 25-bin hybrid coder improved best-case coding inefficiency from 0.27% to 0.23% at $x=1.1$ compared to the 22-bin version, with relatively unchanged execution time [S1, unofficial].
*   **Strengths:** Fast, simple mechanisms (Golomb and VV coding); consistent execution time across varying bit distributions; high performance for high-performance computing applications [S1, unofficial].
*   **Limitations:** Bin and code selection is manual in the described implementation; not suitable for sources with highly variable probability distributions that are not well-modeled by the fixed bins [S1, unofficial].
*   **When to Use:** High-performance computing applications where consistent execution time and high compression ratios are required for memoryless or near-memoryless sources [S1, unofficial].
*   **When Not to Use:** Sources with highly non-stationary probabilities that cannot be accurately modeled by the fixed bin probabilities; applications requiring dynamic adaptation to changing probability distributions without manual bin reconfiguration [S1, unofficial].

## Background
The Bin Coder was benchmarked against ELS-coder, Z-coder, and arithmetic coders [S1, unofficial]. The hybrid bin scheme was developed to address the inefficiency of VV codes at low probabilities by incorporating Golomb coding [S1, unofficial]. The 22-bin and 25-bin implementations were tested on nonstationary sources generated using the equation $P(i) = \frac{i^x}{2 \cdot 256^x}$ for $1 < x \le 10.1$ and $0 < i \le 256$ [S1, unofficial].

## Sources
[S1] Length-Limited Data Transformation and Compression, https://digital.library.unt.edu/ark:/67531/metadc874691/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)

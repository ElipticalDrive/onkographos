# Bin Coder

Also called: Hybrid Bin Coder Utilizing VV Codes, Hybrid Bin Scheme

## Overview
The Bin Coder is a zero-order entropy coding method that partitions a memoryless source into multiple sub-sources (bins) based on bit probability, encoding each with a specialized code optimized for that specific probability range [S1, unofficial]. It differs from its parent [Table-Lookup Encoding/Decoding](17548-table-lookup-encoding-decoding.md) by explicitly managing multiple parallel encoding streams and their synchronization, and differs from the State-Tree Code by dividing bits by probability rather than switching codes after parsing a binary string [S1, unofficial]. The "Hybrid" variant specifically eliminates output interleaving overhead by using VV codes for higher probabilities and Golomb codes for lower probabilities, outputting codewords directly [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of bits from a memoryless source [S1, unofficial]. The probability modeler determines which bin the bit should be placed into based on its probability [S1, unofficial].
*   **Output:** A single compressed bitstream [S1, unofficial]. In the hybrid variant, this is formed by outputting codewords directly without interleaving [S1, unofficial].

**Data Structures:**
The coder uses a fixed set of bins [S1, unofficial]. The primary implementation described is a 22-bin structure [S1, unofficial].
*   **Bin Structure:** Each bin is defined by:
    *   `Bin Number`: Integer identifier (1–22) [S1, unofficial].
    *   `Bin Type`: Either "VV" (Viterbi-Viterbi) or "Golomb" [S1, unofficial].
    *   `Code q`: The probability threshold or range associated with the bin [S1, unofficial].
    *   `W`: Maximum parse tree string length (for VV bins) [S1, unofficial].
    *   `C`: Maximum code length (for VV bins) [S1, unofficial].
*   **Layout:**
    *   Bins 1–18: VV codes [S1, unofficial].
    *   Bins 19–22: Golomb codes [S1, unofficial].
    *   VV codes are selected from a precomputed set generated via greedy merging with $7 \le W \le 15$ and $7 \le C \le 13$ [S1, unofficial].
    *   VV codes are defined for $0.01 \le q \le 0.49$ at a granularity of 0.01 [S1, unofficial].

**Algorithm Steps:**
1.  **Read Input:** Read the next bit from the source stream [S1, unofficial].
2.  **Probability Modeling:** Determine the probability $q$ of the current bit being a 1 [S1, unofficial].
3.  **Bin Selection:** Map $q$ to the appropriate bin [S1, unofficial].
    *   If $0.01 \le q \le 0.49$, select the corresponding VV bin [S1, unofficial].
    *   If $0 < q \le 0.04$, select a Golomb bin [S1, unofficial].
    *   [G] Bits with $q > 0.5$ are handled by symmetry (encoding $1-q$ and flipping the bit), as the bins collectively cover $0.5 \le p \le 1.0$ [S1, unofficial].
4.  **Encoding:**
    *   Accumulate bits in the selected bin [S1, unofficial].
    *   When the bin accumulates a sufficient number of input bits, it outputs a codeword [S1, unofficial].
    *   For VV bins: Output the precomputed VV codeword [S1, unofficial].
    *   For Golomb bins: Output the Golomb codeword [S1, unofficial].
5.  **Output:**
    *   In the Hybrid Bin Scheme: Output the codeword directly to the final stream [S1, unofficial].
    *   [G] Standard bin coders may interleave outputs from different bins into a single stream, but the hybrid variant avoids this to reduce overhead [S1, unofficial].

**Formulas:**
*   **Test Source Generation (Nonstationary):**
    $$ P(i) = \frac{i^x}{2 \cdot 256^x} $$
    Where $1 < x \le 10.1$ and $0 < i \le 256$ [S1, unofficial].
*   **Inefficiency:**
    Coding inefficiency is computed to evaluate performance, with a target of keeping it below 1% [S1, unofficial].

**Parameters:**
*   $q$: Probability of encountering a 1-bit [S1, unofficial].
*   $W$: Maximum parse tree string length for VV codes. Range: $7 \le W \le 15$ [S1, unofficial].
*   $C$: Maximum code length for VV codes. Range: $7 \le C \le 13$ [S1, unofficial].
*   Granularity: 0.01 for VV bins in the range $0.01 \le q \le 0.49$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Low Probability Inefficiency:** At $q \approx 0.04$, the inefficiency of merged VV codes exceeds 1% [S1, unofficial]. This necessitates switching to Golomb coding for $0 < q \le 0.04$ [S1, unofficial].
*   **Measurement Error:** Skewed probability distributions can cause experimental error in inefficiency measurements, particularly resulting in negative inefficiency for arithmetic coders due to insufficient measurement bits [S1, unofficial].
*   **Interleaving Overhead:** If interleaving is used (non-hybrid), it incurs overhead that reduces coding efficiency compared to non-interleaved approaches [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bin_coder_encode(bit_stream, probability_modeler):
    # Precomputed lookup tables for VV codes (q in 0.01..0.49 step 0.01)
    # and Golomb codes (q in 0.01..0.04 step 0.01)
    vv_lookup = {q: get_vv_codeword(q) for q in [i/100 for i in range(1, 50)]}
    golomb_lookup = {q: get_golomb_codeword(q) for q in [i/100 for i in range(1, 5)]}

    output_stream = []
    bin_accumulators = {i: [] for i in range(22)} # 22 bins total
    ACCUMULATION_THRESHOLD = 8 # Implementation-defined [G]

    for bit in bit_stream:
        q = probability_modeler.get_probability(bit) # Probability of 1-bit [S1, unofficial]

        # Map q to bin index based on granularity 0.01
        if 0.01 <= q <= 0.49:
            bin_idx = int((q - 0.01) * 100) # Indices 0-17 (Bins 1-18)
        elif 0 < q <= 0.04:
            bin_idx = 18 + int((q - 0.01) * 100) # Indices 18-21 (Bins 19-22)
        else:
            # Bins collectively cover 0.5 <= p <= 1.0 [S1, unofficial]
            # [G] Handle q > 0.5 by symmetry (encode 1-q, flip bit)
            q_sym = 1.0 - q
            if 0.01 <= q_sym <= 0.49:
                bin_idx = int((q_sym - 0.01) * 100)
                bit = 1 - bit
            elif 0 < q_sym <= 0.04:
                bin_idx = 18 + int((q_sym - 0.01) * 100)
                bit = 1 - bit
            else:
                continue

        bin_accumulators[bin_idx].append(bit)

        # When a bin accumulates a sufficient number of input bits, it outputs a codeword [S1, unofficial]
        if len(bin_accumulators[bin_idx]) >= ACCUMULATION_THRESHOLD:
            accumulated_bits = bin_accumulators[bin_idx]
            bin_accumulators[bin_idx] = []
            codeword = encode_accumulated_bits(accumulated_bits, bin_idx)
            output_stream.append(codeword)

    # Flush remaining bits in all bins
    for bin_idx, bits in bin_accumulators.items():
        if bits:
            codeword = encode_accumulated_bits(bits, bin_idx)
            output_stream.append(codeword)

    return ''.join(output_stream)

def encode_accumulated_bits(bits, bin_idx):
    # Bins 0-17 use VV codes (7 <= W <= 15, 7 <= C <= 13) [S1, unofficial]
    # Bins 18-21 use Golomb codes [S1, unofficial]
    if bin_idx < 18:
        return lookup_vv_code(bits)
    else:
        return compute_golomb_code(bits)

def get_vv_codeword(q):
    # [G] Returns precomputed VV codeword for probability q
    pass

def get_golomb_codeword(q):
    # [G] Returns precomputed Golomb codeword for probability q
    pass

def lookup_vv_code(bits):
    # [G] Maps accumulated bits to a VV codeword using the parse tree
    pass

def compute_golomb_code(bits):
    # [G] Encodes accumulated bits using Golomb coding optimized for run lengths
    pass
```

## Subtopics

### [Bin Output Interleaving with Priority and Flushing](17602-bin-output-interleaving-with-priority-and-flushing.md)
Interleaves outputs from multiple parallel bin coders into a single deterministic bitstream using strict priority ordering. Appropriate for streaming live data or desktop PC compression, but incurs overhead that reduces efficiency compared to non-interleaved approaches.

## Operating characteristics
*   **Time Complexity:** Execution time is generally constant regardless of bit distribution, assuming incoming bits' probabilities are reasonably modeled [S1, unofficial].
*   **Memory Complexity:** Depends on the size of the precomputed VV code tables and Golomb parameters [S1, unofficial]. The 22-bin structure is fixed [S1, unofficial].
*   **Performance:**
    *   Tested on a 1-GHz Intel Pentium III running Red Hat Linux [S1, unofficial].
    *   The 25-bin hybrid coder improved best-case coding inefficiency from 0.27% to 0.23% at $x=1.1$ compared to the 22-bin version, with relatively unchanged execution time [S1, unofficial].
    *   Performance rivals state-of-the-art coders (ELS, Z, Arithmetic) in terms of the trade-off between execution time and inefficiency [S1, unofficial].
*   **Strengths:**
    *   Fast, simple mechanisms (Golomb and VV coding) [S1, unofficial].
    *   Consistent execution time across varying bit distributions [S1, unofficial].
    *   Low overhead in the hybrid variant due to lack of interleaving [S1, unofficial].
*   **Limitations:**
    *   Bin and code selection is currently manual, requiring visual inspection of inefficiency curves [S1, unofficial].
    *   Interleaving variants (if used) reduce efficiency [S1, unofficial].
*   **Usage:** Proposed for high-performance computing applications [S1, unofficial].

## Background
*   **Origin:** The Bin Coder, specifically the Hybrid Bin Scheme utilizing VV codes, was proposed in a thesis/report from Lawrence Livermore National Laboratory (LLNL) [S1, unofficial].
*   **Development:** The work involved creating VV codes via greedy merging and comparing them against State-Tree Code (STC), Boliek et al.'s hardware bin coder, and Kiely and Klimesh's adaptable binary coder [S1, unofficial].
*   **History:** The 25-bin coder specifications were lost in a disk crash on an LLNL workstation, highlighting the manual nature of the code selection process at the time [S1, unofficial].
*   **Context:** It is positioned as an alternative to arithmetic coding and other entropy coders like ELS and Z-coders, aiming for high performance in HPC environments [S1, unofficial].

## Sources
[S1] Length-Limited Data Transformation and Compression, https://digital.library.unt.edu/ark:/67531/metadc874691/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)

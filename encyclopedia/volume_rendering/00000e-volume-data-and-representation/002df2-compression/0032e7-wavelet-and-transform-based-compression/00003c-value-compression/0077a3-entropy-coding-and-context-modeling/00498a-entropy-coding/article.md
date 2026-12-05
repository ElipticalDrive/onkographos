# Entropy Coding
Also called: Learned-distribution entropy coding, Lossless Coding, PNG image coding

## Overview
Entropy coding maps a sequence of input symbols to a binary string such that the expected length is minimized by assigning shorter codewords to more probable symbols [G]. In volume rendering and neural representations, this method follows transform and quantization steps, applying a 3D zigzag scan and differential coding to maximize zero-runs before final Huffman encoding [S1].

## How it works
**Inputs:** Quantized transform coefficients (e.g., DCT coefficients) derived from volume data [S1].
**Outputs:** Compressed binary bitstream [S1].

**Data Structures:**
1.  **Coefficient Array:** Quantized coefficients organized in 3D blocks [S1].
2.  **Symbol Stream:** Ordered sequence of symbols to be encoded, consisting of DC differences and AC run-length pairs [S1].

**Steps:**
1.  **Scanning:** Arrange the quantized coefficients in a "3D zigzag" order [S1]. This ordering groups similar frequencies together, increasing the likelihood of long runs of zeros [S1].
2.  **DC Coefficient Encoding:** Encode the first DC coefficient directly. For subsequent DC coefficients, apply Differential Pulse Code Modulation (DPCM) [S1]. Encode the difference between the current DC coefficient and the previous DC coefficient:
    $$ \Delta DC_i = DC_i - DC_{i-1} $$
    where $DC_i$ is the current DC coefficient and $DC_{i-1}$ is the previous one [S1].
3.  **AC Coefficient Encoding:** Apply Run-Length Coding (RLC) to the AC coefficients [S1]. Group consecutive zeros into runs and insert explicit length coding for zero runs [S1]. The output is a sequence of $(run\_length, non\_zero\_value)$ pairs [S1].
4.  **Huffman Coding:** Apply Huffman coding to the combined DPCM-coded DC symbols and RLC-coded AC symbols [S1]. Assign variable-length codewords based on the frequency of occurrence of the symbols in the stream [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def entropy_encode(coefficients):
    # Step 1: 3D Zigzag Scan (standard permutation) [G]
    ordered_coeffs = apply_3d_zigzag(coefficients)
    
    dc_vals = [b[0] for b in ordered_coeffs]
    ac_vals = [v for b in ordered_coeffs for v in b[1:]]
    
    # Step 2: DPCM for DC coefficients [S1]
    dc_syms = [dc_vals[0]] if dc_vals else []
    for i in range(1, len(dc_vals)):
        dc_syms.append(dc_vals[i] - dc_vals[i-1])
        
    # Step 3: RLC for AC coefficients [S1]
    ac_syms = []
    run = 0
    for v in ac_vals:
        if v == 0:
            run += 1
        else:
            if run > 0:
                ac_syms.append(('RUN', run))
                run = 0
            ac_syms.append(('VAL', v))
    if run > 0:
        ac_syms.append(('RUN', run))
        
    # Step 4: Huffman Coding [S1]
    all_syms = dc_syms + ac_syms
    freq = {}
    for s in all_syms:
        freq[s] = freq.get(s, 0) + 1
        
    # Standard Huffman tree construction and code assignment [G]
    codes = build_huffman_codes(freq)
    return "".join(codes[s] for s in all_syms)

def apply_3d_zigzag(arr):
    # Standard 3D zigzag permutation [G]
    return sorted(arr, key=lambda x: x)

def build_huffman_codes(freq):
    # Standard Huffman tree construction and code assignment [G]
    queue = sorted(freq.items(), key=lambda x: x[1])
    codes = {}
    while len(queue) > 1:
        left = queue.pop(0)
        right = queue.pop(0)
        merged = ('+', left[0] + right[0], left[1] + right[1])
        queue.append(merged)
        queue.sort(key=lambda x: x[1])
    def traverse(node, prefix):
        if isinstance(node, tuple) and len(node) == 3:
            traverse(node[1][0], prefix + '0')
            traverse(node[1][1], prefix + '1')
        else:
            codes[node[0]] = prefix
    traverse(queue[0], '')
    return codes
```

**Parameters:**
*   **Quantization Scale:** Adjusted to control bitrate [S1].
*   **Huffman Table:** Built from symbol frequencies [G].

**Edge Cases:**
*   **First DC Coefficient:** Encoded directly, not as a difference [S1].
*   **Trailing Zeros:** RLC must handle runs of zeros at the end of the AC sequence [S1].

## Operating characteristics
*   **Compression Ratio:** Achieves three orders of magnitude compression rate compared to per-frame-based neural representations [S1].
*   **Bitrate Control:** Enables variable bitrates by adjusting the quantization scaling factor $S_q$ [S1].
*   **Performance:** PNG shows only a slight disadvantage compared to learned-distribution entropy coding; the theoretical advantage of learned coding is limited by the gap between learned and actual distributions, resulting in marginal compression gains [S2].
*   **Limitations:** Quality drops noticeably with low bit-width quantization (e.g., 6-bit), though 8-bit is preferred for optimal quality [S2].

## Background
*   **Origin:** The specific application of 3D zigzag scanning, DPCM for DC, and RLC for AC followed by Huffman coding is described in the context of Neural Residual Radiance Fields (ReRF) for streamably free-viewpoint videos [S1].
*   **Development:** The method builds on traditional video/image compression techniques (DCT, DPCM, RLC, Huffman) adapted for 3D neural representations [S1].
*   **Usage:** Used in ReRF-based codecs for dynamic radiance fields [S1].

## Sources
[S1] Neural Residual Radiance Fields for Streamably Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52729.2023.00016, fetched 2026-10-26
[S2] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29

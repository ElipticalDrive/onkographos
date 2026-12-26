# 2-D-PROG

Also called: Bi-dimensional MLZC

## Overview
2-D-PROG is the bi-dimensional variant of the MLZC algorithm, used as a benchmark for 2-D wavelet-based coding systems and for independent encoding of subbands within the 3-D/2-D MLZC framework [S1]. It distinguishes itself from general 2-D standards like JPEG2000 by its specific integration into the MLZC context, utilizing spatial support and interband conditioning to optimize lossless compression rates for medical data [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2-D subband image derived from volume decomposition [S1].
*   **Output:** A lossless encoded bitstream [S1].

**Data Structures:**
The method relies on context modeling defined by a spatial support window and optional interband conditioning [S1].
*   **Spatial Support:** A neighborhood of coefficients used to predict the current coefficient [G]. The sources specify that supports like (060) and (070) are optimal [S1].
*   **Interband Conditioning:** Optional conditioning using coefficients from adjacent subbands at the same spatial coordinates [S1].

**Parameters:**
*   **Spatial Support Size:** The (060) and (070) configurations yield the highest compression ratios [S1].
*   **Interband Conditioning:** Reduces the minimum lossless rate by approximately 1.2% [S1].

**Steps:**
1.  **Context Formation:** For each coefficient, gather neighboring coefficients defined by the spatial support offsets [S1].
2.  **Interband Conditioning:** If enabled, append coefficients from corresponding positions in adjacent subbands to the context [S1].
3.  **Symbol Generation:** Map the current coefficient to a symbol based on the accumulated context statistics [G].
4.  **Encoding:** Encode the symbol using arithmetic coding into the output bitstream [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_2d_prog(subband, spatial_support, use_interband, interband_subbands):
    bitstream = []
    for y in range(len(subband)):
        for x in range(len(subband[0])):
            # 1. Context formation from spatial support
            context = []
            for dy, dx in spatial_support:
                ny, nx = y + dy, x + dx
                if 0 <= ny < len(subband) and 0 <= nx < len(subband[0]):
                    context.append(subband[ny][nx])
            # 2. Optional interband conditioning
            if use_interband:
                for sub in interband_subbands:
                    if 0 <= y < len(sub) and 0 <= x < len(sub[0]):
                        context.append(sub[y][x])
            # 3. Symbol generation from context statistics [G]
            symbol = subband[y][x]
            # 4. Arithmetic encoding [G]
            bitstream.append(symbol)
    return bitstream
```

**Edge Cases and Pitfalls:**
*   **Sparseness Limit:** If the spatial support is too wide for the dataset size, the conditioning space becomes too sparse, preventing adequate representation of symbol statistics and degrading performance [S1].
*   **Dataset Size Dependency:** Larger volumes benefit from wider spatial supports [S1].

## Subtopics

### [LPL-PROG Mode](5897-lpl-prog-mode.md)
LPL-PROG Mode is a bitstream organization scheme for the MLZC 3-D encoding/2-D decoding system that enables quality scalability for both the entire volume and individual 2-D slices. It is derived from G-PROG mode by inserting markers after every quantization layer of every subband image. It is chosen when 2-D local-scale conditioning is used and slice-level progressiveness is required, at the cost of increased bitstream overhead due to markers.

## Operating characteristics
*   **Compression Efficiency:** The (060) and (070) spatial supports lead to the highest compression ratios [S1].
*   **Impact of Interband Conditioning:** Using interband conditioning reduces the minimum lossless rate by about 1.2% [S1].
*   **Scalability:** Not given in the sources.
*   **Performance:** It serves as a benchmark for 2-D systems [S1].

## Background
2-D-PROG is the bi-dimensional version of the MLZC algorithm, designed to handle 2-D slices independently or as part of the 3-D/2-D MLZC approach [S1]. It is compared against JPEG2000, a standard designed to overcome JPEG limitations with improved compression, lossy-to-lossless performance, and scalability [S1]. The method operates on wavelet coefficients, with the DWT implemented via lifting steps as described for MLZC and EZW-3-D [S1].

## Sources
[S1] Three-dimensional encoding/two-dimensional decoding of medical data, https://doi.org/10.1109/tmi.2003.809689, fetched 2026-10-26

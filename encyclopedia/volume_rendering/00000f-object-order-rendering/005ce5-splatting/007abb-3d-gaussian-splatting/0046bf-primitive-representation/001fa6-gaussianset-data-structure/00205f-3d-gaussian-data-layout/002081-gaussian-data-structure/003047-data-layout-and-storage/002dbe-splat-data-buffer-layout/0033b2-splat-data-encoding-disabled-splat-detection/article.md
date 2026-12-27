# Splat Data Encoding & Disabled Splat Detection

Also called: Disabled Splat Detection, Splat Data Encoding

## Overview
This method defines the binary encoding layout for 3D Gaussian splats and provides the logic to detect disabled splats during spatial queries and sorting [S1, unofficial]. It solves the problem of filtering out inactive or merged Gaussians by embedding the status directly into the data payload's bit pattern [S1, unofficial]. This builds on [Splat Data Buffer Layout](5568-splat-data-buffer-layout.md) [S1, unofficial].

## How it works
**Inputs:** Splat data stored in two `Uint32Array` buffers [S1, unofficial].
**Outputs:** A boolean indicating if a splat is disabled; modified coordinates (`NaN`) if disabled [S1, unofficial].

**Data Structure:**
Each splat occupies 8 words (32 bytes), split across two arrays [S1, unofficial]:
- `splatA`: Words 0–3 (16 bytes).
- `splatB`: Words 4–7 (16 bytes).
- For splat index $i$, the starting index in `splatB` is $i4 = i \times 4$ [S1, unofficial].

**Numbered Steps:**
1. For each splat index $i$, calculate $i4 = i \times 4$ [S1, unofficial].
2. Read `word1 = splatB[i4 + 1]` and `word2 = splatB[i4 + 2]` [S1, unofficial].
3. Check if the upper 16 bits of `word1` equal `0xfc00` and `word2` equals `0xfc00fc00` [S1, unofficial].
4. If the condition is true, the splat is disabled [S1, unofficial].
5. When extracting center coordinates $(x, y, z)$ for sorting or spatial queries, set $x = \text{NaN}$, $y = \text{NaN}$, $z = \text{NaN}$ if the splat is disabled [S1, unofficial].
6. If the splat is enabled, extract coordinates normally from the encoding [G].
7. Pass these coordinates to the sorting/spatial query function [G]. Standard NaN-aware sorting or spatial partitioning will exclude these entries [G].

**Formulas:**
- Index offset: $i4 = i \times 4$ [S1, unofficial].
- Disabled check: $(\text{splatB}[i4 + 1] \gg 16) == \text{0xfc00} \land \text{splatB}[i4 + 2] == \text{0xfc00fc00}$ [S1, unofficial].

**Parameters:**
- `SPLAT_BLOCKS_DISABLED`: A constant used to configure the renderer's block handling mode. Its exact numeric value is not provided in the sources [S1, unofficial].

**Pitfalls:**
- Disabled splats must be explicitly detected via their specific bit pattern; otherwise, they will be processed as valid splats, causing rendering artifacts or incorrect sorting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_splat_disabled(splatB, i):
    i4 = i * 4
    word1 = splatB[i4 + 1]
    word2 = splatB[i4 + 2]
    return (word1 >> 16) == 0xfc00 and word2 == 0xfc00fc00

def extract_center_with_disabled_check(splatA, splatB, i):
    if is_splat_disabled(splatB, i):
        return (float('nan'), float('nan'), float('nan'))
    # Not given in the sources.
    x = decode_float(splatA[i * 4 + 0])
    y = decode_float(splatA[i * 4 + 1])
    z = decode_float(splatA[i * 4 + 2])
    return (x, y, z)

def decode_float(word):
    import struct
    return struct.unpack('f', struct.pack('I', word))[0]
```

## Subtopics

### [GpuEdgeCost](7361-gpuedgecost.md)
`GpuEdgeCost` is a WebGPU compute shader that evaluates the L2 field-error cost for merging pairs of 3D Gaussians, mirroring the logic of the CPU `computeEdgeCost` function.

## Operating characteristics
Not given in the sources.

## Background
This method originates from the `Gaussian-Splat-Lite` renderer [S1, unofficial].

## Sources
[S1] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)

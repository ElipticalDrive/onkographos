# Deflate Compression
Also called: DEFLATE, Deutsch 1996, TraceBlockCodec.deflate

## Overview
Deflate Compression is a widely used general-purpose lossless compression algorithm that compresses input bytes using a specified level [S1, unofficial][S2]. It builds on [Compression](4-compression.md) and [LZ-based Dictionary Compression](12179-lz-based-dictionary-compression.md), and is distinguished from sibling methods such as [LZV Algorithm](8069-lzv-algorithm.md) and [3D-VOI-LtoA](12632-3d-voi-ltoa.md) by its generic nature, though it achieves significantly better compression on scientific data when paired with a byte-shuffling pre-conditioner [S2].

## How it works
**Inputs and outputs:**
- Input: A stream of bytes representing raw binary data (e.g., a volume dataset) [S2].
- Output: A compressed byte stream [S2].

**Data structures:**
Not given in the sources.

**Parameters:**
- `level`: An integer from 1 (fastest) to 9 (best compression) [S2].

**Steps:**
1. (Optional) Apply the shuffling pre-conditioner to reorder the byte stream so identical bytes from neighboring floating-point values become contiguous [S2].
2. Initialize the DEFLATE compressor with the specified `level` [G].
3. Feed the input bytes into the compressor [G].
4. Retrieve the compressed output stream [G].

**Pseudocode (Shuffling Pre-conditioner):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shuffle_fp_bytes(data: list[float]) -> bytes:
    num_elements = len(data)
    shuffled = bytearray(num_elements * 8)
    for i in range(num_elements):
        raw = data[i].to_bytes(8, byteorder='little')
        for b in range(8):
            shuffled[b * num_elements + i] = raw[b]
    return bytes(shuffled)
```

**Formulas:**
- Compression throughput: $\theta_c = s(f)/t_c$ [S2]
- Decompression throughput: $\theta_d = s(f)/t_d$ [S2]
- Relative compressed file size: $\Sigma$ [S2]
- Compression ratio: $r$ [S2]
Where $s(f)$ is the original storage space (e.g., 1 GB for a $512^3$ double array), $t_c$ is CPU time for compression, and $t_d$ is CPU time for decompression [S2].

**Edge cases and pitfalls:**
- Without shuffling, compression is minimal for floating-point data (e.g., $\Sigma = 96.3\%$ on HIT dataset) [S2].
- High compression levels (9) significantly reduce throughput compared to level 1 [S2].

## Subtopics

### Shuffling pre-conditioner for DEFLATE
A pre-processing step that decomposes floating-point array elements into mantissa and exponent components and reorders the byte stream to group identical bytes into contiguous chunks [S2]. It sets itself apart from sibling compressors by explicitly exploiting the spatial locality of scientific datasets to produce continuous subsequences of identical entries, functioning similarly to quantization [S2]. Choose it when applying DEFLATE to scientific floating-point data to achieve high compression ratios, as standard DEFLATE alone yields minimal reduction [S2]. On the HIT dataset (x-velocity, $512^3$ double array, 1 GB original), shuffling + DEFLATE level 9 yields $\Sigma = 81.2\%$, $r = 1.231$, $\theta_c = 12.7$ MB/s, $\theta_d = 290.2$ MB/s [S2].

## Operating characteristics
**Time and memory complexity:**
Not given in the sources.

**Measured performance:**
On the HIT dataset (1 GB, $512^3$ double array) [S2]:
- DEFLATE level 1: $\Sigma = 96.3\%$, $r = 1.038$, $\theta_c = 23.2$ MB/s, $\theta_d = 144.1$ MB/s [S2].
- DEFLATE level 9: $\Sigma = 95.6\%$, $r = 1.046$, $\theta_c = 16.9$ MB/s, $\theta_d = 153.0$ MB/s [S2].
- Shuffling + DEFLATE level 9: $\Sigma = 81.2\%$, $r = 1.231$, $\theta_c = 12.7$ MB/s, $\theta_d = 290.2$ MB/s [S2].

**Scaling:**
Not given in the sources.

**Strengths and limitations:**
- Strengths: Shuffling enables DEFLATE to achieve the best file size reduction among tested lossless methods for scientific data ($\Sigma = 81.2\%$) [S2]. High decompression throughput is possible with shuffling [S2].
- Limitations: Without shuffling, compression is minimal for floating-point data [S2]. High compression levels reduce throughput [S2]. Less efficient than specialized scientific compressors like Szip in some metrics (e.g., Szip has higher compression throughput) [S2].

**When to use it and when not:**
- Use when a general-purpose lossless baseline is needed, especially if shuffling is applied to scientific floating-point data [S2].
- Avoid for scientific data if high compression ratios are required without applying the shuffling pre-conditioner [S2].

## Background
Deflate was introduced by Deutsch in 1996 [S2]. It is widely used for general purposes [S2]. In volume rendering and scientific computing, it has been applied as an HDF5 filter (HDF5 version 1.10.0-patch1) in evaluation suites like WaveRange [S2].

## Sources
[S1] https://github.com/rubensrudio/SeismicDataCompressor, fetched 2026-10-28 (unofficial)
[S2] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29

# LZ-based Dictionary Compression

Also called: Dictionary-based compression, LZ family

## Overview
LZ-based dictionary compression is a family of lossless algorithms that encode input data by replacing repeated occurrences of strings with references to a dictionary entry [S1]. It reduces volumetric data size by exploiting spatial coherence, though it cannot directly leverage temporal coherence between time steps without an applied prediction model [S1]. Unlike sibling methods such as [Sparse structures](5-sparse-structures.md) or [Wavelet and Transform-based Compression](6879-wavelet-and-transform-based-compression.md), LZ methods rely exclusively on dynamic pattern matching within a sliding window or fixed-capacity dictionary [G].

## Shared principles
All methods in this family build on the shared compression principles of [Compression](4-compression.md).

## Subtopics

### [LZV Algorithm](8069-lzv-algorithm.md)
The LZW (Lempel-Ziv-Welch) algorithm, also referred to as LZV in some literature, is a dictionary-based lossless compression method that identifies repetitive sequences in input data by mapping them to single indices from a dynamically built dictionary. It is particularly effective for volume data and differential data, offering faster compression and decompression speeds compared to Huffman coding. Unlike sibling methods such as [3D-VOI-LtoA](12632-3d-voi-ltoa.md) or the [Vendored Blosc+LZ4 Compression Pipeline](17429-vendored-blosc-lz4-compression-pipeline.md), LZW relies exclusively on dynamic pattern matching within a fixed-capacity dictionary rather than spatial partitioning or hybrid pipeline stages.

### [Deflate Compression](11744-deflate-compression.md)
Deflate Compression is a general-purpose lossless compression algorithm that compresses input bytes using a combination of LZ77 sliding window matching and Huffman coding. In volume rendering and scientific data pipelines, it serves as a baseline lossless compressor for floating-point arrays. It builds on [LZ-based Dictionary Compression](12179-lz-based-dictionary-compression.md) and is distinguished from sibling methods such as [LZV Algorithm](8069-lzv-algorithm.md) and [3D-VOI-LtoA](12632-3d-voi-ltoa.md) by its generic nature, though it achieves significantly better compression on scientific data when paired with a byte-shuffling pre-conditioner.

### [3D-VOI-LtoA](12632-3d-voi-ltoa.md)
3D-VOI-LtoA is a two-phase lossless compression technique for 3D medical images that separates foreground data from zero-intensity background using a Selective Bounding Volume (SBV) method, then encodes the resulting Volume of Interest (VOI) using a hybrid Lempel-Ziv-Welch (LZW) and Arithmetic Coding pipeline. It distinguishes itself from sibling methods like [LZV Algorithm](8069-lzv-algorithm.md) by explicitly excluding large regions of empty background voxels before dictionary-based compression, thereby reducing the data volume processed by the encoder and achieving higher compression ratios on sparse medical datasets.

### [Vendored Blosc+LZ4 Compression Pipeline](17429-vendored-blosc-lz4-compression-pipeline.md)
This method provides a stripped-down, vendored compression and decompression pipeline for sparse volume data structures in OpenVDB and NanoVDB, using only the LZ4 compressor and non-threaded Blosc context methods. It eliminates the external Blosc dependency by embedding a minimal implementation directly into the library, ensuring that Blosc becomes a mandatory, built-in component rather than an optional external link.

### LZO1X-999 Compression
- **Definition:** Use of the LZO1X-999 variant from the LZO real-time compression library. It uses the same Lempel-Ziv dictionary coder as gzip but is optimized for fast decompression rather than maximum compression ratio [S1].
- **Parameter:** Algorithm variant: LZO1X-999. It is the slowest compressor (up to 8 times slower than default) but does not influence decompression speed [S1].
- **Comparison:** Unlike gzip or bzip2, which are optimized for maximum compression ratio but are too slow to decompress faster than reading uncompressed data, LZO is optimized for decompression speed [S1].

### Probe Index Swizzling for GPU Batching
- **Definition:** A GPU optimization technique that reorders probe indices to maintain spatial coherence within batches, enabling efficient dictionary compression by allowing nearby probes to share depth blocks despite batch processing [S2, unofficial].
- **Step:** Define block size as 100 and block count as 500, resulting in a group size of 50,000 (100 * 500) [S2, unofficial]. Calculate the group index for a flat index by integer division by group size, and determine the group head and tail [S2, unofficial]. If the group tail exceeds the total probe count, return the flat index unchanged [S2, unofficial]. Calculate the offset within the group, apply a swizzle transformation using modular arithmetic, and return the swizzled index [S2, unofficial].
- **Code:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def swizzle_probe_index(flat_index: int, probe_count: int) -> int:
    block_size = 100
    block_count = 500
    group_size = block_size * block_count
    
    group_index = flat_index // group_size
    group_head = group_index * group_size
    group_tail = group_head + group_size
    
    if group_tail >= probe_count:
        return flat_index
    
    offset = flat_index - group_head
    offset = ((block_size * offset) % group_size) + offset // block_count
    return group_head + offset
```
- **Pitfall:** Standard batching causes issues because the compressor requires spatially coherent blocks for matching, but batching distant probes prevents neighbor block sharing [S2, unofficial].

### LZMA Compression
- **Definition:** A general-purpose compression tool applying the LZMA algorithm, used as a baseline despite not being optimized for scientific data [S3].
- **Number:** On the HIT dataset (1 GB, 512^3 double array), 7-Zip yields Σ = 87.4%, r = 1.144, θ_c = 1.6 MB/s, θ_d = 17.0 MB/s [S3]. It is less efficient by all metrics compared to DEFLATE, Szip, and WaveRange [S3].
- **Usage:** Used as a standalone application (version 16.02) rather than an HDF5 filter in the evaluation suite [S3].

## Background
LZ-based compression originates from the work of Abraham Lempel and Jacob Ziv in the 1970s and 1980s, with LZW being popularized by Welch [G]. In volume rendering, these methods are applied to compress time-varying volume data and convection datasets where spatial coherence is high [S1]. The LZO library was introduced as an alternative to gzip and bzip2 to address the need for fast decompression speeds in real-time rendering scenarios [S1].

## Sources
[S1] A GPU-Supported Lossless Compression Scheme for Rendering Time-Varying Volume Data, https://doi.org/10.2312/vg/vg10/109-116, fetched 2026-10-26
[S2] Engine Work: DDGI Light Probe Depth Data Compression | Handmade Network, https://handmade.network/p/75/monter/blog/p/7421-engine_work__ddgi_light_probe_depth_data_compression, fetched 2026-10-28 (unofficial)
[S3] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29

# ZFP Block-Based Compression

Also called: Expert Mode, ZFP

## Overview
ZFP is a high-throughput floating-point compression algorithm that encodes 3D blocks of $4 \times 4 \times 4$ values using a transform-based approach with flexible rate-distortion constraints [S1, S3]. It supports three distinct compression modes (fixed-rate, fixed-precision, and fixed-accuracy) that allow users to trade off between bitstream size, relative error, and absolute error tolerance [S2, S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D array of floating-point values (typically `float` or `double`) [S1, S2].
*   **Output:** A compressed bitstream [S2].

**Data Structures:**
The algorithm operates on blocks of $4^d$ values, where $d=3$ for 3D volumes [S1, S2, S3]. Each block is processed independently [S1, S2].

**Parameters:**
The compression is governed by four integer parameters in "Expert Mode" [S2]:
1.  `minbits`: Minimum number of bits per block. Default is 1. If set equal to `maxbits`, it enforces fixed-rate compression [S2].
2.  `maxbits`: Maximum number of bits per block. Sets the upper bound on compressed size [S2].
3.  `maxprec`: Maximum number of bit planes encoded per coefficient. Controls relative error [S2].
4.  `minexp`: Smallest absolute bit plane number encoded. Controls absolute error [S2].

**Steps:**
1.  **Block Partitioning:** Partition the input volume into non-overlapping blocks of $4 \times 4 \times 4$ values [S1, S3].
2.  **Normalization:** For each block, identify the largest exponent $e$ among the floating-point values in the block [S1]. Factor out this exponent to convert the block values into a common fixed-point format [S1].
3.  **Fixed-Point Conversion:** Convert the normalized values to a two's complement fixed-point format [G].
4.  **Transform:** Apply a spatial decorrelation transform to the block [S1]. This is a tensor product transformation applied along each axis [S1]. Supported transforms include the Discrete Wavelet Transform (DWT) and Discrete Cosine Transform (DCT) [S1]. This results in a set of transform coefficients [S1].
5.  **Bit Plane Encoding:** Encode the transform coefficients bit by bit, starting from the most significant bit plane [S1].
6.  **Constraint Checking:** During encoding, check the four constraints (`minbits`, `maxbits`, `maxprec`, `minexp`) [S2].
    *   Encoding terminates immediately if any constraint is violated, truncating the bitstream [S2].
    *   Exception: `minbits` is satisfied at the end of encoding by padding zeros if the stream is shorter than `minbits` [S2].
7.  **Output:** Write the truncated bitstream to the output buffer [S2].

**Formulas:**
*   **Fixed-Rate Constraint:** To ensure the compressed stream is not larger than the uncompressed one:
    $$ \text{maxbits} = 4^d \times \text{CHAR\_BIT} \times \text{sizeof(Type)} $$
    where `Type` is `float` or `double` [S2].
*   **Rate Calculation:** In fixed-rate mode, the rate in bits per value is:
    $$ \text{rate} = \frac{\text{maxbits}}{4^d} $$
    [S2].
*   **Bit Planes Encoded:** If the most significant coefficient bit has place value $2^e$, the number of bit planes encoded is:
    $$ \text{planes} = e - \text{minexp} + 1 $$
    [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_exponent(val):
    """Extract the exponent from a floating-point number."""
    return math.frexp(val)[1]

def float_to_fixed_point(val, bits=32):
    """Convert a normalized float to a two's complement fixed-point integer."""
    # Standard fixed-point scaling [G]
    return round(val * (1 << (bits - 1)))

def zfp_compress_block(values_4x4x4, minbits, maxbits, maxprec, minexp, transform_func):
    """
    Compress a single 4x4x4 block of floating-point values.
    
    Args:
        values_4x4x4: List of 64 float values.
        minbits: Minimum bits for the block.
        maxbits: Maximum bits for the block.
        maxprec: Max bit planes per coefficient.
        minexp: Min absolute bit plane number.
        transform_func: Function applying the tensor product transform [S1].
        
    Returns:
        List of bits (0 or 1) representing the compressed block.
    """
    # Step 1: Find max exponent in the block
    max_exp = -float('inf')
    for val in values_4x4x4:
        exp = get_exponent(val)
        if exp > max_exp:
            max_exp = exp

    # Step 2: Normalize to common fixed-point format
    fixed_point_values = []
    for val in values_4x4x4:
        normalized = val / (2 ** max_exp)
        int_val = float_to_fixed_point(normalized)
        fixed_point_values.append(int_val)

    # Step 3: Transform
    coefficients = transform_func(fixed_point_values)

    # Step 4: Determine bit planes to encode
    num_planes = max(0, max_exp - minexp + 1)
    if num_planes > maxprec:
        num_planes = maxprec

    bits = []
    current_bits_count = 0

    # Step 5: Encode bit planes
    for plane in range(max_exp, max_exp - num_planes, -1):
        for coeff in coefficients:
            # Python's >> does not accept negative shifts; handle explicitly
            if plane >= 0:
                bit = (coeff >> plane) & 1
            else:
                bit = (coeff << -plane) & 1
            bits.append(bit)
            current_bits_count += 1

            # Check maxbits constraint
            if current_bits_count > maxbits:
                return bits

    # Step 6: Handle minbits constraint
    while len(bits) < minbits:
        bits.append(0)

    return bits
```

**Edge Cases and Pitfalls:**
*   **Error Magnification:** The inverse transform may magnify error [S2]. To achieve a specific accuracy in decompressed values, `minexp` must be conservatively lowered [S2].
*   **Cache Efficiency:** Decompression is only efficient when using caches [S1]. Incoherent memory access patterns (e.g., Monte Carlo rendering) require complex synchronization strategies like ray wavefronts and sorting, which can negate performance benefits [S1].
*   **Constraint Violation:** Encoding stops at the first violated constraint (except `minbits`), so the resulting bitstream length varies unless `minbits == maxbits` [S2].

## Operating characteristics
*   **Throughput:** Achieves up to 2 GB/s throughput for compression and decompression [S3].
*   **Speed:** Compresses and decompresses data 6 to 170 times faster than other compressors like fpzip and ISABELA [S3].
*   **Quality:** Offers excellent rate-distortion performance [S3]. In fixed-accuracy mode, it guarantees absolute error tolerance, often resulting in the highest PSNR for a given rate [S3].
*   **Accuracy Improvement:** Demonstrates a 268 dB PSNR improvement over ISABELA, representing a reduction in RMS error of more than 10 trillion times [S3].
*   **Memory Access:** Random access is supported at block granularity in fixed-rate mode [S3]. However, cache efficiency is critical; incoherent access patterns degrade performance significantly [S1].
*   **Artifacts:** Lacks visible artifacts compared to other compressors, even at lower bit rates [S3].

## Background
ZFP was developed by David Lindstrom and is a de facto standard in the High-Performance Computing (HPC) community for floating-point data compression [S1, S3]. It was designed to provide fast, flexible compression for scientific data, supporting various modes to suit different accuracy requirements [S2, S3]. The algorithm has been ported to various platforms, including WebGPU, for on-the-fly surface extraction and volume rendering [S1].

## Sources

[S1] GPU Volume Rendering with Hierarchical Compression Using VDB, https://arxiv.org/pdf/2504.04564, fetched 2026-10-26
[S2] Compression Modes — zfp 0.5.4 documentation, https://zfp.readthedocs.io/en/release0.5.4/modes.html, fetched 2026-10-28
[S3] zfp Compression Ratio and Quality - | Computing, https://computing.llnl.gov/projects/zfp/zfp-compression-ratio-and-quality, fetched 2026-10-29

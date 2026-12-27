# Variable-Length Coding

## Overview
Variable-Length Coding (VLC) is a lossless compression technique for volume data that reduces storage by storing the minimum value of a brick as a base and encoding the difference between each voxel and this base using a variable number of bits [S1]. It solves the inefficiency of fixed-width storage for data with localized low variance by allocating bit depth proportional to the local value range [S1].

## How it works
**Inputs:** A brick of voxel values [S1].
**Outputs:** A compressed representation containing a base value and $n$-bit difference values [S1].

**Data Structures:**
1. **Base Value:** The minimum value found in the brick [S1].
2. **Bit Depth ($n$):** An integer indicating the number of bits used to store the difference from the base for each voxel [S1]. For uniform bricks, $n=0$ and difference bits are omitted [S1].
3. **Difference Values:** The result of `voxel_value - base` [S1].

**Steps:**
1. Determine the minimum ($min$) and maximum ($max$) values within the brick [S1].
2. Calculate the range: $range = max - min$ [S1].
3. Determine the smallest integer $n < 16$ such that $range < 2^n$ [S1].
    * If $range = 0$ (uniform brick), set $n = 0$ [S1].
4. Store the $min$ value as the base [S1].
5. For each voxel $v$ in the brick:
    * Compute difference $d = v - min$ [S1].
    * Write $d$ to the output stream using exactly $n$ bits [S1].
6. If $n=0$, no difference bits are stored; the brick is reconstructed by replicating the base value [S1].

**Formulas:**
* Condition for reduction: $max - min < 2^n$ where $n < 16$ [S1].
* Storage per voxel: $n$ bits for the difference from the base value [S1].
* Reconstruction: $v_{reconstructed} = base + d$ [S1].

**Parameters:**
* Supported bit lengths: 16, 8, 4, and 0 bits [S1]. Supporting all possible numbers of bits is not justified due to cost vs. compression ratio gain [S1].

**Edge Cases and Pitfalls:**
* **Uniform Bricks:** When all voxels are identical, $n=0$. The decoder must handle the absence of difference bits by filling the brick with the base value [S1].
* **Precision:** The base value must be stored with sufficient precision to represent the minimum exactly. The differences are non-negative and fit within $n$ bits by definition [S1].
* **Boundary:** If the range exceeds $2^{15}-1$, VLC cannot represent the differences in $n < 16$ bits. The method does not specify a fallback mechanism [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def variable_length_encode(brick):
    """
    Compress a brick of voxel values using variable-length coding.
    brick: list of integers representing voxel values.
    Returns: (base_value, bit_depth, packed_bits)
    """
    min_val = min(brick)
    max_val = max(brick)
    range_val = max_val - min_val

    if range_val == 0:
        return min_val, 0, b''

    n = 0
    while (1 << n) <= range_val:
        n += 1
        if n >= 16:
            return None, None, None

    packed = 0
    for v in brick:
        packed = (packed << n) | (v - min_val)

    byte_length = (n * len(brick) + 7) // 8
    packed_bits = packed.to_bytes(byte_length, byteorder='big')
    return min_val, n, packed_bits

def variable_length_decode(base_value, bit_depth, packed_bits, brick_shape):
    """
    Reconstruct a brick from variable-length coded data.
    base_value: The minimum value of the brick.
    bit_depth: The number of bits per voxel difference (0, 4, 8, 16).
    packed_bits: Byte string containing packed difference values.
    brick_shape: Tuple (x, y, z) to determine total voxel count.
    Returns: Flat list of reconstructed voxel values.
    """
    total_voxels = brick_shape[0] * brick_shape[1] * brick_shape[2]
    
    if bit_depth == 0:
        return [base_value] * total_voxels
    
    packed = int.from_bytes(packed_bits, byteorder='big')
    differences = []
    mask = (1 << bit_depth) - 1
    
    for _ in range(total_voxels):
        differences.append(packed & mask)
        packed >>= bit_depth
    differences.reverse()
    
    reconstructed = [base_value + d for d in differences]
    return reconstructed
```

## Subtopics

### [Variable Bit Length Encoding](7195-variable-bit-length-encoding.md)
Variable Bit Length Encoding (VBLE) is a lossless compression technique for volume data that reduces storage by encoding voxel values relative to a block's minimum value using a variable number of bits. It solves the inefficiency of fixed-width storage for data with localized low variance by allocating bit depth proportional to the local value range. It builds on [Variable-Length Coding](7012-variable-length-coding.md).

### [Bit Packing](21948-bit-packing.md)
Bit packing reduces memory footprint by storing multiple voxel values into a single byte, utilizing fewer bits per voxel than a standard byte (char). It solves the problem of excessive memory usage in dense voxel chunks by providing linear compression over the full chunk.

## Operating characteristics
**Time and Memory Complexity:**
* **Encoding:** $O(N)$ where $N$ is the number of voxels in the brick, due to finding min/max and computing differences [S1].
* **Decoding:** $O(N)$ for reconstruction [S1].
* **Memory:** Reduces storage from $16 \times N$ bits (for 16-bit voxels) to $n \times N$ bits plus the base value [S1].

**Measured Performance:**
* The method achieves higher compression ratios when applied to delta values (from temporal prediction) compared to absolute values, as delta values are typically smaller [S1].
* Supporting only 16, 8, 4, and 0 bits provides a compression ratio close to optimal, justifying the exclusion of other bit depths [S1].

**Strengths and Limitations:**
* **Strengths:** Simple implementation; effective for data with localized low variance; compatible with temporal prediction [S1].
* **Limitations:** Requires individual GPU kernels for each supported bit length (16, 8, 4, 0) due to different addressing modes, increasing kernel complexity [S1]. Not applicable when the brick range cannot be represented with $n < 16$ bits [S1].

**When to Use:**
* Use when voxel values in bricks have small ranges relative to the full data type precision [S1].
* Use in conjunction with temporal prediction to compress delta values [S1].

**When Not to Use:**
* When the brick range cannot be represented with $n < 16$ bits [S1].
* When hardware does not support variable bit-width memory access efficiently [G].

## Background
Originating from the paper "A GPU-Supported Lossless Compression Scheme for Rendering Time-Varying Volume Data" (2010), this method was developed to address increased storage requirements in time-varying volume rendering [S1]. It is part of a hybrid CPU/GPU decompression pipeline where data packets are resolved on the GPU before being copied to a CUDA array for rendering [S1]. The technique can be directly applied in combination with temporal prediction schemes, leveraging the small magnitude of temporal deltas [S1].

## Sources
[S1] A GPU-Supported Lossless Compression Scheme for Rendering Time-Varying Volume Data, https://doi.org/10.2312/vg/vg10/109-116, fetched 2026-10-26

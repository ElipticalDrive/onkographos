# 2D Morton Code

Also called: 2D Morton Index, 2D Z-order, Morton 3D Decoding, Morton 3D Encoding, morton3D

## Overview
The 2D Morton Code maps two-dimensional integer coordinates $(x, y)$ into a one-dimensional integer index by interleaving their binary bits [S2, unofficial]. This method preserves spatial locality, ensuring that points close in 2D space have similar Morton indices [S2, unofficial].

## How it works
### Inputs and Outputs
- **Input**: Two non-negative integer coordinates $x$ and $y$. In tensor-based implementations, coordinates are provided as `int32` tensors of shape $[N, 2]$ or separate $x$ and $y$ tensors [S2, unofficial].
- **Output**: A single integer Morton index $m$. In tensor implementations, the output is an `int32` tensor of shape $[N]$ containing the Morton indices [S2, unofficial].

### Data Structures
- **Coordinates**: Integers representing spatial positions. The sources specify `int32` tensors for coordinate inputs [S2, unofficial].
- **Morton Index**: An integer where bits from $x$ and $y$ are interleaved. For $N$-bit coordinates, the resulting Morton code requires up to $2N$ bits [S1, S4, unofficial].

### Algorithm: Bit Interleaving
The core operation is bit interleaving using a "spread" function to separate bits, followed by bitwise OR [S1, S4, unofficial].

#### 1. Spread Function
The `spread` function takes an $n$-bit integer and produces a $2n$-bit integer with zeros in the odd bit positions. For a 32-bit integer, this is achieved via a sequence of bitwise shifts and masks [S1, unofficial]:
$$
\begin{aligned}
x &= x \ \& \ 0x00000000FFFFFFFF \\
x &= (x \ | \ (x \ll 32)) \ \& \ 0x0000FFFF0000FFFF \\
x &= (x \ | \ (x \ll 16)) \ \& \ 0x00FF00FF00FF00FF \\
x &= (x \ | \ (x \ll 8)) \ \& \ 0x0F0F0F0F0F0F0F0F \\
x &= (x \ | \ (x \ll 4)) \ \& \ 0x3333333333333333 \\
x &= (x \ | \ (x \ll 2)) \ \& \ 0x5555555555555555
\end{aligned}
$$
The initial mask `0x00000000FFFFFFFF` ensures only the lower 32 bits are processed, and subsequent shifts operate within the 64-bit result space to prevent overflow into higher bits before masking [S1, unofficial].

#### 2. Encoding
The 2D Morton index $m$ is computed by spreading $x$ and $y$ and combining them:
$$ m = \text{spread}(x) \ | \ (\text{spread}(y) \ll 1) $$
Here, $\text{spread}(x)$ occupies the even bit positions (0, 2, 4...), and $\text{spread}(y)$ occupies the odd bit positions (1, 3, 5...) [S1, S4, unofficial].

#### 3. Decoding
To recover $x$ and $y$ from $m$, the inverse operation extracts bits at even and odd positions using masks, then reverses the spread operation [S4, unofficial].
$$
\begin{aligned}
x &= \text{gather}(m, \text{mask}_x) \\
y &= \text{gather}(m, \text{mask}_y)
\end{aligned}
$$
Where $\text{mask}_x = 0x5555555555555555$ (binary ...0101) and $\text{mask}_y = 0xAAAAAAAAAAAAAAAA$ (binary ...1010) [S4, unofficial].

### Pseudocode
The following Python-like pseudocode implements the standard software-based 2D Morton encoding and decoding. It assumes 32-bit input coordinates and 64-bit output indices to prevent overflow during the spread operation.
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spread_2d(val: int) -> int:
    """
    Spreads the bits of a 32-bit integer into a 64-bit integer
    with zeros in the odd positions.
    Based on [S1, unofficial].
    """
    val = val & 0x00000000FFFFFFFF
    val = (val | (val << 32)) & 0x0000FFFF0000FFFF
    val = (val | (val << 16)) & 0x00FF00FF00FF00FF
    val = (val | (val << 8))  & 0x0F0F0F0F0F0F0F0F
    val = (val | (val << 4))  & 0x3333333333333333
    val = (val | (val << 2))  & 0x5555555555555555
    return val

def encode_2d_morton(x: int, y: int) -> int:
    """
    Encodes 2D coordinates (x, y) into a 2D Morton index.
    Based on [S1, S4, unofficial].
    """
    spread_x = spread_2d(x)
    spread_y = spread_2d(y)
    return spread_x | (spread_y << 1)

def decode_2d_morton(m: int) -> tuple:
    """
    Decodes a 2D Morton index back into (x, y) coordinates.
    Uses bit extraction via masks.
    Based on [S4, unofficial].
    """
    mask_x = 0x5555555555555555
    mask_y = 0xAAAAAAAAAAAAAAAA
    x = m & mask_x
    y = m & mask_y
    x = (x ^ (x >> 1))  & 0x3333333333333333
    x = (x ^ (x >> 2))  & 0x0F0F0F0F0F0F0F0F
    x = (x ^ (x >> 4))  & 0x00FF00FF00FF00FF
    x = (x ^ (x >> 8))  & 0x0000FFFF0000FFFF
    x = (x ^ (x >> 16)) & 0x00000000FFFFFFFF
    y = (y ^ (y >> 1))  & 0x3333333333333333
    y = (y ^ (y >> 2))  & 0x0F0F0F0F0F0F0F0F
    y = (y ^ (y >> 4))  & 0x00FF00FF00FF00FF
    y = (y ^ (y >> 8))  & 0x0000FFFF0000FFFF
    y = (y ^ (y >> 16)) & 0x00000000FFFFFFFF
    return (x, y)
```

### Parameters and Constraints
- **Coordinate Range**: The sources specify coordinates in the range $[0, 128)$ for specific CUDA implementations [S2, unofficial].
- **Bit Width**: Standard implementations use 32-bit integers for coordinates, resulting in 64-bit Morton indices [S1, S4, unofficial].
- **Edge Cases**: Negative coordinates are not supported by standard bit-interleaving without sign-magnitude or two's complement handling, which complicates the bit layout [S2, S4, unofficial].

## Subtopics

### Overlapping Morton Grid Generation
- **Definition**: Generation of a grid of overlapping windows over a 2D space indexed by Morton codes, where each window contains a subgrid of coordinates [S3, unofficial].
- **Method**: 
  1. Create `morton_grid`: a 2D array where `morton_grid[y][x] = encode_2d_morton(x, y)` for $x \in [0, \text{num\_squares\_x})$ and $y \in [0, \text{num\_squares\_y})$ [S3, unofficial].
  2. Initialize `overlapping_grid` list [S3, unofficial].
  3. Iterate $i$ from $0$ to $\text{num\_squares\_y} - \text{window\_size}$ and $j$ from $0$ to $\text{num\_squares\_x} - \text{window\_size}$ [S3, unofficial].
  4. For each window $(i, j)$, create a list by iterating $y$ from $i$ to $i + \text{window\_size}$ and $x$ from $j$ to $j + \text{window\_size}$ [S3, unofficial].
  5. Decode `morton_grid[y][x]` to retrieve original coordinates and append to the window list [S3, unofficial].
  6. Append the window list to `overlapping_grid` [S3, unofficial].
- **Parameters**: `num_squares_x`, `num_squares_y` (grid dimensions), `window_size` (default 2) [S3, unofficial].

### BMI2 Morton Encoding/Decoding
- **Definition**: Computes 2D/3D Morton codes using Intel BMI2 `pdep` (parallel deposit) and `pext` (parallel extract) instructions to interleave and deinterleave coordinate bits [S4, unofficial].
- **Method**:
  - **2D Encoding**: $m = \text{pdep}(x, 0x5555\dots) \ | \ \text{pdep}(y, 0xAAAA\dots)$ [S4, unofficial].
  - **2D Decoding**: $x = \text{pext}(m, 0x5555\dots)$, $y = \text{pext}(m, 0xAAAA\dots)$ [S4, unofficial].
  - **Masks**: $0x5555555555555555$ for X, $0xAAAAAAAAAAAAAAAA$ for Y [S4, unofficial].

### AVX512-BITALG Morton Encoding/Decoding
- **Definition**: Computes 2D/3D Morton codes using AVX-512 BITALG `_mm256/_mm512_bitshuffle_epi64_mask` and `_cvtmask32_u32/_cvtmask64_u64` intrinsics for parallel bit interleaving and extraction [S4, unofficial].
- **Method**:
  - **2D Decoding**: Unpacks bits into upper/lower halves of a 32-bit integer into 16-bit components using a shuffle mask for odd/even bits [S4, unofficial].
  - **Encoding**: Uses bitzip functions that interleave bits from coordinates into a Morton code using permutation and shuffle masks [S4, unofficial].

## Operating characteristics
- **Time Complexity**: Software bit-twiddling requires $O(1)$ per coordinate pair, with a constant number of bitwise operations (approx. 10-12 shifts and masks for 32-bit inputs) [S1, unofficial]. Hardware-accelerated versions (BMI2, AVX512) offer $O(1)$ with lower constant factors [S4, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary space per coordinate. The output Morton index requires $2 \times \text{bit\_width}$ of storage [S1, S4, unofficial].
- **Strengths**: Preserves spatial locality [S2, unofficial].
- **Limitations**: Not suitable for negative coordinates without modification [S2, S4, unofficial]. Hardware-specific optimizations (BMI2, AVX512) reduce portability [S4, unofficial].

## Background
The Morton code is a space-filling curve that maps multidimensional data to one dimension while preserving locality [S2, unofficial]. Recent implementations in volume rendering and neural radiance fields (NeRF) leverage 2D and 3D Morton codes for efficient memory access patterns in GPU-based rendering pipelines [S2, S4, unofficial]. Not given in the sources.

## Sources
[S1] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S2] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S3] Tsarpf/procgen, https://github.com/Tsarpf/procgen, fetched 2026-10-26 (unofficial)
[S4] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)

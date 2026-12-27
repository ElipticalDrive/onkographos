# BMI2 Morton Encoding/Decoding

Also called: BMI2 Morton, PDEP/PEXT Morton, Morton ND BMI2, Morton Encoding/Decoding via BMI2, Morton Code Encoding/Decoding via BMI2

## Overview
BMI2 Morton Encoding/Decoding is a hardware-accelerated method for mapping N-dimensional integer coordinates into one-dimensional Morton codes (Z-order curves) and back, utilizing Intel's BMI2 instruction set extensions [S1, unofficial][S2, unofficial][S3, unofficial]. It replaces software-based bit-interleaving algorithms with single-instruction parallel bit deposit (`pdep`) and extract (`pext`) operations [S1, unofficial][S3, unofficial]. This method is distinguished from its sibling [AVX512-BITALG Morton Encoding/Decoding](21323-avx512-bitalg-morton-encoding-decoding.md) by its reliance on the broader BMI2 ISA (available on Haswell/Excavator and newer) rather than the narrower AVX512-BITALG extension (Ice Lake and newer) [S3, unofficial].

## How it works
The method relies on two specific x86-64 BMI2 instructions: `pdep` (Parallel Bit Deposit) and `pext` (Parallel Bit Extract) [S1, unofficial][S3, unofficial]. These instructions allow the interleaving of bits from multiple source registers into a single destination register (encoding) or the extraction of specific bit positions from a single source register into multiple destination registers (decoding) [S2, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Inputs**: N-dimensional coordinates $(c_0, c_1, \dots, c_{N-1})$, where each coordinate $c_i$ is an unsigned integer of type $T$ (typically `uint32_t` or `uint64_t`) [S2, unofficial][S3, unofficial].
*   **Outputs**: A single Morton code of type $T$ (encoding) or a tuple of N coordinates (decoding) [S2, unofficial][S3, unofficial].

### Data Structures and Masks
The core data structure is a bitmask constant, often called the `Selector` or `Mask`, which defines the bit positions for each dimension [S2, unofficial][S3, unofficial]. The mask consists of repeating patterns of 1s, where the length of the 1s block equals the number of bits per field (`FieldBits`), separated by `Dimensions - 1` zeros [S2, unofficial].

For standard 2D and 3D cases with full-width registers, the masks are:

**2D Masks:**
*   `BMI_2D_X_MASK` (even bits): `0x5555555555555555` [S1, unofficial][S3, unofficial]
*   `BMI_2D_Y_MASK` (odd bits): `0xAAAAAAAAAAAAAAAA` [S1, unofficial][S3, unofficial]

**3D Masks:**
*   `BMI_3D_X_MASK`: `0x9249249249249249` [S1, unofficial][S3, unofficial]
*   `BMI_3D_Y_MASK`: `0x2492492492492492` [S1, unofficial][S3, unofficial]
*   `BMI_3D_Z_MASK`: `0x4924924924924924` [S1, unofficial][S3, unofficial]

For arbitrary dimensions $D$ and field bit-width $B$, the mask is generated recursively [S2, unofficial]:

$$
\text{BuildSelector}(\text{bits\_remaining}, \text{fields}) = 
\begin{cases} 
1 & \text{if } \text{bits\_remaining} = 1 \\
(\text{BuildSelector}(\text{bits\_remaining} - 1, \text{fields}) \ll \text{fields}) \ | \ 1 & \text{otherwise}
\end{cases}
$$

The final selector is shifted by the field index $i$ for the $i$-th dimension: $\text{Mask}_i = \text{Selector} \ll i$ [S2, unofficial][S3, unofficial].

### Type Constraints and Bit Limits
The input coordinates must not exceed the allocated bit width for their dimension within the result type $T$ [S2, unofficial][S3, unofficial]. The maximum number of bits per field is calculated as:

$$
\text{FieldBits} = \lfloor \frac{\text{std::numeric_limits<T>::digits}}{\text{Dimensions}} \rfloor
$$

Specific type aliases and limits defined in the MortonND library [S2, unofficial]:
*   `MortonNDBmi_2D_32`: 32-bit result. Inputs must use $\le 16$ bits.
*   `MortonNDBmi_2D_64`: 64-bit result. Inputs must use $\le 32$ bits.
*   `MortonNDBmi_3D_32`: 32-bit result. Inputs must use $\le 10$ bits.
*   `MortonNDBmi_3D_64`: 64-bit result. Inputs must use $\le 21$ bits.

### Algorithm Steps

#### Encoding
1.  Initialize the result Morton code $m = 0$ [S3, unofficial].
2.  For each dimension $i$ from $0$ to $N-1$:
    a.  Compute the deposit mask $M_i = \text{Selector} \ll i$ [S2, unofficial].
    b.  Deposit the bits of coordinate $c_i$ into $m$ at positions specified by $M_i$ using the `pdep` instruction: $m \leftarrow m \ | \ \text{pdep}(c_i, M_i)$ [S3, unofficial].
3.  Return $m$.

#### Decoding
1.  For each dimension $i$ from $0$ to $N-1$:
    a.  Compute the extract mask $M_i = \text{Selector} \ll i$ [S2, unofficial].
    b.  Extract the bits from the Morton code $m$ at positions specified by $M_i$ into coordinate $c_i$ using the `pext` instruction: $c_i \leftarrow \text{pext}(m, M_i)$ [S3, unofficial].
2.  Return the tuple $(c_0, c_1, \dots, c_{N-1})$ [S2, unofficial].

### Pseudocode
The implementation uses CPU intrinsics `_pdep` and `_pext` directly. The following Python-like pseudocode demonstrates the logic:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for 2D 64-bit
MASK_2D_X = 0x5555555555555555
MASK_2D_Y = 0xAAAAAAAAAAAAAAAA

# Constants for 3D 64-bit
MASK_3D_X = 0x9249249249249249
MASK_3D_Y = 0x2492492492492492
MASK_3D_Z = 0x4924924924924924

def encode_2d_bmi2(x, y):
    """
    Encodes 2D coordinates into a 64-bit Morton code using BMI2 intrinsics.
    """
    m = pdep(x, MASK_2D_X) | pdep(y, MASK_2D_Y)
    return m

def decode_2d_bmi2(m):
    """
    Decodes a 64-bit Morton code back into 2D coordinates.
    """
    x = pext(m, MASK_2D_X)
    y = pext(m, MASK_2D_Y)
    return x, y

def encode_3d_bmi2(x, y, z):
    """
    Encodes 3D coordinates into a 64-bit Morton code using BMI2 intrinsics.
    """
    m = pdep(x, MASK_3D_X) | pdep(y, MASK_3D_Y) | pdep(z, MASK_3D_Z)
    return m

def decode_3d_bmi2(m):
    """
    Decodes a 64-bit Morton code back into 3D coordinates.
    """
    x = pext(m, MASK_3D_X)
    y = pext(m, MASK_3D_Y)
    z = pext(m, MASK_3D_Z)
    return x, y, z
```

### Edge Cases and Pitfalls
1.  **Hardware Support**: The method requires CPU support for the BMI2 instruction set [S3, unofficial]. This is available on Intel Haswell and newer, and AMD Excavator/Ryzen and newer [S2, unofficial][S3, unofficial]. The code must check for this support via compiler defines (`__BMI2__`) or runtime CPUID checks [S2, unofficial][S3, unofficial].
2.  **Input Overflow**: Inputs must not use more than `FieldBits` least-significant bits [S2, unofficial]. If inputs exceed this limit, the `pdep` instruction will deposit bits into positions that overlap with other dimensions, corrupting the Morton code [S3, unofficial].
3.  **Dirty Upper Bits**: When decoding, if the Morton code contains "dirty" bits in positions not covered by the mask (e.g., from previous operations or uninitialized memory), `pext` will ignore them, but the resulting coordinates will be correct only if the Morton code was generated correctly [S2, unofficial]. However, if the Morton code width is less than the register width, masking the input before decoding is recommended to avoid undefined behavior in some contexts [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per coordinate component [S2, unofficial]. The encoding and decoding operations are single-instruction latency on supported hardware [S3, unofficial].
*   **Memory Complexity**: $O(1)$. No auxiliary data structures or lookup tables are required for the core BMI2 method [S2, unofficial][S3, unofficial].
*   **Measured Performance**: On a test suite encoding/decoding $512^3$ Morton codes [S2, unofficial]:
    *   **Encoding (32-bit)**: 539.061 ms (Linear), 530.954 ms (Random) [S2, unofficial].
    *   **Encoding (64-bit)**: 536.608 ms (Linear), 587.632 ms (Random) [S2, unofficial].
    *   **Decoding (32-bit)**: 569.632 ms (Linear), 3188.762 ms (Random) [S2, unofficial].
    *   **Decoding (64-bit)**: 575.827 ms (Linear), 3195.522 ms (Random) [S2, unofficial].
*   **Strengths**: Extremely fast encoding and decoding; no lookup table memory footprint; scalable to N-dimensions (up to register width limits) [S2, unofficial][S3, unofficial].
*   **Limitations**: Requires specific CPU instruction set support (BMI2); limited by register width (32/64 bits) [S2, unofficial][S3, unofficial].
*   **When to Use**: When targeting modern x86-64 CPUs (Haswell+) and performance is critical for dense grid traversal or spatial hashing [S2, unofficial][S3, unofficial].
*   **When Not to Use**: On older CPUs without BMI2; when targeting ARM or other architectures without equivalent instructions [S2, unofficial][S3, unofficial].

## Background
The BMI2 (Bit Manipulation Instruction Set 2) extension was introduced by Intel with the Haswell microarchitecture and later adopted by AMD with the Excavator architecture [S2, unofficial][S3, unofficial]. The `pdep` and `pext` instructions were designed to facilitate efficient bit manipulation tasks, such as Morton code generation, without the need for complex software bit-twiddling sequences or large lookup tables [S1, unofficial][S2, unofficial][S3, unofficial]. The MortonND C++ library provides a template-based implementation that supports arbitrary dimensions and integer widths [S2, unofficial].

## Sources
[S1] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
[S2] Morton ND, https://github.com/morton-nd/morton-nd, fetched 2026-11-06 (unofficial)
[S3] Forceflow/libmorton, https://github.com/Forceflow/libmorton, fetched 2026-11-08 (unofficial)

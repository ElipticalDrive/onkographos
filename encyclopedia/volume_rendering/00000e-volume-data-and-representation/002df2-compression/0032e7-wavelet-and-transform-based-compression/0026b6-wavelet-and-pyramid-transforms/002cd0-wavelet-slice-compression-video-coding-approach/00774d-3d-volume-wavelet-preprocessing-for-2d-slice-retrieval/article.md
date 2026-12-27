# 3D Volume Wavelet Preprocessing for 2D Slice Retrieval

Also called: 3D Wavelet Compression with Preprocessing for 2D Random Access, Layered Zero Coding with Preprocessing, Preprocessed 3D Wavelet Coding, Wavelet Preprocessing

## Overview
This method is a compression scheme for 3D volumetric data that enables fast random access to individual 2D slices by preprocessing the data before the wavelet transform to group relevant coefficients, avoiding full volume reconstruction [S1]. It solves the problem of inefficient random access to 2D slices by ensuring each subband coefficient corresponds to a specific 2D image, reducing the number of coefficients that must be decoded [S1]. Unlike standard 3D wavelet coding without preprocessing (WOP), which requires decoding a larger set of coefficients for any single slice, this method reduces the number of coefficients to decode by a factor of 2 at level 1, 4 at level 2, and 8 at level 3, resulting in approximately 2x faster decoding time [S1]. It builds on [Wavelet Slice Compression (Video Coding Approach)](5379-wavelet-slice-compression-video-coding-approach.md) by introducing a spatial rearrangement step specifically to isolate slice data within subbands [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A 3D volumetric data set $G$ of size $S \times R \times C$, where $S$ is the number of slices (planes), $R$ is the number of rows, and $C$ is the number of columns [S1].
*   Data format: Gray-scale images with eight bits per pixel [S1].
*   Slice spacing: Typically 3–10 mm along the $z$-direction for MRI/CT data [S1].

**Outputs:**
*   A compressed bitstream containing encoded wavelet coefficients and markers, allowing for the retrieval and reconstruction of any single 2D slice $p$ (where $1 \le p \le S$) [S1].

### Data Structures
The method operates on the 3D array $G_{pmn}$ where $p=1,\dots,S$, $m=1,\dots,R$, $n=1,\dots,C$ [S1].
*   **Subbands:** The wavelet transform produces subbands at various levels $x$. At level $x$, the subband images have dimensions $R/2^x \times C/4^x$ [S1].
*   **Bitstream:** Contains encoded coefficients for subbands scanned from coarsest resolution (LLL) to finest resolution (HHH) [S1]. A special character (marker) is inserted into the bitstream after each scanning pass to delimit the coefficients required for a specific slice [S1].

### Parameters
*   **Filters:** Daub4 (Daubechies-4) wavelet transform is applied along the $x$ (row) and $y$ (column) directions. Haar wavelet transform is applied along the $z$ (slice) direction [S1]. Daub4 is chosen for its short filter bank, edge preservation, and lower computational complexity [S1]. Haar is chosen because it performs better for image sets with slice distances greater than 3 mm [S1].
*   **Quantization:** Step size is set to unity (1) to achieve nearly lossless compression [S1]. Note that compression may not be perfectly reversible due to non-integer tap weights and truncation to finite precision [S1].
*   **Transform Levels:** Not given in the sources.

### Preprocessing Algorithm
Preprocessing rearranges data between planes before the wavelet transform [S1]. This ensures that for any two adjacent planes $r$ and $r+1$ (where $r$ is odd), the left half of the plane contains data from one 2D image and the right half contains data from the adjacent 2D image [S1].

**Level 1 Preprocessing ($y=1$):**
1.  Pair adjacent planes $p=1,2$; $p=3,4$; etc. [S1].
2.  Divide each plane into $2^1 = 2$ blocks along the column dimension (left half and right half) [S1].
3.  Let $a_{ij}$ denote the $j$-th block of plane $i$ [S1].
4.  For each pair of planes $(2k-1, 2k)$: [S1]
    *   $b_{2k-1, 1} = a_{2k-1, 1}$ (Copy left half of plane $2k-1$ to left half of resultant plane $2k-1$) [S1]
    *   $b_{2k-1, 2} = \text{flip}(a_{2k, 1})$ (Flip left half of plane $2k$ and copy to right half of resultant plane $2k-1$) [S1]
    *   $b_{2k, 1} = \text{flip}(a_{2k-1, 2})$ (Flip right half of plane $2k-1$ and copy to left half of resultant plane $2k$) [S1]
    *   $b_{2k, 2} = a_{2k, 2}$ (Copy right half of plane $2k$ to right half of resultant plane $2k$) [S1]
    *   Here, $\text{flip}$ denotes horizontal flipping (reversing the order of columns) [S1].
5.  Result: In resultant planes $b_{rr}$, image data is restricted to specific halves. Image 1 data is in the left half of plane 1; Image 2 data is in the right half of plane 1 and left half of plane 2, etc. [S1].

**General Preprocessing ($y > 1$):**
For subsequent levels, the process generalizes [S1]. Let $y$ be the current level.
1.  Pair adjacent planes $p$ and $p+1$ (where $p$ is odd) [S1].
2.  Divide the 2D subband images into $2^y$ blocks along the column dimension [S1].
3.  Transfer odd-indexed blocks ($q=1, 3, \dots$) from plane $p$ to plane $r=p$ in the resultant $b_{rr}$ [S1].
4.  Transfer even-indexed blocks ($q=2, 4, \dots$) from plane $p+1$ to plane $r=p+1$ in the resultant $b_{rr}$ [S1].
5.  Specifically: [S1]
    *   $b_{r, 1} = a_{p, 1}$
    *   $b_{r, 2} = a_{p, 3}$
    *   ...
    *   $b_{r, 2^{y-1}} = a_{p, 2^{y-1}}$
    *   $b_{r, 2^{y-1}+1} = a_{p+1, 1}$
    *   ...
    *   $b_{r, 2^y} = a_{p+1, 2^{y-1}}$
    *   The source describes transferring blocks to specific positions to maintain the separation of image data into distinct halves/quadrants depending on the level [S1].

### Encoding
1.  Perform the 3D Wavelet Transform (WT) on the preprocessed data using Daub4 for $x,y$ and Haar for $z$ [S1].
2.  Scan subbands from the coarsest resolution (LLL) to the finest resolution (HHH) [S1].
3.  For a target slice $p$, identify the coefficients required to reconstruct it [S1].
    *   At level $x$, the slices $p$ to $(p + 2^x - 1)$ of the original data map to the $((p + 2^x - 1)/2^x)$-th image of the subband [S1].
    *   The number of coefficients needed from each subband image to reconstruct a single 2D image is $R/2^x \times C/4^x$ [S1].
    *   For an odd-indexed image $p_o$, the coefficients are in the first half of the $((p_o + 1)/2)$-th image of the subbands [S1].
    *   For an even-indexed image $p_e$, the coefficients are in the second half of the $p_e/2$-th image of subbands [S1].
4.  Encode these identified coefficients [S1].
5.  Insert a special marker character into the bitstream after each scanning pass [S1].

### Decoding
1.  User specifies the 2D image index $p$ along the $z$-direction [S1].
2.  Retrieve relevant information from the bitstream using the markers to locate the coefficients for slice $p$ [S1].
3.  Perform Inverse Wavelet Transform (IWT) on the retrieved coefficients [S1].
4.  Apply postprocessing (the reverse of preprocessing) at every level after IWT to reconstruct the original slice [S1].

### Coefficient Identification Formulas
To reconstruct a single 2D image $p$:

1.  **Identify Plane Index $k$:**
    $$
    k = \begin{cases} 
    p/2^x & \text{if } p = a \times 2^x \text{ for } a = 1, 2, \dots \\
    \lfloor p/2^x \rfloor + 1 & \text{otherwise}
    \end{cases}
    $$
    Where $x$ is the transform level, $p$ is the slice index, and $k$ is the index of the subband image plane containing the relevant coefficients [S1].

2.  **Identify Block Number $c$:**
    Divide the $k$-th subband image into $2^x$ equal parts of dimension $R/2^x \times C/4^x$ [S1].
    Match index $c$ with $z$, where:
    $$
    z = \begin{cases} 
    2^x & \text{if } p = a \times 2^x \text{ for } a = 1, 2, \dots \\
    p \pmod{2^x} & \text{otherwise}
    \end{cases}
    $$
    The block number $c$ corresponds to the position within the subband plane determined by this mapping [S1].

### Haar Wavelet Formulas
The Haar transform along the $z$-direction uses the following filters [S1]:

*   **Haar Trend (Approximation):**
    $$ a_m^1 = \frac{(f_{2m-1} + f_{2m})}{\sqrt{2}} $$
*   **Haar Fluctuation (Detail):**
    $$ d_m^1 = \frac{(f_{2m-1} - f_{2m})}{\sqrt{2}} $$
    Where $f$ is the input signal, $a_m^1$ is the trend coefficient at level 1, $d_m^1$ is the fluctuation coefficient at level 1, and $m$ is the index [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def preprocess_volume(volume):
    """
    Preprocesses 3D volume data to enable fast 2D slice retrieval.
    volume: list of 2D arrays (planes), each of size R x C. 0-indexed.
    Returns: preprocessed volume of same shape.
    """
    S = len(volume)
    R = len(volume[0])
    C = len(volume[0][0])
    preprocessed = [list(row) for row in plane] for plane in volume]

    # Level 1 Preprocessing: Pair adjacent planes (0,1), (2,3), etc.
    for k in range(0, S // 2):
        p1 = 2 * k
        p2 = 2 * k + 1

        # Split planes into left and right halves (columns 0..C/2-1 and C/2..C-1)
        left_p1 = [row[:C//2] for row in preprocessed[p1]]
        right_p1 = [row[C//2:] for row in preprocessed[p1]]
        left_p2 = [row[:C//2] for row in preprocessed[p2]]
        right_p2 = [row[C//2:] for row in preprocessed[p2]]

        # b_11 = a_11 (Left half of p1 stays)
        preprocessed[p1][:C//2] = left_p1
        # b_12 = flip(a_21) (Left half of p2 flipped -> right half of p1)
        preprocessed[p1][C//2:] = [row[::-1] for row in left_p2]
        # b_21 = flip(a_12) (Right half of p1 flipped -> left half of p2)
        preprocessed[p2][:C//2] = [row[::-1] for row in right_p1]
        # b_22 = a_22 (Right half of p2 stays)
        preprocessed[p2][C//2:] = right_p2

    return preprocessed

def get_coefficient_indices(p, x, R, C):
    """
    Identifies the plane index k and block number c for a given slice p at level x.
    p: 1-indexed slice index
    x: transform level
    R: number of rows
    C: number of columns
    Returns: k (plane index), c (block number)
    """
    power = 2 ** x
    is_multiple = (p % power == 0)

    if is_multiple:
        k = p // power
    else:
        k = math.floor(p / power) + 1

    if is_multiple:
        z = power
    else:
        z = p % power

    # Block number c corresponds to z
    c = z
    return k, c

def decode_slice(bitstream, slice_index, R, C, max_level):
    """
    Decodes a single 2D slice from the bitstream.
    bitstream: nested list structure representing subbands per level
    slice_index: 1-indexed slice index p
    R, C: original dimensions
    max_level: maximum transform level
    Returns: 2D array of shape (R, C)
    """
    retrieved_coeffs = []

    for level in range(max_level, -1, -1):
        k, c = get_coefficient_indices(slice_index, level, R, C)
        # Extract coefficients for plane k, block c from bitstream
        # The source does not specify the exact bitstream parsing logic,
        # so we assume direct indexing or a parser is available.
        coeffs = bitstream[level][k][c]
        retrieved_coeffs.append((level, coeffs))

    # Inverse Wavelet Transform (IWT) is performed on retrieved coefficients.
    # The source does not provide the full IWT implementation for Daub4/Haar.
    # [G] Standard IWT combines approximation and detail coefficients
    # from coarsest to finest level to reconstruct the spatial data.
    reconstructed_slice = standard_iwt(retrieved_coeffs, R, C)

    # Postprocessing (reverse of preprocessing) is applied at every level after IWT.
    # The source does not detail the exact reverse block transfers for a single slice,
    # but it reverses the spatial rearrangement.
    # [G] For a single slice, this involves un-flipping halves and reassembling
    # based on whether the slice originated from an odd or even plane index.
    final_slice = reverse_preprocessing_slice(reconstructed_slice, slice_index, R, C)

    return final_slice

def standard_iwt(coeffs_list, R, C):
    # Placeholder for standard Inverse Wavelet Transform.
    # The source states IWT is performed but does not provide the algorithm.
    return [[0.0] * C for _ in range(R)]

def reverse_preprocessing_slice(slice_data, p, R, C):
    # Placeholder for reversing the preprocessing rearrangement.
    # The source states postprocessing reverses the preprocessing at every level.
    return slice_data
```

### Edge Cases and Pitfalls
*   **Precision:** The use of non-integer tap weights (Daub4) and truncation to finite precision means the compression is "nearly lossless" but not perfectly reversible [S1].
*   **Slice Spacing:** The method's performance is sensitive to slice spacing. For small slice spacing (high correlation, e.g., 2 mm), the preprocessing affects the correlation between slices, leading to a slight decrease in PSNR and Compression Ratio compared to WOP. The impact is less prominent for larger slice spacings (3–10 mm) [S1].
*   **Boundary Conditions:** The block division assumes dimensions are divisible by powers of 2. If $R$ or $C$ are not divisible by $2^x$, padding or handling of boundary blocks is required, though not explicitly detailed in the source [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Decoding Time:** The method provides approximately 2x improvement in decoding time for slice spacing of 3–10 mm compared to other 3D encoding/2D decoding schemes (WOP) [S1]. Specifically, decoding speedup was measured at ~1.98x across four MRI image sets [S1].
*   **Coefficient Reduction:** The number of coefficients needed to be decoded from each subband image is reduced by a factor of 2 at level 1, 4 at level 2, and 8 at level 3 compared to WOP [S1].
*   **Memory:** Memory complexity is similar to standard 3D wavelet compression, as the entire volume is transformed, but the bitstream can be structured to allow random access to specific coefficients without decoding the entire volume [S1].

### Measured Performance
*   **Hardware/Resolution:** Evaluated on four volumetric image sets with dimensions $22 \times 64 \times 64$, $24 \times 64 \times 64$, $64 \times 64 \times 64$, and $64 \times 128 \times 128$ [S1].
*   **PSNR:** The percentage discrimination in PSNR between WP and WOP is small, ranging from -0.5% to -0.07% across four image sets, indicating WOP is slightly better in PSNR [S1].
*   **Compression Ratio (CR):** WP has a slightly lower CR than WOP due to the preprocessing affecting correlation [S1].

### Strengths and Limitations
*   **Strengths:** Fast random access to 2D slices; significant reduction in decoding time; good compression ratio for medical imaging data with typical slice spacing [S1].
*   **Limitations:** Slight degradation in PSNR and CR compared to WOP, especially for small slice spacing; nearly lossless rather than lossless due to precision issues [S1].

### When to Use
*   Use when fast random access to individual 2D slices is required from a 3D volume [S1].
*   Suitable for medical imaging (MRI/CT) with slice spacing of 3–10 mm [S1].
*   Not recommended when maximum compression ratio or PSNR is the primary concern and random access speed is less critical [S1].

## Background

### Origin
The method was proposed by T. Vijayaraghavan and K. Rajan from the Indian Institute of Science, Bangalore [S1].

### History and Development
The paper was received on 1st April 2005 and published in IEE Proceedings online (doi:10.1049/ip-vis:20050094) [S1]. It addresses the need for efficient compression and retrieval of 3D volumetric medical data (MRI, CT, PET) [S1].

### Applications
Primarily used in medical imaging for the compression and fast retrieval of 3D volumetric data [S1].

## Sources

[S1] Image coding of 3D volume using wavelet transform for fast retrieval of 2D images, https://doi.org/10.1049/ip-vis:20050094, fetched 2026-10-26

# Wavelet Slice Compression (Video Coding Approach)
Also called: Temporal Wavelet Slice Compression, Video Coding Approach for Wavelet Compression
## Overview
This method compresses 3D volumetric data by treating the volume as a sequence of correlated 2D slices, exploiting temporal and spatial coherence similar to video coding techniques [S1].
## How it works
**Inputs and Outputs:**
- Input: A 3D volume $V$ of dimensions $W \times H \times D$ (width, height, depth/slices) [S1].
- Output: A compressed bitstream representing the wavelet coefficients [S1].

**Data Structures:**
The volume is treated as a stack of 2D images [S1]. The wavelet transform is applied to blocks and subblocks while preserving slice coherence [S1].

**Steps:**
1. **Partitioning:** The volume is partitioned into blocks, which are further subdivided into subblocks [S1].
2. **Transformation:** A 3D Haar wavelet transform is applied to the subblocks [S1]. The transform is applied two times in one dimension and three times in another [S1]. The approach treats 3D data as separate correlated slices to exploit temporal/spatial coherence amongst them [S1].
3. **Quantization:** The resulting wavelet coefficients are quantized [S1].
4. **Encoding:** The quantized coefficients are entropy encoded [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
- Wavelet Basis: Haar wavelet [S1].
- Transform Depth: Two and three applications in respective dimensions [S1].

**Edge Cases and Pitfalls:**
- Precision: Quantization introduces loss, but the sources do not specify bit-depths [S1].
- Block Size: Exact block dimensions and subdivision logic are not specified in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wavelet_slice_compression(volume):
    """
    Compresses a 3D volume by treating slices as correlated entities.
    volume: 3D array of shape (W, H, D)
    """
    compressed_data = []
    blocks = partition_into_blocks(volume)
    for block in blocks:
        coefficients = haar_wavelet_3d(block, depth_x=2, depth_y=3)
        quantized_coeffs = quantize(coefficients)
        bitstream = entropy_encode(quantized_coeffs)
        compressed_data.append(bitstream)
    return compressed_data

def partition_into_blocks(volume, block_size=16):
    """Divides volume into non-overlapping rectangular prisms [G]."""
    blocks = []
    W, H, D = len(volume[0][0]), len(volume[0]), len(volume)
    for z in range(0, D, block_size):
        for y in range(0, H, block_size):
            for x in range(0, W, block_size):
                blocks.append(volume[z:z+block_size][y:y+block_size][x:x+block_size])
    return blocks

def haar_wavelet_3d(data, depth_x=2, depth_y=3, depth_z=1):
    """Applies separable 1D Haar filter bank along each axis [G]."""
    for _ in range(depth_x): data = _haar_1d(data, axis=0)
    for _ in range(depth_y): data = _haar_1d(data, axis=1)
    for _ in range(depth_z): data = _haar_1d(data, axis=2)
    return data

def _haar_1d(data, axis):
    """Single pass of 1D Haar wavelet along specified axis."""
    if axis == 0:
        half = len(data) // 2
        approx = [(data[i][j] + data[i+half][j]) / 2.0 for i in range(half) for j in range(len(data[0]))]
        detail = [(data[i][j] - data[i+half][j]) / 2.0 for i in range(half) for j in range(len(data[0]))]
        return approx + detail
    elif axis == 1:
        half = len(data[0]) // 2
        approx = [[(data[i][j] + data[i][j+half]) / 2.0 for j in range(half)] for i in range(len(data))]
        detail = [[(data[i][j] - data[i][j+half]) / 2.0 for j in range(half)] for i in range(len(data))]
        return [approx[i] + detail[i] for i in range(len(data))]
    else:
        half = len(data[0][0]) // 2
        approx = [[(data[i][j][k] + data[i][j][k+half]) / 2.0 for k in range(half)] for j in range(len(data[0])) for i in range(len(data))]
        detail = [[(data[i][j][k] - data[i][j][k+half]) / 2.0 for k in range(half)] for j in range(len(data[0])) for i in range(len(data))]
        return [approx[i] + detail[i] for i in range(len(approx))]
    return data

def quantize(coefficients, precision_bits=8):
    """Rounds coefficients to specified precision [G]."""
    scale = 2 ** precision_bits
    return [round(c * scale) for c in coefficients]

def entropy_encode(data):
    """Applies Huffman or Arithmetic coding to produce a bitstream [G]."""
    return bytes(data)
```
## Subtopics

### [3D Wavelet-based Encoder with Multi-Component Transformation](6517-3d-wavelet-based-encoder-with-multi-component-transformation.md)
Compresses 3D data by applying a lifting-based DWT along the component axis first, then spatial 2D wavelet decomposition. It differs by explicitly treating the volume as a multi-component signal to exploit inter-component correlations before spatial compression.

### [3D Volume Wavelet Preprocessing for 2D Slice Retrieval](23689-3d-volume-wavelet-preprocessing-for-2d-slice-retrieval.md)
Preprocesses data to group relevant coefficients for fast random access to individual 2D slices. It differs by introducing a spatial rearrangement step to isolate slice data within subbands, reducing decoding time by approximately 2x.

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
- Strengths: Exploits temporal/spatial coherence amongst slices [S1].
- Limitations: Relies on the assumption of coherence between slices [S1].

**When to Use:**
When the volume exhibits coherence between adjacent slices [S1].

## Background
**Origin:**
The method is attributed to Rodler [Rod99] [S1].

**History and Development:**
It is part of a broader survey of compressed GPU-based direct volume rendering techniques [S1]. It draws inspiration from video coding techniques to handle 3D data [S1].

**Usage:**
Used in compressed GPU-based direct volume rendering [S1].

## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27

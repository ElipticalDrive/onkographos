# Wavelet Slice Compression (Video Coding Approach)
Also called: Temporal Wavelet Slice Compression, Video Coding Approach for Wavelet Compression
## Overview
This method compresses 3D volumetric data by treating the volume as a sequence of correlated 2D slices, exploiting temporal and spatial coherence similar to video coding techniques [S1].
## How it works
**Inputs and Outputs:**
- Input: A 3D volume $V$ [S1].
- Output: A compressed bitstream representing the wavelet coefficients [S1].

**Data Structures:**
The volume is partitioned into small blocks, which are further subdivided into subblocks [S1].

**Steps:**
1. **Partitioning:** The volume is divided into small blocks, and each block is subdivided into subblocks [S1].
2. **Transformation:** A 3D Haar wavelet transform is applied to each subblock [S1]. The transform is applied two times along one dimension and three times along another dimension [S1]. The approach treats the 3D data as separate correlated slices to exploit temporal and spatial coherence amongst them [S1].
3. **Quantization:** The resulting wavelet coefficients are quantized [S1].
4. **Encoding:** The quantized coefficients are entropy encoded to produce the compressed bitstream [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
- Wavelet Basis: Haar wavelet [S1].
- Transform Depth: Two and three applications along respective dimensions [S1].

**Edge Cases and Pitfalls:**
- Precision: The sources do not specify quantization bit-depths or loss characteristics [S1].
- Block/Subblock Dimensions: Exact dimensions and subdivision logic are not specified in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wavelet_slice_compression(volume):
    """Compresses a 3D volume by treating slices as correlated entities [S1]."""
    compressed_bitstream = []
    block_size = 16  # Not given in the sources [G]
    for z in range(0, len(volume), block_size):
        for y in range(0, len(volume[0]), block_size):
            for x in range(0, len(volume[0][0]), block_size):
                block = volume[z:z+block_size][y:y+block_size][x:x+block_size]
                # Subdivide block into subblocks [G]
                for sz in range(0, block_size, 8):
                    for sy in range(0, block_size, 8):
                        for sx in range(0, block_size, 8):
                            subblock = block[sz:sz+8][sy:sy+8][sx:sx+8]
                            # Apply 3D Haar wavelet: 2 times along one dimension, 3 times along another [S1]
                            coeffs = haar_wavelet_3d(subblock, depth_dim1=2, depth_dim2=3)
                            quantized = quantize_coeffs(coeffs)  # Standard quantization [G]
                            bitstream = entropy_encode(quantized)  # Standard entropy coding [G]
                            compressed_bitstream.append(bitstream)
    return compressed_bitstream

def haar_wavelet_3d(data, depth_dim1, depth_dim2):
    """Applies separable 1D Haar filter bank along specified axes [G]."""
    for _ in range(depth_dim1):
        data = _haar_1d(data, axis=0)
    for _ in range(depth_dim2):
        data = _haar_1d(data, axis=1)
    return data

def _haar_1d(data, axis):
    """Single pass of 1D Haar wavelet along specified axis [G]."""
    if axis == 0:
        half = len(data) // 2
        approx = [[(data[i][j] + data[i+half][j]) / 2.0 for j in range(len(data[0]))] for i in range(half)]
        detail = [[(data[i][j] - data[i+half][j]) / 2.0 for j in range(len(data[0]))] for i in range(half)]
        return approx + detail
    elif axis == 1:
        half = len(data[0]) // 2
        approx = [[(data[i][j] + data[i][j+half]) / 2.0 for j in range(half)] for i in range(len(data))]
        detail = [[(data[i][j] - data[i][j+half]) / 2.0 for j in range(half)] for i in range(len(data))]
        return [approx[i] + detail[i] for i in range(len(data))]
    return data

def quantize_coeffs(coeffs):
    """Rounds coefficients to fixed precision [G]."""
    return [round(c * 256) for c in coeffs]

def entropy_encode(data):
    """Applies Huffman or arithmetic coding to produce a bitstream [G]."""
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
- Strengths: Exploits temporal and spatial coherence amongst slices [S1].
- Limitations: Relies on the assumption of coherence between slices [S1].

**When to Use:**
When the volume exhibits coherence between adjacent slices [S1].

## Background
**Origin:**
The method is attributed to Rodler [Rod99] [S1].

**History and Development:**
It is discussed in a survey of compressed GPU-based direct volume rendering techniques [S1]. It draws inspiration from video coding techniques to handle 3D data [S1].

**Usage:**
Not given in the sources.

## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27

# Temporal/Spatial Vector Quantization


## Overview
Temporal/Spatial Vector Quantization is a compression technique for multivariate time-varying volumes that applies vector quantization to data blocks grouped either across the temporal domain or the spatial domain [S1]. It solves the problem of efficiently encoding large time-varying datasets by exploiting coherence between time steps or spatial neighbors [S1].

## How it works
**Inputs and Outputs:**
- Input: A multivariate time-varying volume dataset $V(x, y, z, t)$, where $x,y,z$ are spatial coordinates and $t$ is the time index [S1].
- Output: Quantized indices mapping each grouped block to a codebook entry, along with the codebook itself [G].

**Data Structures:**
1. **Codebook:** A set of representative vectors $C = \{c_1, c_2, ..., c_K\}$, where each $c_i$ has the same dimensionality as the input vectors [G].
2. **Index Map:** A list or grid of indices mapping each input vector to its nearest neighbor in the codebook [G].

**Method Steps:**
The method consists of two variants based on the grouping domain [S1]:

1. **Temporal Grouping:** Voxels at the same spatial position $(x, y, z)$ across a window of time steps are grouped into a single vector [S1]. Vector quantization is applied to these temporal vectors to exploit temporal coherence [S1].
2. **Spatial Grouping:** Voxels within a spatial block at a specific time step are grouped into a single vector [S1]. Vector quantization is applied to these spatial vectors to exploit spatial redundancy [S1].

**Parameters:**
- Block size (spatial): Not given in the sources.
- Temporal window size ($T$): Not given in the sources.
- Codebook size ($K$): Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_temporal(volume, codebook):
    # volume is a 4D list of shape (X, Y, Z, T)
    indices = []
    X, Y, Z, T = len(volume), len(volume[0]), len(volume[0][0]), len(volume[0][0][0])
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                # Group voxels at (x,y,z) across all time steps
                vec = [volume[x][y][z][t] for t in range(T)]
                best_idx = 0
                min_dist = float('inf')
                for i in range(len(codebook)):
                    dist = sum((vec[t] - codebook[i][t]) ** 2 for t in range(T))
                    if dist < min_dist:
                        min_dist = dist
                        best_idx = i
                indices.append(best_idx)
    return indices

def encode_spatial(volume, block_size, codebook):
    # volume is a 4D list of shape (X, Y, Z, T)
    indices = []
    X, Y, Z, T = len(volume), len(volume[0]), len(volume[0][0]), len(volume[0][0][0])
    for t in range(T):
        for x in range(0, X, block_size):
            for y in range(0, Y, block_size):
                for z in range(0, Z, block_size):
                    # Extract block, clamping indices at boundaries [G]
                    block = []
                    for i in range(block_size):
                        for j in range(block_size):
                            for k in range(block_size):
                                bx = min(x + i, X - 1)
                                by = min(y + j, Y - 1)
                                bz = min(z + k, Z - 1)
                                block.append(volume[bx][by][bz][t])
                    best_idx = 0
                    min_dist = float('inf')
                    for i in range(len(codebook)):
                        dist = sum((block[m] - codebook[i][m]) ** 2 for m in range(len(block)))
                        if dist < min_dist:
                            min_dist = dist
                            best_idx = i
                    indices.append(best_idx)
    return indices
```
*Note: Codebook generation uses a standard algorithm such as LBG or k-means [G].*

## Subtopics

### [Vector Quantization for Time-Varying Fields](6719-vector-quantization-for-time-varying-fields.md)
Extends VQ to unstructured grids using temporal coherence in a hierarchical structure, enabling dynamic per-time-step decoding. Choose this for unstructured data where regular voxel grids are not applicable.

## Operating characteristics
- Time complexity: Not given in the sources.
- Memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Strengths and limitations: Not given in the sources.
- When to use: Not given in the sources.
- When not to use: Not given in the sources.

## Background
Fout et al. [FAM* 05] proposed two methods for multivariate time-varying volumes that group voxels in the temporal or spatial domain and apply vector quantization to corresponding blocks [S1].

## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27

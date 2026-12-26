# Occupancy Mipmap Generation


## Overview
Occupancy Mipmap Generation computes a hierarchical multi-resolution occupancy map from a 3D grid using convolutional downsampling [S1, unofficial]. It generates the hierarchy in a single compute pass using array primitives [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `mat`, a 3D array of shape $(X, Y, Z)$ containing density or scalar values [S1, unofficial].
- Output: `mipmap`, a list of tensors representing the occupancy hierarchy. The first element is the finest resolution, and the last is a scalar root [S1, unofficial].

**Data Structures:**
- `occupancy_mat`: A 3D float array of shape $(X, Y, Z)$ [S1, unofficial].
- `mipmap`: A list of arrays. Each level $i$ has shape $(\lceil X/2^i \rceil, \lceil Y/2^i \rceil, \lceil Z/2^i \rceil)$ [S1, unofficial].

**Steps:**
1. **Compute Levels:** Determine the number of mipmap levels based on the grid dimension $X$: $L = \lfloor \log_2(X) \rfloor$. The total number of levels is $L + 1$ (including the root) [S1, unofficial].
2. **Binary Thresholding:** Create a binary occupancy mask: $O_{x,y,z} = 1$ if $\text{mat}_{x,y,z} > 0$, else $0$ [S1, unofficial].
3. **Batch Preparation:** Convert the occupancy mask to `float32` and add batch and channel dimensions to form a 5D tensor: $\text{data} \in \mathbb{R}^{1 \times X \times Y \times Z \times 1}$ [S1, unofficial].
4. **Iterative Downsampling:** For each level $i$ from $0$ to $L-1$:
   a. **Kernel Creation:** Create a 3D kernel of ones with shape $(2^i, 2^i, 2^i, 1, 1)$ [S1, unofficial].
   b. **Strides:** Set convolution strides to $(2^i, 2^i, 2^i)$ [S1, unofficial].
   c. **Convolution:** Apply 3D convolution with 'SAME' padding [S1, unofficial].
   d. **Append:** Remove batch and channel dimensions from the result and append to `mipmap` [S1, unofficial].
   e. **Update:** Set `data` to the convolution output to feed the next iteration [G].
5. **Root Level:** Append a final scalar tensor containing the total count of occupied points: $R = \sum_{x,y,z} O_{x,y,z}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def conv3d_same(data, kernel, stride):
    """Standard 3D convolution with 'SAME' padding and given strides."""
    out_h = math.ceil(data.shape[1] / stride[0])
    out_w = math.ceil(data.shape[2] / stride[1])
    out_d = math.ceil(data.shape[3] / stride[2])
    out = [[[[[0.0]] for _ in range(out_d)] for _ in range(out_w)] for _ in range(out_h)]
    kh, kw, kd = kernel.shape[0], kernel.shape[1], kernel.shape[2]
    pad_h = max(0, (out_h - 1) * stride[0] + kh - data.shape[1])
    pad_w = max(0, (out_w - 1) * stride[1] + kw - data.shape[2])
    pad_d = max(0, (out_d - 1) * stride[2] + kd - data.shape[3])
    pad_top_h, pad_top_w, pad_top_d = pad_h // 2, pad_w // 2, pad_d // 2
    
    # Pad input
    padded = [[[[[0.0]] for _ in range(data.shape[3] + pad_d)] for _ in range(data.shape[2] + pad_w)] for _ in range(data.shape[1] + pad_h)]
    for h in range(data.shape[1]):
        for w in range(data.shape[2]):
            for d in range(data.shape[3]):
                padded[h + pad_top_h][w + pad_top_w][d + pad_top_d][0][0] = data[0][h][w][d][0]
                
    for oh in range(out_h):
        for ow in range(out_w):
            for od in range(out_d):
                h_start, w_start, d_start = oh * stride[0], ow * stride[1], od * stride[2]
                s = 0.0
                for kh_i in range(kh):
                    for kw_i in range(kw):
                        for kd_i in range(kd):
                            s += padded[h_start + kh_i][w_start + kw_i][d_start + kd_i][0][0] * kernel[kh_i][kw_i][kd_i][0][0]
                out[oh][ow][od][0][0] = s
    return out

def generate_occupancy_mipmap(mat):
    xdim = len(mat)
    levels = int(math.log2(xdim))
    occupancy_mat = [[[[1.0 if mat[x][y][z] > 0 else 0.0 for z in range(len(mat[0][0]))] for y in range(len(mat[0]))] for x in range(xdim)]]
    data = occupancy_mat
    mipmap = []
    for i in range(levels):
        k = 2**i
        kernel = [[[[[[1.0]]]] for _ in range(k)] for _ in range(k)]
        strides = (k, k, k)
        conv_out = conv3d_same(data, kernel, strides)
        # Strip batch and channel dims
        level_data = [[[conv_out[oh][ow][od][0][0] for od in range(len(conv_out[0][0]))] for ow in range(len(conv_out[0]))] for oh in range(len(conv_out))]
        mipmap.append(level_data)
        data = conv_out
    mipmap.append(sum(sum(sum(row) for row in plane) for plane in occupancy_mat))
    return mipmap
```

**Parameters:**
- `mat`: Input 3D grid array [S1, unofficial].
- `xdim`: Grid dimension in X. Used to calculate levels [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Non-Power-of-Two Dimensions:** The source uses `int(log2(xdim))`, which truncates if $X$ is not a power of 2, potentially causing misaligned levels [S1, unofficial].
- **Empty Grid:** If `mat` contains no positive values, the mipmap will consist of zeros and a root of 0 [G].
- **Precision:** The method uses `float32` for occupancy counts [S1, unofficial].

## Subtopics

### [Occupancy Grid Update](2916-occupancy-grid-update.md)
Occupancy Grid Update is a method to periodically refresh a 3D occupancy grid by querying a Neural Radiance Field (NeRF) model for density at grid voxel centers and marking voxels as occupied if the density exceeds a specified threshold. It solves the problem of accelerating ray marching by skipping empty space during training and rendering. It sets itself apart from its sibling, [Occupancy Map Generation via Ray Casting](8136-occupancy-map-generation-via-ray-casting.md), by directly evaluating the neural network's output on a regular lattice rather than casting rays through the scene to infer occupancy.

### [Occupancy Map Generation via Ray Casting](8136-occupancy-map-generation-via-ray-casting.md)
This method generates an occupancy map by counting the number of rays passing through each voxel in a 3D grid, identifying regions viewed by training cameras to initialize or refine the geometry mask.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
[S2] dehezhang2/RISE-SDF, https://github.com/dehezhang2/RISE-SDF, fetched 2026-10-27 (unofficial)

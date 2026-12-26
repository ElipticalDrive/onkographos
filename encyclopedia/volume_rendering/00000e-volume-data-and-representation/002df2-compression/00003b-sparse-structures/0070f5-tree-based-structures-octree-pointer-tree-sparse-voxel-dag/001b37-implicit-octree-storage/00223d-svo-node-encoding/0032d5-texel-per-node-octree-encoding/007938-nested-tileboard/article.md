# Nested Tileboard


## Overview
Nested Tileboard is a data structure that represents a multi-resolution octree as a rectangular texture region, enabling GPU-based volume data reconstruction and rendering without intermediate CPU transfer [S1, unofficial]. It solves the problem of efficiently storing and accessing compressed, multi-resolution volume data on the GPU by mapping the hierarchical octree structure into a 2D rectangular region using a specific flattening algorithm [S1, unofficial]. It differs from standard octree encodings by explicitly optimizing for GPU texture memory constraints and seamless integration with direct volume rendering pipelines, avoiding the need for complex CPU-side reconstruction logic [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A multi-resolution octree $T$ derived from volume data via wavelet transform and compression [S1, unofficial].
- Output: A rectangular texture region defined by top-left corner $(x, y)$ and dimensions $(N_x, N_y)$ [S1, unofficial].

**Data Structures:**
- The structure is stored in a `GL_TEXTURE_RECTANGLE_ARB` texture with 32-bit floating-point precision [S1, unofficial].
- The region $(x, y, N_x, N_y)$ represents the entire octree $T$ [S1, unofficial].
- The texture can serve as an offline frame buffer to store reconstruction results [S1, unofficial].

**Conversion Algorithm (Octree to Nested Tileboard):**
The conversion of octree $T$ to a Nested Tileboard $(x, y, N_x, N_y)$ proceeds as follows [S1, unofficial]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def flatten_octree(T, x, y, Nx, Ny, k):
    if T is None:
        return
    if T.is_leaf():
        width, height = (2 * k) ** 2, 2 * k
        # Place flattened (2k)^3 cube into (2k)^2 x 2k rectangle at (x, y)
        # Exact mapping follows source Figure 1 rules [S1, unofficial]
        return
    # Split (x, y, Nx, Ny) into 4x2 sub-regions per source Figure 2 rules [S1, unofficial]
    # The exact sub-region coordinates are computed according to the 4x2 partitioning scheme
    for i, child in enumerate(T.children):
        # Compute sub-region (sx, sy, sNx, sNy) based on Figure 2 layout [S1, unofficial]
        # Source does not specify the exact arithmetic for the 4x2 split [S1, unofficial]
        sx, sy, sNx, sNy = compute_sub_region(i, x, y, Nx, Ny)
        flatten_octree(child, sx, sy, sNx, sNy, k)

def compute_sub_region(i, x, y, Nx, Ny):
    # Returns (sx, sy, sNx, sNy) for the i-th child (0-7)
    # Exact coordinate arithmetic follows source Figure 2 [S1, unofficial]
    pass
```

**Dimension Calculation:**
If the original data is $N^3$ and the unit cube size is $(2k)^3$, assuming $N$ is a power of 2, the minimum dimensions are [S1, unofficial]:
$$ N_x \ge (2k)^2 \cdot 2^{\log_2(N/2k)} = (2k)^2 \cdot \frac{N}{2k} $$
$$ N_y \ge 2k \cdot 4^{\log_2(N/2k)} = 2k \cdot \left(\frac{N}{2k}\right)^2 $$
The paper sets $(N_x, N_y)$ to $(2k \cdot N, N^2 / 2k)$ [S1, unofficial].

**Rendering (Nested Tileboard Volume Rendering):**
This method directly renders reconstructed data from the Nested Tileboard structure [S1, unofficial].
1. Perform a depth-first traversal of the multi-resolution octree [S1, unofficial].
2. Render all leaf nodes [S1, unofficial].
3. In the fragment shader, convert 3D texture coordinates $(t_{3x}, t_{3y}, t_{3z})$ to corresponding Nested Tileboard coordinates to perform direct volume rendering [S1, unofficial].

**Coordinate Conversion for Rendering:**
The coordinate conversion steps are [S1, unofficial]:
1. Determine the slice index $s$ for a given texture coordinate $t_x$:
   $$ s = \frac{t_x - x_0}{2k} $$
2. Calculate the local coordinates $(t_x^f, t_y^f)$ within the flattened rectangle:
   $$ t_x^f = x_f + 2k \cdot s $$
   $$ t_y^f = y_f + \frac{t_y - y}{2} $$
3. For Haar wavelet reconstruction, the low-pass ($c_0$) and high-pass ($c_1$) coefficients are calculated from low ($c_L$) and high ($c_H$) frequency components:
   $$ c_0 = c_L + c_H $$
   $$ c_1 = c_L - c_H $$
4. The texture coordinates for these coefficients $(t_x^l, t_y^l)$ and $(t_x^h, t_y^h)$ are derived from the input texture coordinates $(t_x, t_y)$:
   $$ t_x^l = (t_x - s \cdot 2k) + \frac{t_y}{2}, \quad t_y^l = t_y $$
   $$ t_x^h = (t_x - s \cdot 2k) - \frac{t_y}{2}, \quad t_y^h = t_y $$
5. The final 2D texture coordinates $(t_{2x}, t_{2y})$ in the Nested Tileboard are:
   $$ t_{2x} = x + 2k \cdot t_{3x} + 2k \cdot t_{3z} \cdot 2k $$
   $$ t_{2y} = y + 2k \cdot t_{3y} $$
   where $(t_{3x}, t_{3y}, t_{3z})$ are the normalized 3D texture coordinates [S1, unofficial].

## Subtopics

### Nested Tileboard Volume Rendering
A rendering method that directly renders reconstructed data from the Nested Tileboard structure, achieving seamless connection between reconstruction and rendering without intermediate CPU transfer [S1, unofficial]. It uses depth-first traversal of the octree and converts 3D texture coordinates to Nested Tileboard coordinates in the fragment shader [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Reconstruction and rendering are performed on the GPU, avoiding CPU-GPU transfer overhead for uncompressed data [S1, unofficial]. The complexity depends on the octree traversal depth and the number of leaf nodes rendered [S1, unofficial].
- **Memory Complexity:** The structure requires a rectangular texture of size $N_x \times N_y$ [S1, unofficial]. For an $N^3$ volume with leaf size $2k$, the area is $N_x \cdot N_y = (2kN) \cdot (N^2/2k) = N^3$ texels [S1, unofficial]. The texture stores compressed wavelet coefficients rather than raw voxel data [S1, unofficial].
- **Strengths:** High compression ratio when combined with wavelet-based compression; efficient GPU-based reconstruction and rendering; seamless integration with rendering pipelines [S1, unofficial].
- **Limitations:** Requires specific GPU texture support (`GL_TEXTURE_RECTANGLE_ARB`); the flattening layout is complex and requires careful coordinate mapping [S1, unofficial].
- **When to use:** When high compression ratios are needed and the rendering pipeline is GPU-based, allowing for on-the-fly reconstruction [S1, unofficial].

## Background
Nested Tileboard was proposed by Luo Yuetong, Xue Ye, and Liu Xiaoping from the School of Computer and Information, Hefei University of Technology [S1, unofficial]. It was published in the Journal of Computer-Aided Design & Computer Graphics in 2009, based on research conducted around 2008 [S1, unofficial]. The work was supported by the National Natural Science Foundation of China and the Hefei University of Technology Doctoral Special Fund [S1, unofficial]. It builds on previous work using wavelet transforms for multi-resolution volume data compression [S1, unofficial].

## Sources
[S1] 基于GPU 的多分辨率体数据重构和渲染, https://www.jcad.cn/cn/article/pdf/preview/1c6dd3c2-aded-412d-b728-5a8f44255807.pdf, fetched 2026-10-30 (unofficial)

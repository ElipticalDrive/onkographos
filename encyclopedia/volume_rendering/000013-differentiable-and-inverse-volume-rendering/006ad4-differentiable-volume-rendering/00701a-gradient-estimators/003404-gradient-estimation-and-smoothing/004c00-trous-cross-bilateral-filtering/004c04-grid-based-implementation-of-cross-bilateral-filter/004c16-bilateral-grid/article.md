# Bilateral Grid

Also called: Bilateral Space Grid

## Overview
The Bilateral Grid method constructs a sparse 5D tensor in $(x, y, \text{luma}, \text{chroma}_1, \text{chroma}_2)$ space to facilitate efficient bilateral filtering via splatting and slicing operations [S1, unofficial]. It differs from standard bilateral filtering by operating on a pre-computed grid of values rather than computing weights on the fly, enabling high-performance inference in rendering pipelines [S1, unofficial].

## How it works
**Inputs:** Input image $I$ (RGB), spatial sigma $\sigma_s$, luma sigma $\sigma_l$, chroma sigma $\sigma_c$ [S1, unofficial].
**Outputs:** Filtered image $I_{\text{out}}$ [S1, unofficial].

**Data Structures:**
1. **Grid:** A sparse 5D tensor indexed by $(x, y, l, c_1, c_2)$ [S1, unofficial].
2. **Splat Matrix ($S$):** A sparse `csr_matrix` mapping input pixels to grid vertices [S1, unofficial].
3. **Blur Matrices:** Sparse matrices representing neighborhood connections in each of the 5 dimensions [S1, unofficial].

**Steps:**

1. **Color Conversion:** Convert the input RGB image $I$ to YUV color space: $I_{\text{yuv}} = \text{rgb2yuv}(I)$ [S1, unofficial]. Let $Y$ be the luma channel and $U, V$ be the chroma channels [S1, unofficial].
2. **Coordinate Computation:** Compute 5D coordinates for each pixel $(i, j)$ in the image [S1, unofficial].
    * Spatial coordinates: $x_{\text{coord}} = i / \sigma_s$, $y_{\text{coord}} = j / \sigma_s$ [S1, unofficial].
    * Color coordinates: $l_{\text{coord}} = Y[i,j] / \sigma_l$, $c_{1,\text{coord}} = U[i,j] / \sigma_c$, $c_{2,\text{coord}} = V[i,j] / \sigma_c$ [S1, unofficial].
    * Stack these into a coordinate vector $p_{ijk} = [x_{\text{coord}}, y_{\text{coord}}, l_{\text{coord}}, c_{1,\text{coord}}, c_{2,\text{coord}}]^T$ [S1, unofficial].
3. **Grid Construction (Splatting):** Quantize the continuous coordinates to discrete grid indices [S1, unofficial]. Construct the splat matrix $S$ using indices and `arange(npixels)` to map pixels to vertices [S1, unofficial].
4. **Filtering (Blurring):** For each dimension $d$, create a blur matrix by adding connections to neighbors at offset $+1$ and $-1$ in that dimension [S1, unofficial]. Use a validity check to ensure neighbor hashes are within grid bounds [S1, unofficial]. The filtering operation is performed in the grid domain [S1, unofficial].
5. **Splat:** Project input data to the grid: $y = S \cdot x$ [S1, unofficial].
6. **Slice:** Project the filtered grid data back to the image space: $I_{\text{out}} = S^T \cdot y$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.sparse import csr_matrix

def bilateral_grid(im, sigma_s=32, sigma_l=8, sigma_c=8):
    """
    Applies bilateral filtering using the Bilateral Grid method.
    
    Args:
        im: Input image array of shape (H, W, 3) in RGB.
        sigma_s: Spatial sigma for grid coordinate scaling.
        sigma_l: Luma sigma for grid coordinate scaling.
        sigma_c: Chroma sigma for grid coordinate scaling.
        
    Returns:
        Filtered image array of shape (H, W, 3).
    """
    # 1. Convert to YUV
    im_yuv = rgb2yuv(im)
    H, W, _ = im.shape
    npixels = H * W

    # 2. Compute 5D coordinates
    x_coords = np.arange(W).astype(np.float32) / sigma_s
    y_coords = np.arange(H).astype(np.float32) / sigma_s
    luma_coords = im_yuv[..., 0].flatten().astype(np.float32) / sigma_l
    chroma1_coords = im_yuv[..., 1].flatten().astype(np.float32) / sigma_c
    chroma2_coords = im_yuv[..., 2].flatten().astype(np.float32) / sigma_c

    coords = np.stack([
        np.repeat(x_coords, H),
        np.tile(y_coords, W),
        luma_coords,
        chroma1_coords,
        chroma2_coords
    ], axis=1)

    # Quantize to grid indices
    grid_indices = np.floor(coords).astype(np.int32)
    grid_shape = np.max(grid_indices, axis=0) + 1
    num_vertices = int(np.prod(grid_shape))

    # 3. Construct splat matrix S
    linear_indices = np.ravel_multi_index(grid_indices.T, grid_shape)
    data = np.ones(npixels, dtype=np.float32)
    S = csr_matrix((data, (linear_indices, np.arange(npixels))),
                   shape=(num_vertices, npixels))

    # 4. Construct blur matrices for each dimension
    blur_matrices = []
    for d in range(5):
        dim_size = grid_shape[d]
        rows, cols, vals = [], [], []
        for i in range(dim_size):
            # Self
            rows.append(i); cols.append(i); vals.append(1.0)
            # Neighbor +1
            if i + 1 < dim_size:
                rows.append(i); cols.append(i + 1); vals.append(1.0)
                rows.append(i + 1); cols.append(i); vals.append(1.0)
        blur_matrices.append(csr_matrix((vals, (rows, cols)), shape=(dim_size, dim_size)))

    # 5. Splat input to grid
    input_data = im.reshape(npixels, 3).astype(np.float32)
    grid_data = S.dot(input_data)

    # 6. Apply blur in grid space
    # Reshape grid_data to 5D tensor and apply 1D blurs sequentially
    grid_tensor = grid_data.reshape(grid_shape + (3,))
    for d in range(5):
        # Move axis d to front, apply 1D blur, move back
        grid_tensor = np.moveaxis(grid_tensor, d, 0)
        grid_tensor = np.einsum('ij,ajk->aik', blur_matrices[d], grid_tensor)
        grid_tensor = np.moveaxis(grid_tensor, 0, d)
    grid_data_blurred = grid_tensor.reshape(-1, 3)

    # 7. Slice back to image space
    output_data = S.T.dot(grid_data_blurred)
    return output_data.reshape(H, W, 3)

def rgb2yuv(rgb):
    """Convert RGB to YUV."""
    m = np.array([[0.299, 0.587, 0.114],
                  [-0.14713, -0.28886, 0.436],
                  [0.615, -0.51499, -0.10001]])
    return np.dot(rgb.reshape(-1, 3), m.T).reshape(rgb.shape)
```

**Parameters:**
*   `sigma_s`: Spatial sigma for grid coordinate scaling. Default value: 32 [S1, unofficial].
*   `sigma_l`: Luma sigma for grid coordinate scaling. Default value: 8 [S1, unofficial].
*   `sigma_c`: Chroma sigma for grid coordinate scaling. Default value: 8 [S1, unofficial].

**Edge Cases and Pitfalls:** Not given in the sources [S1, unofficial].

## Subtopics

### Bilateral Solver
The Bilateral Solver extends the Bilateral Grid by solving for an output image $\hat{x}$ that balances fidelity to the input $x$ (weighted by $w$) and smoothness in bilateral space, using conjugate gradient optimization [S1, unofficial].

**Steps:**
1.  **Initialize:** Call `bistochastize(grid)` to get diagonal matrices $D_n, D_m$ [S1, unofficial].
2.  **Construct Smoothness Matrix:**
    $$ A_{\text{smooth}} = D_m - D_n \cdot \text{grid.blur}(D_n) $$
3.  **Construct Data Matrix:**
    *   Splat weights $w$ to get $w_{\text{splat}}$ [S1, unofficial].
    *   Create diagonal matrix from $w_{\text{splat}}[:, 0]$ [S1, unofficial].
    $$ A_{\text{data}} = \text{diag}(w_{\text{splat}}[:, 0]) $$
4.  **Construct Total Matrix:**
    $$ A = \lambda A_{\text{smooth}} + A_{\text{data}} $$
5.  **Construct Right-Hand Side:**
    *   Splat $x \cdot w$ to get $b$ [S1, unofficial].
6.  **Construct Jacobi Preconditioner:**
    *   Compute $A_{\text{diag}} = \max(A.\text{diagonal}(), A_{\text{diag\_min}})$ [S1, unofficial].
    *   $M = \text{diags}(1 / A_{\text{diag}}, 0)$ [S1, unofficial].
7.  **Initialize Solution:**
    $$ y_0 = \frac{\text{grid.splat}(x \cdot w)}{w_{\text{splat}} + 10^{-10}} $$
8.  **Solve:**
    *   For each channel $d$, use conjugate gradient (CG) to solve $A y = b[..., d]$ with preconditioner $M$, initial guess $y_0[..., d]$, tolerance `cg_tol`, and max iterations `cg_maxiter` [S1, unofficial]. Store result in $y_{\text{hat}}[..., d]$ [S1, unofficial].
9.  **Slice Result:**
    *   Return $\text{grid.slice}(y_{\text{hat}})$ [S1, unofficial].

**Parameters:**
*   `lam`: Strength of the smoothness parameter. Default value: 128 [S1, unofficial].
*   `A_diag_min`: Minimum value for diagonal of $A$ in Jacobi preconditioner. Default value: $10^{-5}$ [S1, unofficial].
*   `cg_tol`: Tolerance for conjugate gradient convergence. Default value: $10^{-5}$ [S1, unofficial].
*   `cg_maxiter`: Maximum number of PCG iterations. Default value: 25 [S1, unofficial].

## Operating characteristics
Not given in the sources [S1, unofficial].

## Background
The Bilateral Grid method was introduced as a way to efficiently implement bilateral filtering by lifting the data into a higher-dimensional space [S1, unofficial].

## Sources
[S1] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)

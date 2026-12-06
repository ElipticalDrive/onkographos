# GEMM-GS Blending

Also called: GEMM-compatible Blending, Intra-Tile Coordinate Transformation

## Overview
GEMM-GS is a rendering optimization for 3D Gaussian Splatting (3DGS) that reformulates the opacity computation into a General Matrix Multiplication (GEMM) compatible dot-product form to leverage GPU Tensor Cores [S1]. It addresses the low compute efficiency of standard element-wise quadratic evaluations in the blending stage by exploiting intra-tile relative coordinates to transform quadratic power terms into linear dot products [S1]. Unlike [Warp-Level Culling for Efficient Blending in 3D Gaussian Splatting](12278-warp-level-culling-for-efficient-blending-in-3d-gaussian-spl.md), which focuses on geometric culling to reduce the number of blending operations, GEMM-GS accelerates the remaining blending computations themselves [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of sorted 3D Gaussians overlapping with the current image tile, tile dimensions (16×16 pixels), and batch size (256 Gaussians) [S1].
*   **Output:** Rendered color values for all pixels in the tile [S1].

**Data Structures:**
*   **Reference Pixel ($p_c$):** A fixed pixel within the tile, typically the center, with coordinates $(x_c, y_c)$ [S1].
*   **Intra-tile Relative Coordinates ($\bar{x}_{p_j}, \bar{y}_{p_j}$):** For any pixel $p_j$ in the tile, defined such that $(x_{p_j}, y_{p_j}) = (x_c - \bar{x}_{p_j}, y_c - \bar{y}_{p_j})$ [S1]. These are constant for all tiles and precomputed offline [S1].
*   **Gaussian Offset ($\hat{x}_{g_i}, \hat{y}_{g_i}$):** The difference between the Gaussian's projected center and the reference pixel: $\hat{x}_{g_i} = x_{g_i} - x_c$, $\hat{y}_{g_i} = y_{g_i} - y_c$ [S1].
*   **Gaussian Vector ($\hat{v}_{g_i}$):** A 6-dimensional vector per Gaussian [S1].
*   **Pixel Vector ($\hat{v}_{p_j}$):** A 6-dimensional vector per pixel [S1].
*   **Matrix $M_g$:** Dimensions $B \times 6$, where $B$ is the batch size (e.g., 256) [S1]. Rows are $\hat{v}_{g_i}^T$ [S1].
*   **Matrix $M_p$:** Dimensions $P \times 6$, where $P$ is the number of pixels in the tile (e.g., 256) [S1]. Rows are $\hat{v}_{p_j}^T$ [S1]. This matrix is identical across all tiles and stored in global memory for reuse [S1].
*   **Matrix $M_{power}$:** Dimensions $B \times P$ [S1]. Result of the dot-product computation between $M_g$ and $M_p$ [S1].

**Formulas:**
The opacity $\alpha_{ij}$ for Gaussian $g_i$ at pixel $p_j$ is:
$$ \alpha_{ij} = o_i \times \exp\left(-\frac{1}{2} \mathbf{x}_{g_i}^T \Sigma_i^{-1} \mathbf{x}_{g_i}\right) $$
where $\mathbf{x}_{g_i} = [\Delta x_{ij} \ \Delta y_{ij}]^T$ is the vector from the Gaussian center to the pixel, and $\Sigma_i^{-1} = \begin{bmatrix} A_i & B_i \\ B_i & C_i \end{bmatrix}$ is the inverse covariance matrix [S1].

The exponent term (power) is expanded as:
$$ power_{ij} = -\frac{1}{2} A_i \Delta x_{ij}^2 - B_i \Delta x_{ij} \Delta y_{ij} - \frac{1}{2} C_i \Delta y_{ij}^2 $$
[S1]

By substituting $\Delta x_{ij} = \hat{x}_{g_i} + \bar{x}_{p_j}$ and $\Delta y_{ij} = \hat{y}_{g_i} + \bar{y}_{p_j}$, the power term is transformed into a dot product:
$$ power_{ij} = \hat{v}_{g_i} \cdot \hat{v}_{p_j} $$
[S1]

The components of $\hat{v}_{g_i}$ are:
$$ \hat{v}_{g_i} = \left[ -\frac{1}{2}A_i, -\frac{1}{2}C_i, -B_i, -A_i\hat{x}_{g_i} - B_i\hat{y}_{g_i}, -C_i\hat{y}_{g_i} - B_i\hat{x}_{g_i}, -\frac{1}{2}A_i\hat{x}_{g_i}^2 - \frac{1}{2}C_i\hat{y}_{g_i}^2 - B_i\hat{x}_{g_i}\hat{y}_{g_i} \right] $$
[S1]

The components of $\hat{v}_{p_j}$ are derived from the factorization of the quadratic form:
$$ \hat{v}_{p_j} = \left[ -\frac{1}{2}\bar{x}_{p_j}^2, -\frac{1}{2}\bar{y}_{p_j}^2, -\bar{x}_{p_j}\bar{y}_{p_j}, \bar{x}_{p_j}, \bar{y}_{p_j}, 1 \right]^T $$
[S1]

**Parameters:**
*   Tile size: 16×16 pixels (256 pixels total) [S1].
*   Batch size: 256 Gaussians [S1].
*   Thread block size: 256 threads (8 warps) [S1].

**Steps:**
1.  **Precomputation:** Offline, compute $\hat{v}_{p_j}$ for all 256 pixels in a 16×16 tile relative to the center reference pixel [S1].
2.  **Stage 1 (Load Indices):** Load Gaussian indices for the current batch into shared memory [S1].
3.  **Stage 2 (Fetch Attributes):** Fetch Gaussian attributes (projected coordinates, covariance parameters $A_i, B_i, C_i$, opacity $o_i$, color) from global memory [S1]. Compute $\hat{x}_{g_i}, \hat{y}_{g_i}$ and construct $\hat{v}_{g_i}$ for each Gaussian in the batch [S1].
4.  **Stage 3 (GEMM and Rendering):**
    *   Perform matrix multiplication $M_{power} = M_g \cdot M_p$ [S1].
    *   Due to limited shared memory, use a mini-batch design [S1].
    *   Execute this via four rounds of warp-level `mma(m16n8k8)` PTX instructions [S1].
    *   Compute opacity: $\alpha_{ij} = o_i \times \exp(M_{power}[i][j])$ [S1].
    *   Apply $\alpha$-skipping if $\alpha_{ij} \le 1/255$ [S1].
    *   Perform alpha blending accumulation with early termination if transmittance $T_j \le 0$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_pixel_vectors(tile_size=16):
    """Precompute M_p for a tile. Returns a (256, 6) array."""
    M_p = []
    half = tile_size // 2
    for dy in range(tile_size):
        for dx in range(tile_size):
            x_bar = dx - half
            y_bar = dy - half
            v_p = [
                -0.5 * x_bar**2,
                -0.5 * y_bar**2,
                -x_bar * y_bar,
                x_bar,
                y_bar,
                1.0
            ]
            M_p.append(v_p)
    return M_p

def gemm_gs_blend(gaussian_list, tile_ref_center, M_p_global):
    """
    gaussian_list: List of sorted Gaussians overlapping the tile.
    tile_ref_center: (x_c, y_c) of the reference pixel.
    M_p_global: Precomputed (256, 6) matrix of pixel vectors.
    """
    x_c, y_c = tile_ref_center
    batch_size = 256
    tile_pixels = 256

    # Stage 1: Load indices into shared memory (IBuffer)
    # [G] Standard async memory copy from global to shared memory

    # Stage 2: Fetch attributes and construct M_g
    M_g = []
    for i in range(batch_size):
        g = gaussian_list[i]
        x_hat = g.x_proj - x_c
        y_hat = g.y_proj - y_c
        v_g = [
            -0.5 * g.A,
            -0.5 * g.C,
            -g.B,
            -g.A * x_hat - g.B * y_hat,
            -g.C * y_hat - g.B * x_hat,
            -0.5 * g.A * x_hat**2 - 0.5 * g.C * y_hat**2 - g.B * x_hat * y_hat
        ]
        M_g.append(v_g)

    # Stage 3: GEMM and Rendering
    # Mini-batch design due to shared memory limits [S1]
    # Multiply 16x8 submatrices of M_g with M_p using warp-level mma(m16n8k8) PTX instructions [S1]
    # A thread block of 8 warps makes 32 warp-level calls to complete m256n16k8 [S1]
    # Compute dot products explicitly to match M_power[i][j] = v_g_i . v_p_j
    M_power = [[sum(M_g[i][k] * M_p_global[j][k] for k in range(6)) for j in range(tile_pixels)] for i in range(batch_size)]

    # Volume rendering per pixel
    for j in range(tile_pixels):
        T_j = 1.0
        C_j = [0.0, 0.0, 0.0]
        for i in range(batch_size):
            power = M_power[i][j]
            alpha = gaussian_list[i].opacity * math.exp(power)

            if alpha <= 1.0 / 255.0:
                continue

            C_j[0] += alpha * T_j * gaussian_list[i].color[0]
            C_j[1] += alpha * T_j * gaussian_list[i].color[1]
            C_j[2] += alpha * T_j * gaussian_list[i].color[2]
            T_j *= (1.0 - alpha)

            if T_j <= 0.0:
                break
        # [G] Store C_j to frame buffer
```

**Edge Cases and Pitfalls:**
*   **Shared Memory Limits:** The mini-batch design (16×8 submatrices) is required due to limited shared memory [S1].
*   **Boundary Conditions:** Handling tiles at image boundaries requires padding or special handling not given in the sources [S1].

## Operating characteristics
*   **Time Complexity:** The core blending operation is reduced to GEMM, which is highly optimized on Tensor Cores [S1]. The complexity is dominated by the matrix multiplication $O(B \cdot P \cdot 6)$ per batch, where $B$ is batch size and $P$ is pixels per tile [S1].
*   **Memory Complexity:** Requires storage for $M_p$ (256×6 floats) in global memory, plus shared memory for double-buffered indices, features, and $M_g$ [S1].
*   **Measured Performance:** On NVIDIA A100, GEMM-GS achieves a 1.42× speedup over vanilla 3DGS [S1]. On H100, it achieves a 1.37× speedup [S1]. It provides an average 1.19× speedup over FlashGS, 1.42× over StopThePop, and 1.50× over SpeedySplat on A100 [S1].
*   **Strengths:** High utilization of GPU Tensor Cores; efficient memory hierarchy usage via double buffering and warp-level synchronization [S1].
*   **Limitations:** Requires fixed tile and batch sizes for optimal performance; relies on specific PTX instructions for warp-level GEMM [S1].
*   **When to use:** When rendering 3DGS on modern NVIDIA GPUs with Tensor Cores and high throughput is required [S1].
*   **When not to use:** On hardware without Tensor Cores or warp-level MMA support [S1].

## Background
GEMM-GS was introduced in the paper "GEMM-GS: Accelerating 3D Gaussian Splatting on Tensor Cores with GEMM-Compatible Blending" by Haomin Li, Bowen Zhu, Fangxin Liu, et al., published in DAC ’26 (July 26–29, 2026, Long Beach, CA, USA) [S1]. The work addresses the computational bottleneck of the blending stage in 3DGS, which traditionally uses element-wise quadratic calculations that do not map efficiently to GPU hardware [S1].

## Sources
[S1] GEMM-GS: Accelerating 3D Gaussian Splatting on Tensor Cores with GEMM-Compatible Blending, https://doi.org/10.1145/3770743.3803899, fetched 2026-10-28

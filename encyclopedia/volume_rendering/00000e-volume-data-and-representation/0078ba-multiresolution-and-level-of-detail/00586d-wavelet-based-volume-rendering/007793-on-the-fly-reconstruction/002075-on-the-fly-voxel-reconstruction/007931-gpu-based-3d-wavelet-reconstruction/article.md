# GPU-based 3D Wavelet Reconstruction
Also called: Nested Tileboard Wavelet Reconstruction
## Overview
A method to reconstruct volume data from compressed wavelet coefficients directly on the GPU using fragment shaders, avoiding CPU reconstruction [S1, unofficial]. It sets itself apart by decomposing the 3D reconstruction into two distinct stages: a 2D reconstruction in the X and Y directions, followed by a 1D reconstruction in the Z direction, utilizing specific "Nested Tileboard" texture layouts to manage intermediate data and parent coefficient access [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** Compressed wavelet coefficients (after Vector Quantization decoding) stored in textures, specifically high-frequency coefficients ($c_{HL}, c_{LH}, c_{HH}$) and low-frequency parent coefficients ($c_{LL}$) [S1, unofficial].
*   **Output:** Reconstructed voxel values in a 3D volume [S1, unofficial].

**Data Structures:**
Two 2D texture arrays, referred to as Nested Tileboards, are used to store intermediate and final reconstruction results [S1, unofficial]:
1.  **$XY\_Nested\_Tileboard$**: Stores the results of the 2D reconstruction (intermediate data) and provides low-pass wavelet coefficients as input for the subsequent 1D reconstruction [S1, unofficial].
2.  **$Z\_Nested\_Tileboard$**: Stores the results of the 1D reconstruction (final output) and provides wavelet coefficients as input for the 2D reconstruction step [S1, unofficial].

**Parameters:**
*   $N$: Original data dimension (assumed to be a power of 2, $N^3$) [S1, unofficial].
*   $k$: Level of the current node in the wavelet tree [S1, unofficial].
*   $2^k$: Side length of the cubic block being reconstructed [S1, unofficial].
*   $N_x, N_y$: Dimensions of the Nested Tileboard textures, set to $N \times N$ to support the highest resolution [S1, unofficial].

**Algorithm Steps:**
The 3D reconstruction is performed in two steps using fragment shaders [S1, unofficial]:

1.  **2D Wavelet Reconstruction (X and Y directions):**
    *   Executed by the `XY_Reconstruction` fragment program [S1, unofficial].
    *   The main program renders a proxy quad for each node [S1, unofficial]. The quad vertices are $(x, y, x + 2^k, y + 2^k)$, where $(x, y)$ is the top-left corner of the node in the $Z\_Nested\_Tileboard$ [S1, unofficial].
    *   The fragment program calculates texture coordinates to fetch $c_{LL}$ from the $Z\_Nested\_Tileboard$ [S1, unofficial].
    *   **Coordinate Calculation:**
        *   Let $(tx, ty)$ be the current texture coordinate in the $Z\_Nested\_Tileboard$ [S1, unofficial].
        *   Let $(x, y)$ be the top-left corner of the current node [S1, unofficial].
        *   Let $(x_f, y_f)$ be the top-left corner of the parent node [S1, unofficial].
        *   Step 1: Determine the slice index $s = (tx - x_0) / 2^k$ [S1, unofficial].
        *   Step 2: Calculate the parent texture coordinates $(tx_f, ty_f)$ for $c_{LL}$:
            $$tx_f = x_f + 2^k \times s$$
            $$ty_f = y_f + \frac{(ty - y)}{2} - 2^k \times s$$
            [S1, unofficial]
    *   The fragment program computes the 2D Haar inverse transform:
        $$c_{00} = c_{LL} + c_{HL} + c_{LH} + c_{HH}$$
        $$c_{01} = c_{LL} - c_{HL} + c_{LH} - c_{HH}$$
        $$c_{10} = c_{LL} + c_{HL} - c_{LH} - c_{HH}$$
        $$c_{11} = c_{LL} - c_{HL} - c_{LH} + c_{HH}$$
        Where $c_{HL}, c_{LH}, c_{HH}$ are obtained via VQ decoding [S1, unofficial].

2.  **1D Wavelet Reconstruction (Z direction):**
    *   Executed by the `Z_Reconstruction` fragment program [S1, unofficial].
    *   It takes the output of the 2D reconstruction (stored in $XY\_Nested\_Tileboard$) and reconstructs along Z [S1, unofficial].
    *   **Coordinate Calculation:**
        *   Let $(tx, ty)$ be the current texture coordinate in the $XY\_Nested\_Tileboard$ [S1, unofficial].
        *   Let $(x, y)$ be the top-left corner of the current node [S1, unofficial].
        *   Let $(x_f, y_f)$ be the top-left corner of the parent node [S1, unofficial].
        *   Step 1: Determine the slice index $s = (tx - x_0) / 2^k$ [S1, unofficial].
        *   Step 2: Calculate coordinates for $c_L$ and $c_H$ in the $XY\_Nested\_Tileboard$:
            $$tx_l = (tx - s \cdot 2^k) + \frac{s}{2} + k \cdot 2^k$$
            $$tx_h = tx - s \cdot 2^k + \frac{s}{2}$$
            $$ty_l = ty$$
            $$ty_h = ty$$
            [S1, unofficial]
    *   The program also converts normalized 3D texture coordinates $(t3x, t3y, t3z)$ to 2D coordinates for the Nested Tileboard:
        $$t2x = x + 2^k \cdot t3x + 2^k \cdot t3z$$
        $$t2y = y + 2^k \cdot t3y$$
        [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_sample(texture, u, v):
    # Standard hardware texture sampling operation [G]
    return texture[u, v]

def xy_reconstruction_fragment(tx, ty, x, y, xf, yf, cHL, cLH, cHH, k, x0, Z_Nested_Tileboard):
    """
    Performs 2D Haar wavelet reconstruction in X and Y directions.
    tx, ty: Current texture coordinates in Z_Nested_Tileboard.
    x, y: Top-left corner of the current node in Z_Nested_Tileboard.
    xf, yf: Top-left corner of the parent node in Z_Nested_Tileboard.
    cHL, cLH, cHH: High-frequency wavelet coefficients (from VQ decoding).
    k: Wavelet tree level.
    x0: Base coordinate origin.
    Z_Nested_Tileboard: Texture storing intermediate 2D reconstruction results.
    Returns: Reconstructed 2D block values.
    """
    s = (tx - x0) / (2 ** k)
    tx_f = xf + (2 ** k) * s
    ty_f = yf + (ty - y) / 2 - (2 ** k) * s
    cLL = texture_sample(Z_Nested_Tileboard, tx_f, ty_f)
    c00 = cLL + cHL + cLH + cHH
    c01 = cLL - cHL + cLH - cHH
    c10 = cLL + cHL - cLH - cHH
    c11 = cLL - cHL - cLH + cHH
    return [c00, c01, c10, c11]

def z_reconstruction_fragment(tx, ty, x, y, xf, yf, k, x0, XY_Nested_Tileboard):
    """
    Performs 1D Haar wavelet reconstruction in Z direction.
    tx, ty: Current texture coordinates in XY_Nested_Tileboard.
    x, y: Top-left corner of the current node in XY_Nested_Tileboard.
    xf, yf: Top-left corner of the parent node in XY_Nested_Tileboard.
    k: Wavelet tree level.
    x0: Base coordinate origin.
    XY_Nested_Tileboard: Texture storing final 1D reconstruction results.
    Returns: Reconstructed 3D voxel values.
    """
    s = (tx - x0) / (2 ** k)
    tx_l = (tx - s * (2 ** k)) + s / 2 + k * (2 ** k)
    tx_h = tx - s * (2 ** k) + s / 2
    ty_l = ty
    ty_h = ty
    cL = texture_sample(XY_Nested_Tileboard, tx_l, ty_l)
    cH = texture_sample(XY_Nested_Tileboard, tx_h, ty_h)
    v0 = cL + cH
    v1 = cL - cH
    return [v0, v1]
```

**Edge Cases and Pitfalls:**
*   **Precision:** Not given in the sources [S1, unofficial].
*   **Boundaries:** Not given in the sources [S1, unofficial].
*   **VQ Decoding:** The method assumes VQ decoding is completed prior to reconstruction [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Requires two Nested Tileboard textures ($XY\_Nested\_Tileboard$ and $Z\_Nested\_Tileboard$) of size $N_x \times N_y$ [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Leverages GPU parallelism for reconstruction; avoids CPU-GPU data transfer for reconstruction; suitable for large volumes that exceed texture memory [S1, unofficial].
*   **Limitations:** Relies on VQ decoding [S1, unofficial].
*   **When to use:** When rendering large compressed volume data on GPU with limited texture memory [S1, unofficial].
*   **When not:** Not given in the sources [S1, unofficial].

## Background
Originated from research on GPU-based multiresolution volume data reconstruction and rendering [S1, unofficial]. The method was proposed to address the challenges of large data sizes and slow rendering speeds in direct volume rendering by performing reconstruction on the GPU using fragment shaders [S1, unofficial]. It builds on the concept of Nested Tileboards for managing wavelet coefficients [S1, unofficial].

## Sources
[S1] 基于GPU 的多分辨率体数据重构和渲染, https://www.jcad.cn/cn/article/pdf/preview/1c6dd3c2-aded-412d-b728-5a8f44255807.pdf, fetched 2026-10-30 (unofficial)

# Tiny NeRF

Also called: TinyNeRF-S, TinyNeRF-w/o block, TinyNeRF-w/o fine tuning

## Overview
Tiny NeRF is a method for compressing voxel-based neural radiance fields by transforming voxel grids into the frequency domain via block-wise Discrete Cosine Transformation (DCT), pruning redundant coefficients, and quantizing the remaining values to low-bit integers [S3]. It addresses the high storage demand of voxel grid NeRFs (such as DVGO) by reducing model size by over 100x with minimal degradation in rendering quality or speed [S3]. Unlike standard spatial pruning which is limited by foreground-background ratios, Tiny NeRF exploits frequency-domain sparsity to achieve higher compression rates [S3].

## How it works
Tiny NeRF operates on voxel grid representations of the scene (density and feature grids) rather than the MLP parameters directly [S3]. The method consists of three stages: frequency domain transformation via block-wise DCT, pruning, and quantization [S3]. Fine-tuning (pruning-aware and quantization-aware training) is optional [S3].

### Inputs and Outputs
- **Input**: Original voxel grids $\mathcal{V} \in \mathbb{R}^{C \times N_x \times N_y \times N_z}$, where $C$ is the feature dimension (e.g., density + features) and $N_x, N_y, N_z$ are the grid resolutions [S3].
- **Output**: Compressed representation consisting of pruned and quantized DCT coefficients, a global scaling factor $\alpha$, and a sparsity mask [S3].

### Data Structures
The method processes grids divided into blocks [S3].
- **Original Grid**: $\mathcal{V} \in \mathbb{R}^{C \times N_x \times N_y \times N_z}$ [S3].
- **Block Structure**: The grid is divided into blocks of size $C \times B_x \times B_y \times B_z$ [S3].
- **DCT Coefficients Grid**: $\bar{\mathcal{V}} \in \mathbb{R}^{C \times B_x \times B_y \times B_z}$ per block [S3].
- **Quantized Coefficients**: $\bar{\mathcal{V}}_Q$, containing low-bit integers [S3].
- **Scaling Factor**: $\alpha \in \mathbb{R}$, a single floating-point scalar [S3].

### Parameters
- **Block Size**: $B_x \times B_y \times B_z$ [S3]. Default is $4 \times 4 \times 4$ [S3]. Small block sizes are recommended to mitigate numerical errors from limited floating-point precision, but the method is not sensitive to the exact choice as long as the block size is relatively small [S3].
- **Pruning Ratio**: The ratio of non-zero elements retained after pruning [S3]. Typical values tested: 0.3, 0.15 for density; 0.03, 0.015 for features [S3].
- **Quantization Bit Width**: Bit widths tested: 4, 8, 16 [S3].
- **Grid Resolution**: $160^3$ for all scenes in the cited experiments [S3].
- **Optimization Iterations**: Total 20,000 iterations [S3].
- **Batch Size**: 8,192 camera rays per batch [S3].

### Steps

1.  **Block-wise DCT Transformation**:
    Divide the original voxel grid $\mathcal{V}$ into blocks of size $C \times B_x \times B_y \times B_z$ [S3]. Apply the 3D Discrete Cosine Transformation to each block independently to obtain coefficients $\bar{\mathcal{V}}$ [S3].

    The DCT for a block is defined as:
    $$ \bar{\mathcal{V}}_{c,i,j,k} = \sum_{x,y,z} \frac{u_i u_j u_k}{\sqrt{B_x B_y B_z}} \mathcal{V}_{c,x,y,z} \times \cos\left(\frac{\pi}{B_x} i(x + \frac{1}{2})\right) \cos\left(\frac{\pi}{B_y} j(y + \frac{1}{2})\right) \cos\left(\frac{\pi}{B_z} k(z + \frac{1}{2})\right) $$
    where $x, y, z$ and $i, j, k$ span from $[1, 1, 1]$ to $[B_x, B_y, B_z]$, and $u_i$ is $1$ at $i=0$ and $\sqrt{2}$ otherwise [S3].

2.  **Pruning**:
    Sort the DCT coefficients in each block in descending order according to their absolute values [S3]. Retain only the top $K$ coefficients, where $K$ is determined by the pruning ratio [S3]. Set all other coefficients to zero to obtain the pruned coefficients $\bar{\mathcal{V}}_P$ [S3].

3.  **Quantization Initialization**:
    Approximate the scaling factor $\alpha$ and the quantized coefficients $\bar{\mathcal{V}}_Q$ by iteratively solving:
    $$ \bar{\mathcal{V}}_Q = \text{clip}\left(\left[\frac{\bar{\mathcal{V}}_P}{\alpha}\right], Q_{min}, Q_{max}\right) $$
    $$ \alpha = \frac{\langle \bar{\mathcal{V}}_P, \bar{\mathcal{V}}_Q \rangle}{\langle \bar{\mathcal{V}}_Q, \bar{\mathcal{V}}_Q \rangle} $$
    where $[\cdot]$ is the round operator, $\langle \cdot, \cdot \rangle$ is the inner product (sum of element-wise multiplication), and $Q_{min}, Q_{max}$ are the bounds for $b$-bit quantization: $Q_{min} = -2^{b-1}$, $Q_{max} = 2^{b-1} - 1$ [S3].

4.  **Pruning-Aware Training (Optional Fine-Tuning)**:
    If fine-tuning is enabled, begin with common training for 5,000 iterations [S3]. Then, enable pruning-aware training. During this phase, recover the grid $\mathcal{V}_P = \text{IDCT}(\bar{\mathcal{V}}_P)$ and render rays [S3]. Compute gradients with respect to the original grid $\mathcal{V}$ using the Straight-Through Estimator (STE):
    $$ \frac{\partial \mathcal{L}}{\partial \mathcal{V}} \approx \frac{\partial \mathcal{L}}{\partial \mathcal{V}_P} $$
    This phase lasts until 12,000 iterations [S3].

5.  **Quantization-Aware Training (Optional Fine-Tuning)**:
    Enable quantization-aware training. Freeze $\alpha$ [S3]. Refine the learnable voxels $\mathcal{V}$ [S3]. Compute $\bar{\mathcal{V}}_Q$ using the initialization equation [S3]. Recover the grid $\mathcal{V}_Q = \text{IDCT}(\alpha \bar{\mathcal{V}}_Q)$ and render rays [S3]. Approximate gradients using STE:
    $$ \frac{\partial \mathcal{L}}{\partial \mathcal{V}} \approx \frac{\partial \mathcal{L}}{\partial \mathcal{V}_Q} $$
    Continue until the total 20,000 iterations are complete [S3].

6.  **Inference**:
    Recover the original grid values from the compressed data using the Inverse Discrete Cosine Transformation (IDCT):
    $$ \mathcal{V}_{c,x,y,z} = \sum_{i,j,k} \frac{u_i u_j u_k}{\sqrt{B_x B_y B_z}} \bar{\mathcal{V}}_{c,i,j,k} \times \cos\left(\frac{\pi}{B_x} i(x + \frac{1}{2})\right) \cos\left(\frac{\pi}{B_y} j(y + \frac{1}{2})\right) \cos\left(\frac{\pi}{B_z} k(z + \frac{1}{2})\right) $$
    Perform standard volume rendering on the recovered grid [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import scipy.fft

def apply_blockwise_dct(grid, block_size):
    """
    Applies block-wise 3D DCT to a voxel grid.
    grid: numpy array of shape (C, N_x, N_y, N_z)
    block_size: tuple (B_x, B_y, B_z)
    Returns: numpy array of DCT coefficients
    """
    C, N_x, N_y, N_z = grid.shape
    B_x, B_y, B_z = block_size
    # Reshape grid into blocks
    grid_reshaped = grid.reshape(C, N_x//B_x, B_x, N_y//B_y, B_y, N_z//B_z, B_z)
    # Permute to group block dimensions: (C, N_x//B_x, N_y//B_y, N_z//B_z, B_x, B_y, B_z)
    grid_reshaped = grid_reshaped.transpose(0, 1, 3, 5, 2, 4, 6)
    # Flatten block dimensions to apply DCT per block
    num_blocks = (N_x//B_x) * (N_y//B_y) * (N_z//B_z)
    grid_blocks = grid_reshaped.reshape(C * num_blocks, B_x, B_y, B_z)
    
    # Apply 3D DCT to each block
    dct_blocks = scipy.fft.dctn(grid_blocks, type=2, axes=(0, 1, 2))
    
    return dct_blocks

def apply_blockwise_idct(dct_blocks, original_shape, block_size):
    """
    Applies block-wise 3D IDCT to recover voxel grid.
    dct_blocks: numpy array of DCT coefficients
    original_shape: tuple (C, N_x, N_y, N_z)
    block_size: tuple (B_x, B_y, B_z)
    Returns: numpy array of voxel grid
    """
    C, N_x, N_y, N_z = original_shape
    B_x, B_y, B_z = block_size
    num_blocks = (N_x//B_x) * (N_y//B_y) * (N_z//B_z)
    
    # Reshape to (C, num_blocks, B_x, B_y, B_z)
    dct_blocks = dct_blocks.reshape(C, num_blocks, B_x, B_y, B_z)
    
    # Apply 3D IDCT to each block
    idct_blocks = scipy.fft.idctn(dct_blocks, type=2, axes=(0, 1, 2))
    
    # Reshape back to original grid
    idct_reshaped = idct_blocks.reshape(C, N_x//B_x, N_y//B_y, N_z//B_z, B_x, B_y, B_z)
    # Permute back: (C, N_x//B_x, B_x, N_y//B_y, B_y, N_z//B_z, B_z)
    idct_reshaped = idct_reshaped.transpose(0, 1, 4, 2, 5, 3, 6)
    # Flatten to (C, N_x, N_y, N_z)
    grid = idct_reshaped.reshape(C, N_x, N_y, N_z)
    
    return grid

def prune_coefficients(dct_blocks, ratio):
    """
    Prunes DCT coefficients based on magnitude.
    dct_blocks: numpy array of DCT coefficients
    ratio: float, fraction of coefficients to keep
    Returns: pruned numpy array and mask
    """
    abs_vals = np.abs(dct_blocks)
    num_coeffs = dct_blocks.size
    k = int(num_coeffs * ratio)
    
    # Flatten for sorting
    dct_flat = dct_blocks.flatten()
    abs_flat = abs_vals.flatten()
    
    # Get top k indices
    indices = np.argsort(abs_flat)[::-1]
    top_k_indices = indices[:k]
    
    # Create mask
    mask = np.zeros_like(dct_flat)
    mask[top_k_indices] = 1.0
    
    # Apply mask
    pruned_flat = dct_flat * mask
    pruned_blocks = pruned_flat.reshape(dct_blocks.shape)
    
    return pruned_blocks, mask

def quantize_coefficients(pruned_blocks, bit_width):
    """
    Quantizes pruned coefficients.
    pruned_blocks: numpy array of pruned coefficients
    bit_width: int, number of bits
    Returns: quantized coefficients, scaling factor alpha
    """
    Q_min = -2**(bit_width - 1)
    Q_max = 2**(bit_width - 1) - 1
    
    # Initialize alpha
    alpha = 1.0
    
    # Iterate to find alpha and Q (standard alternating optimization)
    for _ in range(10):
        # Clip rounded division
        v_q = np.clip(np.round(pruned_blocks / alpha), Q_min, Q_max)
        
        # Update alpha
        numerator = np.sum(pruned_blocks * v_q)
        denominator = np.sum(v_q * v_q)
        if denominator == 0:
            break
        alpha = numerator / denominator
        
    return v_q, alpha
```

### Edge Cases and Pitfalls
- **Numerical Errors**: Numerical errors in DCT computation increase with block size due to limited floating-point precision and the number of operations [S3].
- **Runtime Overhead**: Runtime computation and memory requirements for the *compressed* model are reduced, but original voxel grids must be recovered during rendering via IDCT, adding computation overhead [S3].
- **Spatial Pruning Limitations**: Standard voxel pruning is limited by large foreground-background ratios and causes quality degradation if aggressive [S3].
- **No Blocking**: Applying DCT to the whole grid without blocking performs worse than spatial domain compression and converges slower, though block-wise DCT reduces numerical errors [S3].

## Operating characteristics
- **Compression Ratio**: Achieves >100x compression (e.g., 200MB to 2MB) on DVGO-based models [S3].
- **Training Time**: On synthetic NeRF dataset with NVIDIA A100 GPU, training time increases from 3 mins (DVGO) to 6.5 mins [S3]. Typical training finishes in less than 10 minutes [S3].
- **Quality Degradation**: PSNR degrades by 0.2, SSIM degrades by 0.003 on the synthetic NeRF dataset [S3].
- **Inference Time**: Additional computations (DCT, pruning, etc.) contribute 5ms to inference time (total 209ms) [S3].
- **Scaling**: Block-wise DCT converges faster and requires fewer multiply-accumulate operations than non-blocked DCT [S3].
- **Strengths**: High compression with minimal quality loss; end-to-end optimization; handles frequency-domain sparsity better than spatial pruning [S3].
- **Limitations**: Runtime computation and memory requirements for the compressed model are not reduced because original voxel grids must be recovered during rendering via IDCT [S3].

## Background
Tiny NeRF was introduced to solve the high storage demand of voxel grid-based NeRF methods like DVGO [S3]. It leverages the sparsity of visual signals in the frequency domain, a property widely used in image compression (e.g., JPEG) [S3]. The method was implemented in PyTorch with block-wise DCT in CUDA, built on the DVGO framework [S3]. It is applied to voxel grid-based NeRF models, specifically demonstrated on synthetic NeRF datasets [S3].

## Sources
[S1] 3D Rendering Using Neural Radiance Fields, https://ijisae.org/index.php/IJISAE/article/download/6914/5816, fetched 2026-10-26 (unofficial)
[S2] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S3] TinyNeRF: Towards 100 x Compression of Voxel Radiance Fields, https://doi.org/10.1609/aaai.v37i3.25469, fetched 2026-10-26
[S4] sr-bang/NeRF, https://github.com/sr-bang/NeRF, fetched 2026-10-27 (unofficial)

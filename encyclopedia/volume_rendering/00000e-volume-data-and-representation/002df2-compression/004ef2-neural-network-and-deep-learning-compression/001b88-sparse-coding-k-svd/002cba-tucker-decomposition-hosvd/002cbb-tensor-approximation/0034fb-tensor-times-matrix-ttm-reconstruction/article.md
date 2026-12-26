# Tensor Times Matrix (TTM) Reconstruction

Also called: CUDA TTM Reconstruction, CUDA Tensor Times Matrix (TTM) Reconstruction, GPU Tensor Reconstruction via TTM, TTM Reconstruction, TTM-based decoding, n-mode product reconstruction

## Overview

Tensor Times Matrix (TTM) Reconstruction is a GPU-accelerated method for reconstructing volume data bricks from their Tucker decomposition [S2]. It solves the problem of high memory bandwidth and computational complexity associated with naive tensor reconstruction by refactoring core tensor and factor matrix multiplications into three sequential, memory-efficient kernel calls [S2]. Unlike simple reconstruction which requires cubic complexity $O(R^3)$ and full core tensor availability in each thread, TTM reconstruction reduces per-voxel complexity to linear growth $O(R)$ with respect to the rank $R$ [S2].

## How it works

**Inputs and Outputs**
*   **Input:** A core tensor $B$ of size $R_1 \times R_2 \times R_3$, and three factor matrices $U^{(1)}$ ($I_1 \times R_1$), $U^{(2)}$ ($I_2 \times R_2$), and $U^{(3)}$ ($I_3 \times R_3$) [S2]. The data is typically quantized (e.g., 16-bit) [S2].
*   **Output:** A reconstructed volume brick $A_f$ of size $I_1 \times I_2 \times I_3$ (typically $32^3$ voxels) [S2].

**Data Structures**
*   **Core Tensor $B$:** Stored as a 3D array of size $R_1 \times R_2 \times R_3$ [S2].
*   **Factor Matrices $U^{(n)}$:** Stored as 2D arrays where $U^{(1)}$ is $I_1 \times R_1$, $U^{(2)}$ is $I_2 \times R_2$, and $U^{(3)}$ is $I_3 \times R_3$ [S2].
*   **Intermediate Tensors:** $B'$ of size $B \times R^2$ (output of TTM1, input to TTM2) and $B''$ of size $B^2 \times R$ (output of TTM2, input to TTM3) [S2].
*   **Shared Memory:** Used per thread block to store slices of factor matrices and core tensors to avoid global memory latency [S2]. Bank conflicts are avoided by dequantizing data to 32-bit floating-point words before uploading to shared memory [S2]. The shared memory usage per block is $(B_{brick} \cdot R \cdot 4 + R \cdot R \cdot 4)$ bytes for TTM1 and $(B_{brick}/2 \cdot R \cdot 4 + B_{brick} \cdot R \cdot 4)$ bytes for TTM2/TTM3, where $B_{brick}$ is the brick dimension (32) [S2].

**Numbered Steps**
The reconstruction is performed on the GPU using three successive kernel calls (TTM1, TTM2, TTM3) [S2]. One thread block is assigned per decoded brick [S2]. Within a block, one thread computes one voxel of the output brick [S2].
1.  **TTM1 (Mode 1):** Load $U^{(1)}$ and a slice of $B$ into shared memory [S2]. Dequantize factor matrix elements linearly and core tensor elements logarithmically to 32-bit floats [S2]. Compute $B'(i_1, r_2, r_3) = \sum_{r_1=1}^{R_1} U^{(1)}(i_1, r_1) \cdot B(r_1, r_2, r_3)$ [S2]. Store result in $B'$ [S2].
2.  **TTM2 (Mode 2):** Load $U^{(2)}$ and a slice of $B'$ into shared memory [S2]. Dequantize elements linearly [S2]. Compute $B''(i_1, i_2, r_3) = \sum_{r_2=1}^{R_2} U^{(2)}(i_2, r_2) \cdot B'(i_1, r_2, r_3)$ [S2]. Store result in $B''$ [S2].
3.  **TTM3 (Mode 3):** Load $U^{(3)}$ and a slice of $B''$ into shared memory [S2]. Dequantize elements linearly [S2]. Compute $A_f(i_1, i_2, i_3) = \sum_{r_3=1}^{R_3} U^{(3)}(i_3, r_3) \cdot B''(i_1, i_2, r_3)$ [S2]. Add the contribution of the "hot-corner" coefficient $B(0,0,0)$ directly from its unquantized value [S2]. Store $A_f$ in a decoding buffer [S2].
4.  **Post-Reconstruction:** Perform a device-to-device copy of the decoded brick to the GPU texture cache (bound to a CUDA array) for rendering [S2].

**Formulas**
The reconstruction is defined by the sequential n-mode products [S1, S2]:
$$ A_f = B \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)} $$
Where $\times_n$ denotes the n-mode product [S1]. The sequential steps are:
1.  $B' = B \times_1 U^{(1)}$
2.  $B'' = B' \times_2 U^{(2)}$
3.  $A_f = B'' \times_3 U^{(3)}$

**Parameters**
*   **Brick Size:** Typically $32^3$ voxels [S2].
*   **Rank:** Typically $(16, 16, 16)$ for tested configurations [S2].
*   **Quantization:** 16-bit for factor matrices and core tensor in tested configurations [S2].
*   **Shared Memory Limits:** 16 KB for CUDA 1.x, 48 KB for CUDA 2.x per multiprocessor [S2].

**Edge Cases and Pitfalls**
*   **Shared Memory Bank Conflicts:** Avoided by dequantizing factor matrices and core tensor to 32-bit floating-point words before uploading to shared memory, ensuring all accesses are aligned on 32-bit words [S2].
*   **Hot-Corner Coefficient:** The coefficient $B(0,0,0)$ is handled separately in TTM3 [S2]. To simplify decoding and avoid special case handling in the inner loop, a zero quantized coefficient is encoded at the corresponding core tensor position, and the unquantized value is added directly [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def zeros(shape):
    """Helper to allocate a 3D list of zeros."""
    return [[[0.0 for _ in range(shape[2])] for _ in range(shape[1])] for _ in range(shape[0])]

def dequantize_linear(val, scale, offset):
    """Linear dequantization for factor matrices [S2]."""
    return val * scale + offset

def dequantize_log(val, scale, offset):
    """Log dequantization for core tensor [S2]."""
    return scale * (val + offset)

def ttm_reconstruct(core_tensor_B, factor_U1, factor_U2, factor_U3, hot_corner_val, 
                    u1_scale, u1_offset, b_scale, b_offset, u2_scale, u2_offset, u3_scale, u3_offset):
    """
    Reconstructs a volume brick using sequential TTM kernels.
    Inputs:
        core_tensor_B: 3D list [R1, R2, R3]
        factor_U1: 2D list [I1, R1]
        factor_U2: 2D list [I2, R2]
        factor_U3: 2D list [I3, R3]
        hot_corner_val: float, unquantized value of B(0,0,0)
        u1/u2/u3_scale, u1/u2/u3_offset: dequantization parameters for factor matrices
        b_scale, b_offset: dequantization parameters for core tensor
    Output:
        brick: 3D list [I1, I2, I3]
    """
    I1, R1 = len(factor_U1), len(factor_U1[0])
    I2, R2 = len(factor_U2), len(factor_U2[0])
    I3, R3 = len(factor_U3), len(factor_U3[0])
    
    # Step 1: TTM1 -> B' = B x1 U1
    # B' shape: [I1, R2, R3]
    B_prime = zeros((I1, R2, R3))
    for i1 in range(I1):
        for r2 in range(R2):
            for r3 in range(R3):
                sum_val = 0.0
                for r1 in range(R1):
                    u1_val = dequantize_linear(factor_U1[i1][r1], u1_scale, u1_offset)
                    b_val = dequantize_log(core_tensor_B[r1][r2][r3], b_scale, b_offset)
                    sum_val += u1_val * b_val
                B_prime[i1][r2][r3] = sum_val

    # Step 2: TTM2 -> B'' = B' x2 U2
    # B'' shape: [I1, I2, R3]
    B_double_prime = zeros((I1, I2, R3))
    for i1 in range(I1):
        for i2 in range(I2):
            for r3 in range(R3):
                sum_val = 0.0
                for r2 in range(R2):
                    u2_val = dequantize_linear(factor_U2[i2][r2], u2_scale, u2_offset)
                    b_prime_val = B_prime[i1][r2][r3]
                    sum_val += u2_val * b_prime_val
                B_double_prime[i1][i2][r3] = sum_val

    # Step 3: TTM3 -> Af = B'' x3 U3
    # Af shape: [I1, I2, I3]
    Af = zeros((I1, I2, I3))
    for i1 in range(I1):
        for i2 in range(I2):
            for i3 in range(I3):
                sum_val = 0.0
                for r3 in range(R3):
                    u3_val = dequantize_linear(factor_U3[i3][r3], u3_scale, u3_offset)
                    b_double_prime_val = B_double_prime[i1][i2][r3]
                    sum_val += u3_val * b_double_prime_val
                
                # Add contribution of hot-corner core value to voxel [S2]
                sum_val += hot_corner_val
                Af[i1][i2][i3] = sum_val
                
    return Af
```

## Subtopics

### [Partial Decoding](14061-partial-decoding.md)
Partial Decoding is a technique for visualizing 4D Tensor Train volumes that enables interactive time access and low memory usage by avoiding the reconstruction of the full 4D tensor. It differs from naive reconstruction, which recreates the entire 4D volume in memory, and per-time-step reconstruction, which is too slow for interactive frame rates on large datasets. By pre-computing a reduced base tensor, it reduces the per-time-step cost to a single tensor-vector multiplication.

### [Incremental Tensor Reconstruction](15431-incremental-tensor-reconstruction.md)
Incremental Tensor Reconstruction computes the outer-products of basis matrices and core tensor entries by rearranging the summation order to reduce computational complexity from $O(R_1 \cdot R_2 \cdot R_3 \cdot I_1 \cdot I_2 \cdot I_3)$ to $O(R_1 \cdot I_1 \cdot I_2 \cdot I_3)$. It builds on Tensor Times Matrix (TTM) Reconstruction by applying the rearranged summation to the Tucker decomposition model. It sets itself apart from Partial Decoding by focusing on the algebraic rearrangement of the full summation to minimize floating-point operations rather than skipping data blocks [G].

## Operating characteristics

*   **Time Complexity:** The computational complexity per reconstructed voxel grows linearly with the rank $R$, i.e., $O(R)$, compared to $O(R^3)$ for simple reconstruction [S2].
*   **Memory Complexity:** The method is memory efficient and does not require the complete core tensor to be available in each thread [S2]. Intermediate tensors $B'$ and $B''$ are stored in global memory between kernel calls [S2].
*   **Measured Performance:** On a GeForce GTX 480 (Intel Core 2 E8500, 4GB RAM), interactive rendering frame rates average 50-100Hz, with a minimum of 12Hz in demanding situations [S2]. Tensor reconstruction constitutes negligible overhead compared to ray-casting and data transfer [S2].
*   **Scaling:** The method scales with the number of bricks to be decoded in the current frame, with grid size determined dynamically [S2].
*   **Strengths:** Optimized for GPGPU memory hierarchy and shared memory usage [S2]. High interactivity is achieved through negligible reconstruction overhead relative to ray-casting [S2].
*   **Limitations:** Requires three sequential kernel calls, introducing some overhead [S2].
*   **When to use/not use:** Use for multiresolution volume ray-casting on GPUs where brick-wise reconstruction is required and memory bandwidth is limited [S2].

## Background

The method was introduced as a GPU-based volume reconstruction technique for multiresolution volume rendering, specifically optimizing brick-wise reconstruction for volume ray-casting [S2]. It addresses the limitations of simple tensor reconstruction, which suffers from cubic complexity and high memory requirements [S2]. The approach leverages the CUDA framework to optimize the n-mode product operations inherent in Tucker decomposition [S2]. Preprocessing time for a 2GB chameleon dataset was 25min 15sec, producing a 231M file, while a 17GB tooth dataset required 8h 45min, producing a 5.5GB file [S2].

## Sources

[S1] An Algorithm for Choosing Optimal Rank in Tensor Approximation of Multi-Resolution Volume Rendering, https://doi.org/10.12677/csa.2018.811183, fetched 2026-10-26
[S2] Interactive Multiscale Tensor Reconstruction for Multiresolution Volume Rendering, https://ics.uci.edu/~gopi/SamplePubs/MultiscaleTensorVis.pdf, fetched 2026-10-26

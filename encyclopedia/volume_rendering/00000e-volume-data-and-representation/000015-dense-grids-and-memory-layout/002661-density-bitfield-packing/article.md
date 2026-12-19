# Density Bitfield Packing

Also called: packbits

## Overview
Density Bitfield Packing compresses a floating-point density grid into a binary bitfield to accelerate ray marching by enabling efficient skipping of empty space [S1, S2, S3, unofficial]. It differs from sibling methods like [Evaluation Cache](874-evaluation-cache.md) or [Dual Grid Traversal](1233-dual-grid-traversal.md) by operating directly on the raw density values to create a binary occupancy mask, rather than caching sampled results or traversing hierarchical structures [G]. This method is primarily used in NeRF-based rendering pipelines to reduce the number of expensive density evaluations during ray casting [S1, S2, S3, unofficial].

## How it works
The method converts a dense 3D volume of density values into a compact bitfield where each bit represents the occupancy status of a voxel relative to a threshold [S3, unofficial].

**Inputs and Outputs:**
*   **Input:** A density grid `grid` of shape $[C, H^3]$ containing floating-point values, where $C$ is the number of channels and $H$ is the spatial dimension (with $H$ being even) [S2, S3, unofficial].
*   **Input:** A threshold value `thresh` used for binarization [S1, S2, S3, unofficial].
*   **Output:** A bitfield `bitfield` of shape $[C, H^3 / 8]$ with data type `uint8` [S1, S2, S3, unofficial].

**Data Structures:**
The input `grid` is assumed to be a contiguous tensor on the GPU (CUDA) [S1, S2, unofficial]. The output `bitfield` is allocated as a `uint8` tensor [S1, unofficial]. The size $N$ of the output tensor is calculated as:
$$ N = \frac{C \cdot H^3}{8} $$
where $H^3$ represents the total number of voxels per channel [S1, S2, unofficial].

**Algorithm Steps:**
1.  **Validation:** Ensure the input `grid` is a contiguous CUDA tensor [S1, S2, unofficial].
2.  **Size Calculation:** Compute the output buffer size $N = C \cdot H^3 / 8$ [S1, S2, unofficial].
3.  **Allocation:** If the output `bitfield` is not provided, allocate an empty `uint8` tensor of size $N$ on the CUDA device [S1, unofficial].
4.  **Binarization:** For each voxel value $v$, mark it as occupied if $v \ge \text{thresh}$, otherwise mark it as empty [G].
5.  **Packing:** Pack 8 consecutive bits into a single `uint8` byte, typically mapping the first bit in the sequence to the least significant bit [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def packbits(grid: torch.Tensor, thresh: float, bitfield: torch.Tensor = None) -> torch.Tensor:
    """
    Packs a floating-point density grid into a bit field.
    
    Args:
        grid: Float tensor of shape [C, H*H*H]. H must be even.
        thresh: Threshold for binarization.
        bitfield: Optional existing uint8 tensor for output.
        
    Returns:
        uint8 tensor of shape [C, H*H*H/8].
    """
    # Ensure grid is contiguous and on CUDA
    if not grid.is_contiguous():
        grid = grid.contiguous()
    if grid.device.type != 'cuda':
        raise ValueError("Grid must be on CUDA device")
        
    C, H3 = grid.shape
    # H is the spatial dimension; H^3 = H3
    H = int(round(H3 ** (1.0 / 3.0)))
    
    # Calculate output size N = C * H^3 / 8
    N = (C * H3) // 8
    
    # Allocate output if not provided
    if bitfield is None:
        bitfield = torch.empty((C, N), dtype=torch.uint8, device=grid.device)
        
    # Binarize: 1 if value >= thresh, else 0
    occupied = grid >= thresh
    
    # Convert to uint8 (0 or 1)
    bits = occupied.to(torch.uint8)
    
    # Reshape to [C, N, 8] to pack bits
    # H3 must be divisible by 8. Since H is even, H^3 is divisible by 8.
    bits_reshaped = bits.view(C, N, 8)
    
    # Pack bits into bytes (LSB to MSB)
    positions = torch.arange(8, device=grid.device, dtype=torch.uint8)
    weights = torch.pow(torch.tensor([2], dtype=torch.uint8, device=grid.device), positions)
    
    # Dot product along the last dimension
    packed = torch.sum(bits_reshaped * weights, dim=2)
    
    return packed
```

**Parameters:**
*   `thresh`: A float value determining the cutoff for occupancy [S1, S2, S3, unofficial].
*   `grid`: Float tensor, shape $[C, H^3]$, $H \% 2 == 0$ [S2, S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Grid Dimensions:** The method requires $H$ to be even to ensure $H^3$ is divisible by 8 for clean byte packing [S2, S3, unofficial].
*   **Precision:** Floating-point comparisons against `thresh` should be consistent across the grid [G].
*   **Memory:** The input grid is significantly larger than the output bitfield (8x compression). Ensure sufficient GPU memory for the input tensor during processing [S1, S2, unofficial].

## Subtopics

### Bitwise Density Computation
Calculates the number of filled voxels between a scene point and a light position to simulate translucency, avoiding expensive bit counting with textures by using an arithmetic dyadic approach [S4, unofficial]. It provides better solutions than taking a difference between front and back depth maps, which can contain artifacts [S4, unofficial]. On a Geforce 6, this approach exceeds 200 Hz framerate for models with 60,000 triangles [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(C \cdot H^3)$ for the binarization and packing step [G].
*   **Memory Complexity:** Reduces storage from $C \cdot H^3 \times 4$ bytes (float32) to $C \cdot H^3 / 8$ bytes (uint8), an 8x reduction [S1, S2, S3, unofficial].
*   **Performance:** Accelerates ray marching by allowing the renderer to skip empty regions in a single step, reducing the number of density evaluations [S1, S2, S3, unofficial].
*   **Limitations:** Binary occupancy discards partial density information [G].

## Background
Density Bitfield Packing is implemented in modern neural rendering pipelines, including Stable-Dreamfusion, ER-NeRF, and IDDR-NGP [S1, S2, S3, unofficial]. It leverages GPU-accelerated CUDA kernels to optimize the ray marching process in dense voxel grids [S1, S2, unofficial]. Solid voxelization techniques for translucency and CSG operations previously used arithmetic dyadic approaches to count filled voxels between scene points and light positions [S4, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S3] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S4] Single-pass GPU Solid Voxelization and Applications, https://inria.hal.science/inria-00345291, fetched 2026-10-26 (unofficial)

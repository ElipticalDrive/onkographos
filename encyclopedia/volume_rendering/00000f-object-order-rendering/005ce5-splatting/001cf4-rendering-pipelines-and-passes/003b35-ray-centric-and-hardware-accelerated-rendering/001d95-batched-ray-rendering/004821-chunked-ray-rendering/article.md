# Chunked Ray Rendering

Also called: Chunked Ray Processing, Staged Ray Rendering, Ray Chunking, Chunked Rendering

## Overview
Chunked Ray Rendering is a memory-management strategy for object-order volume rendering that prevents GPU Out-Of-Memory (OOM) errors by processing large batches of rays in fixed-size subsets [S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, unofficial]. It solves the problem where the VRAM required to hold intermediate tensors for a full image or large batch exceeds hardware limits [S1, S2, S9, unofficial]. Unlike standard batch rendering, which processes the entire ray bundle in a single forward pass, this method iterates over subsets, concatenating results to maintain full-resolution output [S1, S2, S9, unofficial]. It is distinct from [Chunked Trilinear Volume Rendering](2557-chunked-trilinear-volume-rendering.md), which partitions the 3D volume space, and [Hybrid Splatting/Raycasting with Smooth Transition](14147-hybrid-splatting-raycasting-with-smooth-transition.md), which blends rendering primitives [S1, S2, S9, unofficial].

## How it works
**Inputs:**
- `rays_o`: Ray origins tensor of shape $[N, 3]$ or $[B, N, 3]$, where $N$ is the number of rays and $B$ is the batch size [S3, S4, S6, S8, S9, unofficial].
- `rays_d`: Ray directions tensor of shape $[N, 3]$ or $[B, N, 3]$, normalized [S2, S3, S6, unofficial].
- `chunk_size` (or `chunk`): Integer specifying the maximum number of rays processed per forward pass [S1, S3, S4, S6, S7, S8, S9, S10, unofficial].
- `model_fn`: The rendering function (e.g., neural network inference or BRDF evaluation) that accepts ray chunks and returns color/depth tensors [S4, S6, S11, unofficial].
- `device_count` (optional): Number of accelerators for distributed sharding [S4, S3, unofficial].

**Outputs:**
- Rendered tensors (e.g., RGB, depth, alpha) reshaped to the original image dimensions $[H, W, \dots]$ or $[B, H, W, \dots]$ [S3, S4, S7, S11, unofficial].

**Data Structures:**
- `chunk_rays_dict`: Dictionary containing sliced tensors for origins and directions for the current chunk [S4, unofficial].
- `chunk_outputs`: List of output tensors from each chunk iteration [S4, S6, S11, unofficial].
- `padding_info`: Integer or boolean mask tracking padded rays to remove them during unsharding [S4, unofficial].

**Parameters:**
- `chunk_size`: Typical values are 1024 [S7, unofficial], 4096 [S8, S9, unofficial], 8192 [S4, unofficial], 32768 [S6, unofficial], or 65536 [S2, unofficial] rays, chosen to fit within available VRAM while maximizing throughput [S10, unofficial]. A common heuristic is $1024 \times \text{batch\_size}$ capped at a fixed limit [S1, unofficial].
- `near`, `far`: Near and far clipping planes for ray marching, loaded from configuration [S1, S7, unofficial].
- `white_bkgd`: Boolean flag for background compositing (default True) [S7, unofficial].
- `perturb`: Boolean flag for noise perturbation (default False for video rendering) [S7, unofficial].

**Steps:**
1. **Reshape and Normalize:** Flatten ray origins and directions to 2D tensors of shape $[N, 3]$ if necessary [S8, unofficial]. Normalize ray directions [S2, unofficial].
2. **Calculate Chunk Indices:** Determine the number of chunks $K = \lceil N / \text{chunk\_size} \rceil$ [S4, S11, unofficial]. Generate start indices $idx_0 \in \{0, \text{chunk\_size}, 2 \cdot \text{chunk\_size}, \dots\}$ [S3, unofficial].
3. **Iterate Over Chunks:** For each chunk index $i$ from 0 to $K-1$:
    a. **Slice:** Extract `rays_o_chunk` and `rays_d_chunk` for indices $[i \cdot \text{chunk\_size}, (i+1) \cdot \text{chunk\_size})$ [S4, S6, S11, unofficial].
    b. **Device Sharding (Optional):** If using multiple devices, check if the chunk size is divisible by `device_count` [S4, S3, unofficial]. If not, pad the chunk with edge values to make it divisible [S4, S3, unofficial]. Shard the rays across hosts and devices [S4, S3, unofficial].
    c. **Forward Pass:** Call `model_fn` (or `render_rays`) with the chunked rays, passing parameters like `near`, `far`, `white_bkgd`, and `perturb` [S1, S6, S7, S11, unofficial]. If `cuda_ray` is enabled, staging may be disabled, and the full batch is processed at once [S9, unofficial].
    d. **Collect Results:** Store the output tensors in a list `chunk_outputs` [S4, S6, S11, unofficial].
4. **Unshard and Remove Padding:** If padding was added, remove the padded elements from the results [S4, unofficial]. Unreplicate and unshard the results if distributed [S4, unofficial].
5. **Concatenate:** Concatenate all chunk results along the ray dimension (axis 0) [S4, S6, S11, unofficial].
6. **Reshape:** Reshape the concatenated flat results back to the original image dimensions $[H, W, \dots]$ or $[B, H, W, \dots]$ [S3, S4, S7, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def chunked_ray_rendering(rays_o, rays_d, model_fn, chunk_size, device='cuda'):
    """
    Render rays in chunks to manage memory.
    
    Args:
        rays_o: Tensor of shape [N, 3] or [B, N, 3], ray origins.
        rays_d: Tensor of shape [N, 3] or [B, N, 3], ray directions.
        model_fn: Function that takes (rays_o_chunk, rays_d_chunk) and returns outputs.
        chunk_size: Integer, max rays per chunk.
        device: Device string.
        
    Returns:
        Rendered tensors reshaped to original dimensions.
    """
    # Flatten to [N, 3] if batched
    original_shape = rays_o.shape
    if rays_o.dim() == 3:
        B, N, _ = rays_o.shape
        rays_o = rays_o.reshape(-1, 3)
        rays_d = rays_d.reshape(-1, 3)
    else:
        N, _ = rays_o.shape
        B = 1

    # Normalize directions
    rays_d = rays_d / rays_d.norm(dim=-1, keepdim=True)

    # Initialize output lists
    rgbs = []
    depths = []

    # Calculate number of chunks
    num_chunks = math.ceil(N / chunk_size)

    for i in range(num_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, N)

        # Slice chunk
        rays_o_chunk = rays_o[start_idx:end_idx].to(device)
        rays_d_chunk = rays_d[start_idx:end_idx].to(device)

        # Forward pass
        # Note: model_fn should handle near/far, perturb, etc. internally or via args
        rgb_chunk, depth_chunk = model_fn(rays_o_chunk, rays_d_chunk)

        # Collect results
        rgbs.append(rgb_chunk.cpu())
        depths.append(depth_chunk.cpu())

    # Concatenate
    rgb_final = torch.cat(rgbs, dim=0)
    depth_final = torch.cat(depths, dim=0)

    # Reshape back to original dimensions
    if B > 1:
        rgb_final = rgb_final.reshape(B, -1, 3)
        depth_final = depth_final.reshape(B, -1)
    else:
        # Assuming H*W = N for single image
        H, W = original_shape[0], original_shape[1]
        rgb_final = rgb_final.reshape(H, W, 3)
        depth_final = depth_final.reshape(H, W)

    # Distributed sharding and padding removal (e.g., divisible by device_count) 
    # are framework-specific and handled externally [S3, S4, unofficial].
    
    return rgb_final, depth_final
```

**Edge Cases and Pitfalls:**
- **Padding Removal:** When sharding across devices, if the number of rays is not divisible by the device count, padding is added [S4, unofficial]. This padding must be tracked and removed during unsharding to avoid corrupting image dimensions [S4, unofficial].
- **CUDA Raymarching:** If `cuda_ray` is enabled, staging/chunking is often disabled, and the entire batch is processed at once [S9, unofficial].
- **Precision:** Processing in chunks does not change the mathematical result, but floating-point accumulation order may differ slightly from a single large batch, potentially causing minor visual differences [G].
- **Memory Leaks:** Ensure that intermediate tensors from previous chunks are garbage collected or moved to CPU to prevent VRAM accumulation [S1, S2, unofficial].

## Subtopics

### [Minibatch Splitting](3176-minibatch-splitting.md)
Manages GPU memory by processing large ray bundles in fixed-size chunks, aggregating results to prevent OOM errors. It differs from standard batch rendering by explicitly iterating over subsets of rays rather than processing the entire ray bundle in a single forward pass.

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the total number of rays [S4, unofficial]. The overhead of chunking is minimal, primarily involving tensor slicing and concatenation [S4, unofficial].
- **Memory Complexity:** $O(C)$, where $C$ is the chunk size. This is significantly lower than $O(N)$ for full-batch rendering, allowing rendering of high-resolution images on GPUs with limited VRAM [S1, S2, S9, unofficial].
- **Measured Performance:** Performance depends on the chunk size. Too small a chunk increases overhead from repeated function calls and memory transfers. Too large a chunk risks OOM. Typical values (1024, 4096, 8192, 32768, or 65536 rays) balance throughput and memory [S2, S4, S6, S7, S8, S9, S10, unofficial].
- **Strengths:** Enables rendering of high-resolution images and large scenes on consumer hardware; simplifies distributed rendering by allowing easy sharding of ray chunks [S3, S4, unofficial].
- **Limitations:** Does not reduce the total computation required; introduces slight overhead from chunk management; may not be compatible with all rendering backends (e.g., CUDA raymarching may bypass it) [S9, unofficial].
- **When to Use:** When VRAM is insufficient for full-batch rendering; in distributed multi-host/multi-device setups; during validation/inference where memory efficiency is critical [S1, S2, S4, S10, unofficial].
- **When Not to Use:** When `cuda_ray` is enabled and the backend handles memory internally; when the overhead of chunking outweighs the memory benefits (e.g., very small scenes) [S9, unofficial].

## Background
Chunked Ray Rendering originated as a practical solution in neural radiance field (NeRF) implementations to handle the high memory demands of ray marching and neural network inference [S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, unofficial]. It is implemented in frameworks such as `multinerf` and `nerfies` for memory-efficient rendering and distributed training [S3, S4, unofficial]. The technique is now a standard component in many NeRF and volume rendering frameworks, including `IDDR-NGP` and `TensoRF` [S9, S11, unofficial].

## Sources
[S1] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
[S2] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S3] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S4] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S5] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
[S6] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S7] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S8] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S9] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S10] InanXR/FLASH, https://github.com/InanXR/FLASH, fetched 2026-10-27 (unofficial)
[S11] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)

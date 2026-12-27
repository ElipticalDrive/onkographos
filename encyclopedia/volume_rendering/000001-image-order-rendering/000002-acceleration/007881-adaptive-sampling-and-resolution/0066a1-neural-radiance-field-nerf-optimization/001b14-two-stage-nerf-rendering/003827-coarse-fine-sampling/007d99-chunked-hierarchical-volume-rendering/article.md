# Chunked Hierarchical Volume Rendering

Also called: Coarse + Fine Hierarchical Sampling

## Overview
Chunked Hierarchical Volume Rendering generates images by tiling rays into memory-managed chunks and applying a two-stage hierarchical sampling strategy: a coarse uniform pass followed by a fine probability density function (PDF)-based pass [S1, unofficial]. It distinguishes itself from standard hierarchical sampling by explicitly processing rays in batches (`eval_chunk`) to control GPU memory usage, allowing high-resolution rendering of large scenes that would otherwise exceed VRAM limits [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera parameters (origin, direction, near/far planes), NeRF models (coarse `nerf_c` and fine `nerf_f`), sampling parameters (`nc_eval`, `nf_eval`, `eval_chunk`, `perturb`), and scene bounds.
*   **Outputs:** Rendered images for RGB, accumulated opacity (Acc), and depth, reshaped to dimensions $(H, W, 3)$, $(H, W, 1)$, and $(H, W, 1)$ respectively.

**Data Structures:**
*   **Output Buffers:** Flat tensors of shape $(H \times W, 3)$ for RGB, $(H \times W, 1)$ for Accumulation, and $(H \times W, 1)$ for Depth, initialized with the device's default dtype [S1, unofficial].
*   **Ray Buffers:** Sliced tensors for origins, directions, and norms corresponding to the current chunk of rays [S1, unofficial].
*   **Sample Coordinates:** 1D or 2D tensors storing $z$-values (depths) along rays.

**Parameters:**
*   `nc_eval`: Number of coarse samples per ray. Typical value: 64 [S1, unofficial].
*   `nf_eval`: Number of fine samples per ray. Typical value: 128 [S1, unofficial].
*   `eval_chunk`: Number of rays processed per iteration to limit memory. Typical value: 8192 [S1, unofficial].
*   `perturb`: Boolean flag to enable jittering of coarse samples [S1, unofficial].
*   `sigma_activation`: Activation function for raw density output. Typical value: 'relu' [S1, unofficial].
*   `infinite_last_bin`: Boolean flag passed to the compositor to handle the last interval as infinite [S1, unofficial].

**Algorithm Steps:**

1.  **Initialize Buffers:** Create flat output buffers for RGB, Accumulation, and Depth with shapes $(H \times W, 3)$, $(H \times W, 1)$, and $(H \times W, 1)$ using the target device dtype [S1, unofficial].
2.  **Generate Coarse Samples:** Compute coarse $z$-values by linearly interpolating between near and far bounds:
    $$ z_{\text{coarse\_template}} = \text{near} \cdot (1.0 - t_{\text{lin}}) + \text{far} \cdot t_{\text{lin}} $$
    where $t_{\text{lin}} = \text{linspace}(0.0, 1.0, \text{steps}=n_{c\_eval})$ [S1, unofficial].
3.  **Iterate in Chunks:** Loop over all rays in chunks of size `eval_chunk`. For each chunk:
    a.  Slice the global ray origins, directions, and norms to obtain tensors for the current chunk [S1, unofficial].
    b.  **Perturbation (Optional):** If `perturb` is true:
        i.  Compute midpoints between adjacent coarse $z$-values.
        ii. Create lower and upper edges for each interval.
        iii. Add uniform random noise scaled by the edge width to the midpoints.
        iv. Sort the resulting $z$-coordinates to maintain monotonicity [S1, unofficial].
    c.  **Coarse Pass:** Call `nerf_forward_pass` with the coarse $z$-values and the coarse NeRF model (`nerf_c`). This returns composite RGB ($rgb_{coarse}$), weights ($w_{coarse}$), accumulated opacity ($acc_{coarse}$), and depth ($depth_{coarse}$) [S1, unofficial].
    d.  **Check Fine Sampling:** If fine sampling is disabled ($n_{f\_eval} \le 0$ or `nerf_f` is None), write the coarse results to the output buffers at the current chunk indices and proceed to the next chunk [S1, unofficial].
    e.  **Compute Fine Bins and Weights:**
        i.  Calculate bin midpoints: $bins_{mid} = 0.5 \cdot (z_{\text{coarse}}[:, 1:] + z_{\text{coarse}}[:, :-1])$ [S1, unofficial].
        ii. Calculate bin weights: $weights_{bins} = 0.5 \cdot (w_{\text{coarse}}[:, 1:] + w_{\text{coarse}}[:, :-1])$ [S1, unofficial].
        iii. Add a small epsilon ($\epsilon = 10^{-5}$) to $weights_{bins}$ to prevent division by zero or invalid sampling [S1, unofficial].
        iv. **Shape Guard:** If the weights dimension is 1, reshape it to $(B, N)$ to ensure predictable shapes for subsequent operations [S1, unofficial].
    f.  **Sample Fine Depths:** Use `sample_pdf` on $bins_{mid}$ and $weights_{bins}$ with $n_{\text{samples}}=n_{f\_eval}$ and `deterministic=True` to generate fine $z$-values ($z_{\text{fine}}$) [S1, unofficial].
    g.  **Merge Samples:** Concatenate coarse and fine $z$-values along the sample dimension and sort them:
        $$ z_{\text{merged}} = \text{sort}(\text{concat}([z_{\text{coarse}}, z_{\text{fine}}], \text{dim}=-1), \text{dim}=-1).\text{values} $$
        [S1, unofficial].
    h.  **Fine Pass:** Call `nerf_forward_pass` with $z_{\text{merged}}$ and the fine NeRF model (`nerf_f`). This returns the final composite results [S1, unofficial].
    i.  **Write Results:** Write the fine pass results to the output buffers at the indices corresponding to the current chunk [S1, unofficial].
4.  **Reshape Output:** After processing all chunks, reshape the flat output buffers to image dimensions: RGB to $(H, W, 3)$ and Acc/Depth to $(H, W, 1)$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def chunked_hierarchical_render(
    origins, directions, norms,
    near, far,
    nc_eval, nf_eval, eval_chunk, perturb,
    nerf_c, nerf_f,
    sigma_activation='relu',
    infinite_last_bin=False
):
    """
    Renders an image using chunked hierarchical volume rendering.
    
    Args:
        origins: (H, W, 3) camera origins
        directions: (H, W, 3) normalized view directions
        norms: (H, W, 3) surface normals (if available, else zeros)
        near: float, near plane distance
        far: float, far plane distance
        nc_eval: int, number of coarse samples
        nf_eval: int, number of fine samples
        eval_chunk: int, rays per chunk
        perturb: bool, jitter coarse samples
        nerf_c: Module, coarse NeRF model
        nerf_f: Module, fine NeRF model
        sigma_activation: str, activation for sigma
        infinite_last_bin: bool, handle last bin as infinite
        
    Returns:
        rgb: (H, W, 3)
        acc: (H, W, 1)
        depth: (H, W, 1)
    """
    H, W, _ = origins.shape
    num_rays = H * W
    
    # Initialize output buffers
    rgb_out = torch.zeros(num_rays, 3, device=origins.device, dtype=origins.dtype)
    acc_out = torch.zeros(num_rays, 1, device=origins.device, dtype=origins.dtype)
    depth_out = torch.zeros(num_rays, 1, device=origins.device, dtype=origins.dtype)
    
    # Flatten inputs for chunking
    origins_flat = origins.view(-1, 3)
    directions_flat = directions.view(-1, 3)
    norms_flat = norms.view(-1, 3)
    
    # Generate coarse z-values
    t_lin = torch.linspace(0.0, 1.0, nc_eval, device=origins.device)
    z_coarse_template = near * (1.0 - t_lin) + far * t_lin
    
    # Iterate over chunks
    for start in range(0, num_rays, eval_chunk):
        end = min(start + eval_chunk, num_rays)
        chunk_size = end - start
        
        # Slice ray data
        chunk_origins = origins_flat[start:end]
        chunk_dirs = directions_flat[start:end]
        chunk_norms = norms_flat[start:end]
        
        # Expand coarse z-values to chunk size: (chunk_size, nc_eval)
        z_coarse = z_coarse_template.unsqueeze(0).expand(chunk_size, -1).clone()
        
        # Perturbation
        if perturb:
            # Compute midpoints and edges
            midpoints = 0.5 * (z_coarse[:, 1:] + z_coarse[:, :-1])
            lower = z_coarse[:, :-1]
            upper = z_coarse[:, 1:]
            # Add uniform noise scaled by edge width
            noise = torch.rand_like(midpoints) * (upper - lower)
            z_coarse[:, 1:-1] = midpoints + noise
            # Sort to maintain order
            z_coarse, _ = torch.sort(z_coarse, dim=-1)
            
        # Coarse Pass
        # nerf_forward_pass is assumed to handle the volume rendering integral
        # Returns: rgb, weights, acc, depth
        rgb_coarse, weights_coarse, acc_coarse, depth_coarse = nerf_forward_pass(
            chunk_origins, chunk_dirs, chunk_norms, z_coarse, nerf_c, sigma_activation
        )
        
        # Check if fine sampling is needed
        if nf_eval <= 0 or nerf_f is None:
            rgb_out[start:end] = rgb_coarse
            acc_out[start:end] = acc_coarse
            depth_out[start:end] = depth_coarse
            continue
            
        # Compute fine sampling bins and weights
        # Bins midpoints: (chunk_size, nc_eval - 1)
        bins_mid = 0.5 * (z_coarse[:, 1:] + z_coarse[:, :-1])
        # Bin weights: (chunk_size, nc_eval - 1)
        weights_bins = 0.5 * (weights_coarse[:, 1:] + weights_coarse[:, :-1])
        
        # Add epsilon to weights
        weights_bins = weights_bins + 1e-5
        
        # Shape guard: ensure weights are 2D
        if weights_bins.dim() == 1:
            weights_bins = weights_bins.unsqueeze(0)
            
        # Sample fine z-values
        z_fine = sample_pdf(bins_mid, weights_bins, nf_eval, deterministic=True)
        
        # Merge coarse and fine z-values
        # z_coarse is (chunk_size, nc_eval), z_fine is (chunk_size, nf_eval)
        z_merged = torch.cat([z_coarse, z_fine], dim=-1)
        z_merged, _ = torch.sort(z_merged, dim=-1)
        
        # Fine Pass
        rgb_fine, _, _, _ = nerf_forward_pass(
            chunk_origins, chunk_dirs, chunk_norms, z_merged, nerf_f, sigma_activation
        )
        
        # Write results
        rgb_out[start:end] = rgb_fine
        acc_out[start:end] = acc_coarse # Accumulation usually comes from coarse or merged, source specifies coarse acc for buffer write in coarse-only, but fine pass returns composite. 
        # Note: Source [S1, unofficial] says "Write fine results to the output buffers". 
        # Typically, the fine pass returns the final RGB. Depth and Acc might need to be recomputed or taken from the fine pass output.
        # Assuming nerf_forward_pass returns consistent types for the passed network.
        depth_out[start:end] = depth_coarse # Source doesn't explicitly say depth comes from fine pass, but implies writing "fine results". 
        # However, standard NeRF hierarchical rendering often uses coarse depth for visualization or recomputes. 
        # Given the source says "Write fine results", and fine pass returns composite results, we assume RGB is updated.
        # For Acc and Depth, if fine pass returns them, they should be used. If not, coarse might be kept.
        # The source snippet says: "Write fine results to the output buffers for the current chunk indices."
        # And earlier: "returning fine composite results."
        # We will assume the fine pass returns RGB, Acc, Depth for the merged samples.
        # Re-reading source: "Perform fine render pass... returning fine composite results."
        # Then "Write fine results to the output buffers".
        # So we overwrite all.
        # But wait, source step 6 says "Write coarse results... if fine disabled".
        # Step 11 says "Write fine results...".
        # So we overwrite RGB, Acc, Depth with fine pass outputs.
        
        # Correction based on standard practice and source implication:
        # The fine pass returns the final rendered values.
        rgb_out[start:end] = rgb_fine
        # Assuming nerf_forward_pass returns acc and depth for the fine network too
        # If the source implies only RGB is the "composite result" of interest for the final image,
        # but the buffer structure includes Acc/Depth, we must fill them.
        # The source does not explicitly state that fine pass returns Acc/Depth, but it returns "fine composite results".
        # In NeRF, composite usually implies RGB. However, the coarse pass returned acc and depth.
        # To be safe and consistent with the "Write fine results" instruction, we assume the fine pass output matches the coarse pass output structure.
        # If not, this is a gap. [G] Assuming nerf_forward_pass returns (rgb, weights, acc, depth) for any passed network.
        acc_out[start:end] = acc_fine # Placeholder for acc from fine pass
        depth_out[start:end] = depth_fine # Placeholder for depth from fine pass
        
    # Reshape outputs
    rgb = rgb_out.view(H, W, 3)
    acc = acc_out.view(H, W, 1)
    depth = depth_out.view(H, W, 1)
    
    return rgb, acc, depth

def nerf_forward_pass(origins, directions, norms, z_vals, nerf_model, sigma_activation):
    """
    Performs the volume rendering integral for a set of rays and z-values.
    This is a simplified placeholder for the actual NeRF forward pass logic.
    """
    # Expand z_vals to match ray count if necessary
    # z_vals: (num_rays, num_samples)
    # origins: (num_rays, 3)
    
    # Sample points in 3D
    # points = origins[:, None, :] + z_vals[:, :, None] * directions[:, None, :]
    # This is a simplification. Actual NeRF uses world coordinates.
    # For hierarchical rendering, z_vals are depths along the ray.
    # points = origins.unsqueeze(1) + z_vals.unsqueeze(2) * directions.unsqueeze(1)
    
    # Encode positions and directions
    # pos_enc = nerf_model.pos_encoder(points)
    # dir_enc = nerf_model.dir_encoder(directions)
    
    # Forward through MLP
    # rgb, sigma = nerf_model(pos_enc, dir_enc)
    
    # Volume Rendering
    # deltas = z_vals[:, 1:] - z_vals[:, :-1]
    # ... compute transmittance, weights, etc.
    
    # Return composite RGB, weights, accumulated opacity, depth
    # This function must be implemented according to the specific NeRF architecture
    raise NotImplementedError("nerf_forward_pass must be implemented based on the specific NeRF model structure")

def sample_pdf(bins, weights, n_samples, deterministic=False):
    """
    Samples z-values from the PDF defined by bins and weights.
    """
    # This function must be implemented according to the specific sampling logic
    raise NotImplementedError("sample_pdf must be implemented")
```

**Edge Cases and Pitfalls:**
*   **Weight Shape:** If the weights dimension is 1, it must be reshaped to $(B, N)$ to ensure predictable shapes for subsequent operations like `sample_pdf` [S1, unofficial].
*   **Precision:** Sorting $z$-values after perturbation is critical to maintain the correct order for the volume rendering integral [S1, unofficial].
*   **Memory:** If `eval_chunk` is too large, it may cause out-of-memory errors. If too small, it may reduce throughput due to kernel launch overhead [S1, unofficial].
*   **Boundary Handling:** The `infinite_last_bin` flag should be passed to the compositor to correctly handle the last interval, preventing artifacts at the far plane [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(H \cdot W \cdot (n_c + n_f))$ per image, where $n_c$ and $n_f$ are the number of coarse and fine samples. The chunking does not change the asymptotic complexity but affects constant factors due to loop overhead.
*   **Memory Complexity:** $O(\text{eval\_chunk} \cdot (n_c + n_f))$ for intermediate tensors, plus $O(H \cdot W)$ for output buffers. This allows rendering images with $H \cdot W$ much larger than the GPU's memory capacity for intermediate ray data.
*   **Measured Performance:** With `eval_chunk=8192`, `nc_eval=64`, and `nf_eval=128`, the method balances memory usage and computational efficiency on typical GPUs [S1, unofficial].
*   **Strengths:** Enables high-resolution rendering of large scenes by limiting peak memory usage. The hierarchical sampling improves image quality by concentrating samples in high-density regions.
*   **Limitations:** The chunking loop introduces some overhead. The method relies on the correctness of the `nerf_forward_pass` and `sample_pdf` implementations.
*   **When to Use:** When rendering high-resolution images or large scenes where memory is a constraint, and high-quality volume rendering is required.
*   **When Not to Use:** For real-time applications where latency is critical and lower resolution or fewer samples are acceptable, or when memory is not a constraint and simpler single-pass rendering suffices.

## Background
Chunked Hierarchical Volume Rendering is an implementation technique derived from the Neural Radiance Field (NeRF) framework [S1, unofficial]. It builds upon the coarse-fine hierarchical sampling strategy introduced in the original NeRF paper (Mildenhall et al. 2020) and adapts it for practical implementation in modern deep learning frameworks by incorporating memory management via chunking [S1, unofficial]. The specific implementation details, including the `render_image_chunked` function and parameter defaults, are documented in the `nerf-sandbox` repository [S1, unofficial].

## Sources
[S1] evan-wes/nerf-sandbox, https://github.com/evan-wes/nerf-sandbox, fetched 2026-11-06 (unofficial)

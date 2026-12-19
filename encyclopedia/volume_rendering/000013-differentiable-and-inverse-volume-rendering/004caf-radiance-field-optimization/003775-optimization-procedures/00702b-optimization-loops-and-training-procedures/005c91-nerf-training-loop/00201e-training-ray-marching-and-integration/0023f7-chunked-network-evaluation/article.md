# Chunked Network Evaluation

Also called: Batched NeRF Evaluation, Neural Network Chunking

## Overview
Chunked Network Evaluation is a memory-management technique used during the training and rendering of Neural Radiance Fields (NeRF) to prevent out-of-memory (OOM) errors [S1, unofficial]. It solves the problem where evaluating a neural network on all sampled points along all rays simultaneously exceeds available GPU VRAM [S1, unofficial]. It sets itself apart from naive batched evaluation by processing points in smaller, fixed-size subsets (chunks) sequentially, ensuring memory usage remains bounded regardless of the total number of samples [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A tensor of 3D points `pts` of shape $(N_{rays}, N_{samples}, 3)$ and a tensor of view directions `viewdirs` of shape $(N_{rays}, 1, 3)$ (broadcasted to match points) [S1, unofficial].
- **Output:** A tensor of RGB colors `rgb` of shape $(N_{rays}, N_{samples}, 3)$ and a tensor of volume densities `sigma` of shape $(N_{rays}, N_{samples}, 1)$ [S1, unofficial].

**Data Structures:**
- `all_rgb`: List of tensors, each of shape $(netchunk, 3)$ [S1, unofficial].
- `all_sigma`: List of tensors, each of shape $(netchunk, 1)$ [S1, unofficial].
- `netchunk`: Integer defining the maximum number of points processed per chunk [S1, unofficial].

**Steps:**
1. **Flatten Inputs:** Reshape `pts` into a 2D tensor of shape $(N_{total}, 3)$ where $N_{total} = N_{rays} \times N_{samples}$ [S1, unofficial]. Reshape `viewdirs` to match this flattened structure, resulting in `viewdirs_flat` of shape $(N_{total}, 3)$ [S1, unofficial].
2. **Initialize Storage:** Create empty lists `all_rgb` and `all_sigma` [S1, unofficial].
3. **Iterate Chunks:** Loop over the flattened points with a step size of `netchunk` [S1, unofficial]. For each chunk index $i$:
   - Extract `chunk_pts` = `pts_flat[i : i + netchunk]` [S1, unofficial].
   - Extract `chunk_dirs` = `viewdirs_flat[i : i + netchunk]` [S1, unofficial].
   - Pass `chunk_pts` and `chunk_dirs` to the NeRF network model [S1, unofficial].
   - Append the resulting RGB tensor and sigma tensor to `all_rgb` and `all_sigma` respectively [S1, unofficial].
4. **Concatenate and Reshape:** Concatenate all tensors in `all_rgb` along dimension 0 to form a single tensor of shape $(N_{total}, 3)$ [S1, unofficial]. Reshape this tensor back to $(N_{rays}, N_{samples}, 3)$ [S1, unofficial]. Repeat for `sigma` to obtain shape $(N_{rays}, N_{samples}, 1)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def concatenate(tensors, dim):
    """Concatenates a list of tensors along the specified dimension."""
    # Standard tensor concatenation operation
    return standard_concat(tensors, dim)

def chunked_network_evaluation(pts, viewdirs, model, netchunk):
    """
    Evaluate NeRF network on points in chunks to manage memory.
    
    Args:
        pts: Tensor of shape (N_rays, N_samples, 3)
        viewdirs: Tensor of shape (N_rays, 1, 3)
        model: The NeRF neural network function
        netchunk: Integer, number of points per chunk
        
    Returns:
        rgb: Tensor of shape (N_rays, N_samples, 3)
        sigma: Tensor of shape (N_rays, N_samples, 1)
    """
    # Flatten points and viewdirs
    pts_flat = pts.reshape(-1, 3)
    # Expand viewdirs to match pts shape before flattening
    viewdirs_expanded = viewdirs[:, None, :].expand_as(pts)
    viewdirs_flat = viewdirs_expanded.reshape(-1, 3)
    
    all_rgb = []
    all_sigma = []
    
    # Iterate over chunks
    for i in range(0, pts_flat.shape[0], netchunk):
        chunk_pts = pts_flat[i : i + netchunk]
        chunk_dirs = viewdirs_flat[i : i + netchunk]
        
        # Call model on chunk
        chunk_rgb, chunk_sigma = model(chunk_pts, chunk_dirs)
        
        all_rgb.append(chunk_rgb)
        all_sigma.append(chunk_sigma)
        
    # Concatenate and reshape results
    rgb = concatenate(all_rgb, dim=0).reshape(pts.shape[0], pts.shape[1], 3)
    sigma = concatenate(all_sigma, dim=0).reshape(pts.shape[0], pts.shape[1], 1)
    
    return rgb, sigma
```

**Edge Cases and Pitfalls:**
- **Boundaries:** The loop handles the last chunk correctly even if $N_{total}$ is not divisible by `netchunk` due to Python's slice behavior [G].
- **Degenerate Input:** If `netchunk` is larger than $N_{total}$, the loop runs once, which is valid [G].

## Subtopics

### [Point-NeRF Density Query](7014-point-nerf-density-query.md)
A method to compute volume density for rays in a Point-NeRF by querying a neural network with ray points and pre-computed density features, processed in chunks to manage memory.

## Operating characteristics
- **Time Complexity:** $O(N_{total})$, same as unchunked evaluation, but with higher overhead due to loop iterations and list appends [G].
- **Memory Complexity:** $O(netchunk)$ for network inputs/outputs, independent of $N_{total}$ [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Prevents OOM errors during training with large scenes or high sample counts [G].
- **Limitations:** Slightly slower than unchunked evaluation due to Python loop overhead and lack of full-batch GPU parallelism [G].
- **When to use:** When GPU memory is insufficient to hold all point evaluations simultaneously [G].
- **When not to use:** When memory is sufficient, as unchunked evaluation is faster [G].

## Background
Not given in the sources.

## Sources
[S1] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)

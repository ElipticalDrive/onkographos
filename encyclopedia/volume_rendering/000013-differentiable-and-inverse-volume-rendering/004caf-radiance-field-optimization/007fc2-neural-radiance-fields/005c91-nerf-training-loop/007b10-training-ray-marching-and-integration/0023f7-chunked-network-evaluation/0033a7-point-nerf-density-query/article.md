# Point-NeRF Density Query

Also called: Chunked Density Query

## Overview
A method to compute volume density for rays in a Point-NeRF by querying a neural network with ray points and pre-computed density features, processed in chunks to manage memory [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `rays_pts` (tensor of sample points along rays), `density_feature` (pre-computed density features corresponding to the points), `chunk` (integer, default 5120), `network_query_fn` (callable that queries the network), `network_fn` (network function) [S1, unofficial].
- Output: Tensor of density values for all input points [S1, unofficial].

**Data Structures:**
- `rays_pts`: Tensor of sample points along rays [G].
- `density_feature`: Tensor of pre-computed density features corresponding to the points [G].
- `densities`: List of tensors storing chunk results [G].

**Steps:**
1. Initialize an empty list `densities` [S1, unofficial].
2. Determine the device (CPU/GPU) from the `density_feature` tensor [S1, unofficial].
3. Iterate over `rays_pts` in chunks of size `chunk` [S1, unofficial]. For each chunk index `i`:
   a. Extract `input_feat = rays_pts[i:i + chunk]` [S1, unofficial].
   b. Move `input_feat` to the device [S1, unofficial].
   c. Extract `density_feat_chunk = density_feature[i:i + chunk]` [S1, unofficial].
   d. Call `network_query_fn(input_feat, None, density_feat_chunk, network_fn)` to get the density for the current chunk [S1, unofficial].
   e. Append the result to `densities` [S1, unofficial].
4. Concatenate all tensors in `densities` along the default dimension and return the result [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def concatenate(tensors, dim=0):
    """Standard tensor concatenation along a dimension."""
    # Implementation depends on the tensor library; returns a single tensor.
    pass

def to_device(tensor, device):
    """Standard operation to transfer a tensor to a specific device."""
    # Implementation depends on the tensor library; returns the tensor on the device.
    pass

def point_nerf_density_query(rays_pts, density_feature, chunk=5120, network_query_fn=None, network_fn=None):
    densities = []
    device = density_feature.device
    for i in range(0, len(rays_pts), chunk):
        input_feat = rays_pts[i:i + chunk]
        input_feat = to_device(input_feat, device)
        density_feat_chunk = density_feature[i:i + chunk]
        density_feat_chunk = to_device(density_feat_chunk, device)
        chunk_density = network_query_fn(input_feat, None, density_feat_chunk, network_fn)
        densities.append(chunk_density)
    if densities:
        return concatenate(densities, dim=0)
    else:
        return concatenate([], dim=0)
```

**Parameters:**
- `chunk`: Default value is 5120 (1024 * 5) [S1, unofficial].

**Edge Cases and Pitfalls:**
- If `rays_pts` is empty, the function returns an empty tensor [G].
- Boundary conditions for the last chunk are handled by slicing, which naturally handles the remainder [S1, unofficial].
- Precision issues may arise if density values are extreme; appropriate data types should be used [G].

## Subtopics

### NeRF Density and RGB Query Function
A helper function used by ray marching to query density and optionally RGB at sample points along rays [S2, unofficial]. It converts `ray_indices` to long type, extracts ray origins and directions, computes sample positions as the midpoint between `t_starts` and `t_ends` along the ray direction, queries geometry for density (and feature if needed), and returns density as a tensor with an extra dimension [S2, unofficial]. This function is used to return both RGB and density for use in rendering [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is $O(N)$, where $N$ is the number of sample points, as each point is processed once in a chunked manner [G].
- Memory complexity is $O(C)$, where $C$ is the chunk size, as only a chunk of points and features is processed at a time [G].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Scales linearly with the number of sample points [G].
- Chunk size can be adjusted to balance memory usage and processing speed [G].

**Strengths and Limitations:**
- Strengths include efficient memory usage due to chunked processing, suitable for large-scale Point-NeRF training [S1, unofficial].
- Limitations include potential slight overhead from chunking and concatenation [G].

**When to Use:**
- Use when training Point-NeRF models with large numbers of sample points to avoid out-of-memory errors [S1, unofficial].

**When Not to Use:**
- Not suitable for scenarios where memory is not a constraint and simpler, non-chunked evaluation is preferred for simplicity [G].

## Background
Used in the context of differentiable and inverse volume rendering, specifically in radiance-field optimization procedures [G]. The method is part of the NeRF Training Loop, focusing on training ray marching and integration, and is an extension of chunked network evaluation techniques [S1, unofficial]. Origin details are not given in the sources.

## Sources
[S1] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
[S2] city-super/GSDF, https://github.com/city-super/GSDF, fetched 2026-10-27 (unofficial)

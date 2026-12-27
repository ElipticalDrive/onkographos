# Packed Tensor Representation

Also called: packed tensors, variable-length sample storage

## Overview
Packed Tensor Representation is a data layout technique used in volume rendering to store ray samples where the number of valid samples varies per ray, avoiding the memory inefficiency of fixed-size tensors with masks when large portions of space are empty [S1]. It packs per-sample data into a contiguous flattened tensor and stores metadata (start index and count) for each ray, enabling efficient batched processing [S2, S3, unofficial]. Unlike fixed-size storage or mask-based approaches, it eliminates padding for empty space, significantly reducing memory footprint [S1].

## How it works
**Inputs and Outputs:**
- Input: `data` tensor of shape $(n_{rays}, n_{samples}, D)$ containing per-sample attributes (e.g., color, density), and `mask` tensor of shape $(n_{rays}, n_{samples})$ indicating valid samples (boolean) [S3, unofficial]. Alternatively, `ray_indices` tensor of shape $(n_{samples})$ mapping each valid sample to its ray ID [S2, unofficial].
- Output: `packed_data` tensor of shape $(N_{valid}, D)$ containing only valid samples, and `packed_info` tensor of shape $(n_{rays}, 2)$ storing start index and count for each ray [S1][S3, unofficial].

**Data Structures:**
1. `packed_data`: Contiguous 1D array of valid samples. Shape: $(N_{valid}, D)$, where $N_{valid} = \sum_{i=0}^{n_{rays}-1} \text{count}_i$ [S1][S3, unofficial].
2. `packed_info`: Integer tensor of shape $(n_{rays}, 2)$. Column 0 stores the start index in `packed_data` for ray $i$. Column 1 stores the count of valid samples for ray $i$ [S2, S3, unofficial].

**Steps:**
1. **Validate Inputs:** Ensure `data` is 3D, `mask` shape matches `data`'s first two dimensions, and `mask` is boolean [S3, unofficial]. If using `ray_indices`, assert it is 1D [S2, S3, unofficial].
2. **Determine $n_{rays}$:** If not provided, infer $n_{rays} = \max(\text{ray\_indices}) + 1$ [S2, S3, unofficial].
3. **Filter Data:** Extract valid samples using the mask: `packed_data = data[mask]` [S3, unofficial].
4. **Compute Counts:** Calculate the number of valid samples per ray: `num_steps = mask.sum(dim=-1, dtype=torch.int32)` [S3, unofficial]. Alternatively, accumulate counts from `ray_indices`: `num_steps.scatter_add_(0, ray_indices, src=ones_like(ray_indices))` [S2, S3, unofficial].
5. **Compute Start Indices:** Compute cumulative sum of `num_steps`: `cum_steps = num_steps.cumsum(dim=0, dtype=torch.int32)` [S3, unofficial]. The start index for ray $i$ is `start_i = cum_steps[i] - num_steps[i]` (with `cum_steps[-1]` handling the last ray's end) [S3, unofficial]. Or compute `chunk_starts = chunk_cnts.cumsum(dim=0) - chunk_cnts` [S2, unofficial].
6. **Construct `packed_info`:** Stack start indices and counts: `packed_info = stack([start_indices, num_steps], dim=1)` [S2, S3, unofficial].

**Formulas:**
- $N_{valid} = \sum_{i=0}^{n_{rays}-1} \text{count}_i$
- $\text{packed\_info}[i, 0] = \sum_{j=0}^{i-1} \text{count}_j$ (with $\sum_{j=0}^{-1} = 0$)
- $\text{packed\_info}[i, 1] = \text{count}_i$

**Parameters:**
- `ray_indices`: LongTensor of shape $(n_{samples})$ [S2, unofficial].
- `n_rays`: Optional integer. If None, inferred [S2, S3, unofficial].

**Edge Cases and Pitfalls:**
- CPU inputs are not supported in some implementations (raises NotImplementedError) [S2, unofficial].
- The operation is not differentiable [S2, S3, unofficial].
- Precision issues may arise if $n_{rays}$ is very large, affecting index calculations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_tensor(data, mask, ray_indices=None, n_rays=None):
    """
    Pack per-ray data into a contiguous tensor.
    
    Args:
        data: Tensor of shape (n_rays, n_samples, D)
        mask: Boolean tensor of shape (n_rays, n_samples)
        ray_indices: Optional LongTensor of shape (n_samples) mapping valid samples to rays
        n_rays: Optional int. If None, inferred from ray_indices or data shape
        
    Returns:
        packed_data: Tensor of shape (N_valid, D)
        packed_info: Tensor of shape (n_rays, 2)
    """
    # Validate inputs
    assert data.dim() == 3, "Data must be 3D"
    assert mask.shape[:2] == data.shape[:2], "Mask shape must match data's first two dimensions"
    assert mask.dtype == torch.bool, "Mask must be boolean"
    
    if ray_indices is not None:
        assert ray_indices.dim() == 1, "ray_indices must be 1D"
        if n_rays is None:
            n_rays = int(ray_indices.max()) + 1
    else:
        if n_rays is None:
            n_rays = data.shape[0]
            
    # Filter data
    packed_data = data[mask]
    
    # Compute counts per ray
    if ray_indices is not None:
        # Use ray_indices to compute counts
        num_steps = torch.zeros(n_rays, dtype=torch.int32, device=data.device)
        src = torch.ones_like(ray_indices, dtype=torch.int32)
        num_steps.scatter_add_(0, ray_indices, src)
    else:
        # Use mask to compute counts
        num_steps = mask.sum(dim=-1, dtype=torch.int32)
        
    # Compute start indices
    cum_steps = num_steps.cumsum(dim=0, dtype=torch.int32)
    start_indices = cum_steps - num_steps
    # Handle the last ray's end if needed, but start_indices is sufficient for packing
    
    # Construct packed_info
    packed_info = torch.stack([start_indices, num_steps], dim=1)
    
    return packed_data, packed_info
```

## Subtopics

### [Partial Composite Storage](11434-partial-composite-storage.md)
Aggregates consecutive ray samples into a single representative entity, reducing data volume for transparent/empty space. Chosen when large portions of rays are empty.

### [Bottom-up Octree Construction](1590-bottom-up-construction.md)
Builds octrees from leaf nodes up. Chosen for efficient construction from sparse voxel data.

### [Octree Volume Structure](1978-octree-volume-structure.md)
Defines the node layout and traversal order. Chosen for standard octree-based rendering.

### [Octree Volume Compression](1979-octree-volume-compression.md)
Compresses octree node attributes. Chosen for reducing memory footprint of large scenes.

### [Sparse Voxel Octree Attribute Encoding (Neighbor)](2641-sparse-voxel-octree-attribute-encoding-neighbor.md)
Encodes attributes using neighbor information. Chosen for spatial coherence in attributes.

### [SVO Node Encoding](2705-svo-node-encoding.md)
Encodes SVO nodes compactly. Chosen for efficient storage of SVOs.

### [Sparse Voxel Octree Structure Encoding/Decoding](3012-sparse-voxel-octree-structure-encoding-decoding.md)
Encodes/decodes SVO structure. Chosen for network transmission or storage.

### [Hierarchical Data Structure Storage](3333-hierarchical-data-structure-storage.md)
General hierarchical storage. Chosen for multi-resolution data.

### [Sparse Volume Data Structures](6804-sparse-volume-data-structures.md)
Overview of sparse structures. Chosen for understanding the landscape.

### [Multi-Resolution Volumetric Mapping with Haar Wavelets](18656-multi-resolution-volumetric-mapping-with-haar-wavelets.md)
Uses Haar wavelets for multi-resolution. Chosen for smooth multi-resolution representation.

## Operating characteristics
- **Time Complexity:** $O(N_{valid})$ for packing, where $N_{valid}$ is the number of valid samples [S3, unofficial].
- **Memory Complexity:** $O(N_{valid} \cdot D + n_{rays} \cdot 2)$ for `packed_data` and `packed_info` [S1][S3, unofficial]. Significantly less than $O(n_{rays} \cdot n_{samples} \cdot D)$ when $N_{valid} \ll n_{rays} \cdot n_{samples}$ [S1].
- **Measured Performance:** Reduces memory usage in NeRFs with spatial skipping [S1].
- **Scaling:** Scales with the number of valid samples and rays [S3, unofficial].
- **Strengths:** Memory efficient for sparse data, enables batched processing [S1][S3, unofficial].
- **Limitations:** Not differentiable, requires CUDA in some implementations [S2, S3, unofficial].
- **When to Use:** When rays have varying numbers of valid samples and memory is a constraint [S1].
- **When Not to Use:** When differentiability is required or data is dense [S2, S3, unofficial].

## Background
Originated in NeRFs to support spatial skipping and varying sample counts per ray [S1]. Similar to approaches in Instant-NGP and PyTorch3D [S1]. Adopted in Nerfstudio for radiance fields [S1]. Implemented in NerfAcc [S2, unofficial] and RISE-SDF [S3, unofficial].

## Sources
[S1] NerfAcc: Efficient Sampling Accelerates NeRFs, https://doi.org/10.1109/iccv51070.2023.01699, fetched 2026-10-26
[S2] nerfstudio-project/nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S3] dehezhang2/RISE-SDF, https://github.com/dehezhang2/RISE-SDF, fetched 2026-10-27 (unofficial)

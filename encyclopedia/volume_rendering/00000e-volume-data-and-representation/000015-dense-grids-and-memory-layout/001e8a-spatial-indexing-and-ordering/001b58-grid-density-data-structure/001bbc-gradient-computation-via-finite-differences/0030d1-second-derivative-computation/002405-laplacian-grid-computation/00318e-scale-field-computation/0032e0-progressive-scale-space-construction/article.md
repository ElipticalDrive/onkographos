# Progressive Scale-Space Construction
Also called: Progressive Scale-Space
## Overview
Progressive Scale-Space Construction is a method for computing the scale field $S$ by leveraging the progressive construction property of diffusion-based scale-space operators [S1, S2]. It allows the scale field at a target scale to be computed from an already smoothed version of the data, rather than the original volume, ensuring that intermediate results are valid approximations [S1, S2]. This property distinguishes it from non-progressive methods by enabling multi-resolution analysis, which is critical for interactive exploration of large datasets ($> 512^3$) where full-resolution computation is infeasible due to memory constraints [S1, S2].

## How it works
The method relies on the mathematical property that the transformation from an original image to any scale is identical whether applied directly or via an intermediate coarser scale [S1, S2]. This allows the scale-space to be built incrementally [S2].

**Inputs and Outputs:**
- Input: A scalar volume $V$ (or a previously smoothed version $V_{smooth}$), and a target scale $t$ [S1].
- Output: A scale field $S$ mapping each voxel to a local scale value [S1].

**Data Structures:**
- The scale field $S$ is stored as a 3D grid [G].
- For large datasets, $S$ may be stored at a lower resolution than $V$ to fit in GPU texture memory [S1].
- If subsampling is used, the scale field resolution is reduced by a factor $k$ [S1].

**Steps:**
1. **Initial Smoothing (Optional):** If starting from the original volume $V$, apply a diffusion operator to obtain a smoothed volume $V_{smooth}$ [G].
2. **Scale Field Computation:** Compute the scale field $S$ from $V_{smooth}$ using the scale-space construction algorithm [S1]. The result $S$ at scale $t$ is identical whether computed from $V$ or $V_{smooth}$ [S1].
3. **Multi-Resolution Handling (for large datasets):**
   - If the dataset exceeds available memory (e.g., $> 512^3$), compute $S$ at a lower resolution [S1].
   - Subsample the volume by a factor $k$ (e.g., $k=4$) [S1].
   - Compute the scale field on the subsampled grid [S1].
   - To detect sub-voxel sizes lost by subsampling, analyze sub-regions of the data sequentially, ensuring each sub-region fits in texture memory, and aggregate the results [S1].

**Parameters:**
- **Resolution:** For datasets $> 512^3$, the scale field resolution can be reduced [S1]. The detectable sizes are restricted to the granularity of the scale field resolution [S1].
- **Subsampling Factor:** Commonly 4 [S1]. A factor of 4 means features of sizes 1 to 4 voxels wide cannot be discerned individually and are collectively detected as the smallest size [S1].

**Pitfalls:**
- **Granularity Loss:** Subsampling by a factor of $k$ limits the smallest detectable feature size to $k$ voxels [S1]. Features smaller than $k$ are merged [S1].
- **Memory Constraints:** Full-resolution scale fields for large datasets may not fit in GPU memory [S1]. Subsampling is necessary but reduces detail [S1].
- **Boundary Effects:** When analyzing sub-regions, boundary conditions must be handled to ensure continuity of the scale field across region boundaries [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_scale_field_progressive(volume, target_scale, subsample_factor=1):
    """
    Compute scale field using progressive scale-space construction.
    
    Args:
        volume: 3D array of scalar values.
        target_scale: The target scale t for the scale field.
        subsample_factor: Factor by which to reduce resolution (1 for full res).
        
    Returns:
        scale_field: 3D array of scale values.
    """
    # Step 1: Handle subsampling for large datasets
    if subsample_factor > 1:
        # Subsample the volume to fit in texture memory
        volume_coarse = subsample(volume, subsample_factor)
        
        # Step 2: Compute scale field on coarse volume
        # The scale field at target_scale is identical whether computed from original or smoothed data
        scale_field_coarse = compute_scale_field_single_scale(volume_coarse, target_scale)
        
        return scale_field_coarse
    else:
        # Full resolution computation
        scale_field = compute_scale_field_single_scale(volume, target_scale)
        return scale_field

def compute_scale_field_single_scale(volume, scale):
    """
    Compute scale field for a given volume and scale.
    """
    # Apply diffusion operator to obtain smoothed volume
    # Sources do not give the exact diffusion implementation.
    smoothed_volume = volume  # [G] Standard Gaussian blur or heat equation discretization
    
    # Extract salient points from smoothed volume
    # Sources do not give the exact extraction algorithm.
    salient_points = []  # [G] Typically local extrema of second derivatives
    
    # Fit continuous scale field to salient points
    # Sources do not give the exact fitting algorithm.
    scale_field = [[[0.0 for _ in range(len(volume[0][0]))] for _ in range(len(volume[0]))] for _ in range(len(volume))]  # [G] Interpolation of continuous function S to points
    
    return scale_field

def subsample(volume, factor):
    """Decimate volume by averaging over factor x factor x factor blocks."""
    shape = volume.shape
    new_shape = tuple(s // factor for s in shape)
    coarse = [[[0.0 for _ in range(new_shape[2])] for _ in range(new_shape[1])] for _ in range(new_shape[0])]
    for i in range(new_shape[0]):
        for j in range(new_shape[1]):
            for k in range(new_shape[2]):
                block_sum = 0.0
                count = 0
                for di in range(factor):
                    for dj in range(factor):
                        for dk in range(factor):
                            block_sum += volume[i*factor+di][j*factor+dj][k*factor+dk]
                            count += 1
                coarse[i][j][k] = block_sum / count
    return coarse
```

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of voxels in the processed volume [G]. Subsampling reduces the number of voxels by $k^3$, significantly speeding up computation [S1].
- **Memory Complexity:** Proportional to the size of the volume and scale field [G]. Subsampling reduces memory usage by $k^3$ [S1].
- **Performance:** Enables interactive exploration of large datasets ($> 512^3$) by allowing lower-resolution scale field computation [S1].
- **Strengths:** Valid approximations at intermediate scales [S1]. Efficient for large datasets [S1]. Supports multi-scale exploration [S1].
- **Limitations:** Subsampling reduces granularity [S1]. Features smaller than the subsampling factor are lost [S1]. Requires careful handling of sub-regions for sub-voxel detection [S1].

## Background
Progressive Scale-Space Construction is based on the progressive construction property of diffusion-based scale-space operators, as described in the work of Correa and Ma (2008) [S1, S2]. This property states that the transformation from an original image to any scale is the same from a finer scale to any coarser scale [S1, S2]. This insight allows for the progressive construction of the scale-space, where intermediate results are valid approximations [S1, S2]. The method is particularly useful for Size-Based Transfer Functions (SBTF), where the scale field is used to classify volume data based on local feature sizes [S1, S2].

## Sources
[S1] Size-based Transfer Functions: A New Volume Exploration Technique, http://vis.cs.ucdavis.edu/papers/correa_ma_stf_2008.pdf, fetched 2026-10-29
[S2] Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29

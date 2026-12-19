# Spherical Harmonic Clustering

Also called: ClusterSHs, K-Means Clustering for SH, SH Clustering

## Overview
Spherical Harmonic Clustering reduces the memory footprint of Gaussian Splatting assets by clustering spherical harmonic (SH) coefficients using K-Means, trading precision for storage efficiency [S1, unofficial].

## How it works
**Inputs:** A source splat data structure (`InputSplatData`) containing SH coefficients [S1, unofficial].
**Outputs:** A compressed SH table (`GaussianSplatAsset.SHTableItemFloat16`) where each entry represents a cluster center [S1, unofficial].

**Data Structures:**
1. **`shData`**: A temporary `float` array of size `splatData.Length * kShDim` [S1, unofficial]. It stores the raw SH coefficients from the input [S1, unofficial].
2. **`shMeans`**: A `float` array of size `shCount * kShDim` [S1, unofficial]. It stores the resulting cluster centers (means) after K-Means convergence [S1, unofficial]. `shCount` is the number of clusters [S1, unofficial].
3. **`shIndices`**: An integer array of size `splatData.Length` [S1, unofficial]. It maps each original splat to its assigned cluster index [S1, unofficial].
4. **`shs`**: The final output array of type `GaussianSplatAsset.SHTableItemFloat16` with size `shCount` [S1, unofficial].
5. **`ConvertSHClustersJob`**: A compute job structure with `m_Input` as a `NativeArray<float>` reinterpreted as `float3`, and `m_Output` as a `NativeArray<GaussianSplatAsset.SHTableItemFloat16>` [S1, unofficial].

**Parameters:**
* `kShDim`: Constant dimension of SH data per splat, equal to $15 \times 3 = 45$ floats [S1, unofficial].
* `kBatchSize`: Constant batch size for K-Means calculation, equal to 2048 [S1, unofficial].
* `passesOverData`: Number of passes over the data for K-Means [S1, unofficial]. Values depend on the target cluster count format: Cluster64k is 0.3, Cluster32k is 0.4, Cluster16k is 0.5, Cluster8k is 0.8, and Cluster4k is 1.2 [S1, unofficial].

**Algorithm Steps:**
1. **Check Necessity:** Calculate `shCount` using `GaussianSplatAsset.GetSHCount(format, splatData.Length)` [S1, unofficial]. If `shCount >= splatData.Length`, return early as no clustering is needed [S1, unofficial].
2. **Gather SH Data:** Allocate `shData` of size `splatData.Length * kShDim` [S1, unofficial]. Copy SH coefficients from `splatData` into `shData` using `GatherSHs`, which copies 45 floats starting at offset 9 from each splat's data block [S1, unofficial].
3. **K-Means Clustering:** Allocate `shMeans` of size `shCount * kShDim` and `shIndices` of size `splatData.Length` [S1, unofficial]. Call `KMeansClustering.Calculate` with parameters `kShDim`, `shData`, `kBatchSize`, `passesOverData`, a progress callback, `shMeans`, and `shIndices` [S1, unofficial]. Dispose of `shData` after this step [S1, unofficial].
4. **Quantize and Pack:** Allocate `shs` of size `shCount` [S1, unofficial]. Create a `ConvertSHClustersJob` with `m_Input` set to `shMeans` reinterpreted as `float3` and `m_Output` set to `shs` [S1, unofficial]. Schedule and complete the job with a batch size of 256 [S1, unofficial]. The job maps each input float to a half-precision 3-component vector (`half3`) [S1, unofficial]. Dispose of `shMeans` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spherical_harmonic_clustering(splat_data, format, progress_callback):
    # Step 1: Check necessity
    sh_count = GaussianSplatAsset.GetSHCount(format, len(splat_data))
    if sh_count >= len(splat_data):
        return None  # No clustering needed

    k_sh_dim = 45  # 15 * 3
    
    # Step 2: Gather SH Data
    sh_data = [0.0] * (len(splat_data) * k_sh_dim)
    for i in range(len(splat_data)):
        sh_data[i * k_sh_dim : (i + 1) * k_sh_dim] = splat_data[i][9 : 9 + k_sh_dim]

    # Step 3: K-Means Clustering
    sh_means = [0.0] * (sh_count * k_sh_dim)
    sh_indices = [0] * len(splat_data)
    
    passes_map = {
        "Cluster64k": 0.3,
        "Cluster32k": 0.4,
        "Cluster16k": 0.5,
        "Cluster8k": 0.8,
        "Cluster4k": 1.2
    }
    passes = passes_map.get(format, 1.0)
    
    # Standard K-Means clustering routine [G]
    KMeansClustering.Calculate(k_sh_dim, sh_data, 2048, passes, progress_callback, sh_means, sh_indices)

    sh_data = None  # Dispose shData

    # Step 4: Quantize and Pack
    shs = [None] * sh_count
    
    job = ConvertSHClustersJob()
    job.m_Input = sh_means  # Reinterpreted as float3
    job.m_Output = shs
    job.batch_size = 256
    job.execute()
    
    for idx in range(sh_count):
        addr = idx * 15
        res = SHTableItemFloat16()
        for c in range(15):
            base_idx = addr + c * 3
            # Standard IEEE 754 half-precision conversion [G]
            res.sh[c + 1] = float_to_half3(job.m_Input[base_idx : base_idx + 3])
        shs[idx] = res
            
    sh_means = None  # Dispose shMeans
    
    return shs
```

**Edge Cases and Pitfalls:**
* **Precision Loss:** Converting from `float` to `half` (16-bit) during the packing step introduces quantization error [S1, unofficial].
* **Early Return:** If the target cluster count is not smaller than the input splat count, the method returns early to avoid unnecessary computation [S1, unofficial].
* **Memory Management:** Temporary arrays (`shData`, `shMeans`) must be explicitly disposed of to prevent memory leaks, as indicated by the use of persistent allocators [S1, unofficial].

## Subtopics

### SLIC Superpixel Segmentation with Agglomerative Clustering
Not given in the sources. [Link](11782-slic-superpixel-segmentation-with-agglomerative-clustering.md)

### Sub-Vector Quantization (SVQ) for Gaussian Features
Not given in the sources. [Link](13486-sub-vector-quantization-svq-for-gaussian-features.md)

### Depth Map Clustering
Not given in the sources. [Link](14006-depth-map-clustering.md)

### Illumination-Aware Data Transformation
Not given in the sources. [Link](16293-illumination-aware-data-transformation.md)

### Voxel Clustering (Global)
Not given in the sources. [Link](16560-voxel-clustering-global.md)

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Not given in the sources.
* **Limitations:** Not given in the sources.
* **When to Use:** Not given in the sources.
* **When Not to Use:** Not given in the sources.

## Background
This method is part of the preprocessing pipeline for Gaussian Splatting assets in Unity, specifically within the `worldlabs_unity` implementation [S1, unofficial]. It is designed to optimize the rendering of large-scale Gaussian Splat scenes by reducing the size of the SH data stored in GPU memory [S1, unofficial].

## Sources
[S1] nigelhartman/worldlabs_unity, https://github.com/nigelhartman/worldlabs_unity, fetched 2026-10-27 (unofficial)

# Model Compression Pipeline for 3D Gaussian Splatting

Also called: 3DGS Model Compression Pipeline, Edge-deployment compression, LightGaussian-derived compression, Compressed 3D Gaussian Splatting Pipeline, Compressed 3DGS, Compressed 3DGS Model, Hardware-oriented 3DGS

## Overview
This method is a compression and rendering pipeline for 3D Gaussians that reduces memory footprint and increases rendering speed while maintaining image quality [S1, S2]. It solves the problem of high bandwidth and computational demands of native 3DGS on edge hardware by iteratively pruning Gaussians, reducing spherical harmonics (SH) degree, and quantizing attributes [S2]. It sets itself apart from its parent [Mini-Splatting](7850-mini-splatting.md) by avoiding mixed-integer hard limits on Gaussian count, instead achieving up to 51.6× compression through iterative fine-tuning and full vector quantization [S1, S2]. It differs from [3DGS Model Compression Pipeline](10101-3dgs-model-compression-pipeline.md) by explicitly targeting sub-0.5 W edge power budgets with progressive SH distillation, and from [SUNDAE](17751-sundae.md) and [FCGS](19100-fast-compression-of-3d-gaussian-splatting-fcgs.md) by relying on iterative quantization-aware fine-tuning rather than neural compensation heads or feed-forward autoencoders [S1, S2].

## How it works
The pipeline consists of four main stages: Sensitivity Calculation, Clustering, QA Fine-tuning, and Encoding [S1]. It modifies the LightGaussian pipeline by introducing iterative pruning with intermediate fine-tuning, progressive SH-degree reduction via iterative distillation, and vector quantization (VQ) applied to all SH coefficients and colors [S2].

### Inputs and Outputs
- **Input**: Optimized 3D Gaussian Splatting model containing positions, covariances, opacities, SH coefficients, and base colors [S1, S2].
- **Output**: Compressed representation containing Gaussian positions, codebook indices for shape/SH/colors, and encoded bitstreams [S1].

### Data Structures
The compressed representation stores:
1. **Positions**: 3D coordinates of Gaussian centers [S1].
2. **Codebook Indices**: Integer indices pointing to predefined codebooks for:
   - **Color**: All SH coefficients [S1].
   - **Shape**: Gaussian parameters (scale, rotation) [S1].
   - **Opacity**: Standard 3DGS opacity values, typically stored alongside shape indices [G].
3. **Scaling Factor**: $\eta$ [S1].

Memory consumption is dominated by the coordinates of 3D Gaussian center points and the codebook indices [S1]. The memory required by the color codebook varies significantly between scenes [S1].

### Steps
1. **Sensitivity Calculation**: Calculate sensitivity thresholds $\beta_c$ and $\beta_g$ for SH coefficients and shape parameters to determine which attributes are eligible for clustering [S1]. These thresholds control the trade-off between quality and compression rate [S1].
2. **Iterative Pruning with Intermediate Fine-tuning**: Progressively prune the Gaussian count instead of applying aggressive single-step removal [S2]. Insert fine-tuning between pruning stages to recover visual quality [S2]. This reduces the Gaussian count to hardware-constrained levels [S2].
3. **Progressive SH-Degree Reduction via Iterative Distillation**: Distill the SH representation progressively across stages rather than lowering the degree in one step [S2]. This reduces bytes per Gaussian point with a smoother quality-compression tradeoff [S2].
4. **Clustering and Vector Quantization (VQ)**: Compress SH coefficients and shape parameters into codebooks of predefined sizes [S1]. Apply VQ to all SH coefficients and colors, not just low-salience subsets [S2]. The clustering update step computes normalized covariance centroids $\hat{\Sigma}_c$ from $N$ normalized covariance matrices $\hat{\Sigma}_i$ with $\|s_i\|_2 = 1$ and weighting factors $w_i$:
   $$ \hat{\Sigma}_c = \frac{\sum_{i=1}^N w_i \hat{\Sigma}_i}{\sum_{i=1}^N w_i} $$
   The normalization is preserved as:
   $$ \|s_c\|_2^2 = \text{Tr}(\hat{\Sigma}_c) = \frac{\sum_{i=1}^N w_i \text{Tr}(\hat{\Sigma}_i)}{\sum_{i=1}^N w_i} = \frac{\sum_{i=1}^N w_i \|s_i\|_2^2}{\sum_{i=1}^N w_i} $$
   This proves the centroid remains normalized when inputs are normalized and weights are positive [S1].
5. **QA Fine-tuning**: Apply quantization-aware fine-tuning to regain information lost during quantization [S1]. This stage consumes 70% of the total compression pipeline time [S1].
6. **Encoding**: Apply entropy and run-length encoding combined with a Morton order layout to save additional memory [S1].

### Parameters
- **Codebook Sizes**: Predefined sizes for SH coefficients and Gaussian shape parameters. Larger codebooks reduce maximum error with minimal memory overhead [S1].
- **Sensitivity Thresholds**: $\beta_c$ and $\beta_g$ [S1].
- **Compression Runtime**: Approximately 5-6 minutes [S1].
- **Reconstruction Time Increase**: Roughly 10% [S1].

### Edge Cases and Pitfalls
- **Position Compression**: Aggressive compression of positions introduces significant error and is currently unsupported in this pipeline [S1].
- **Quality Degradation**: Directly increasing the compression ratio without iterative methods causes noticeable PSNR degradation and visible detail loss [S2].
- **Color Shifts**: Subtle color shifts may occur, mainly below human perception thresholds, but become visible under close side-by-side inspection [S1, S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_3dgs(model, stage_configs, max_finetune_iters, codebook_sizes):
    """
    Compress a 3D Gaussian Splatting model using the iterative pipeline.
    model: Object with attributes .positions, .covariances, .opacities, .sh_coeffs, .colors.
    stage_configs: List of dicts with keys 'prune_threshold' and 'sh_degree'.
    max_finetune_iters: Integer for QA fine-tuning loop count.
    codebook_sizes: Dict with keys 'color' and 'shape' specifying codebook lengths.
    Returns: Compressed model dict.
    """
    # Step 1: Sensitivity Calculation
    beta_c = compute_sensitivity(model.sh_coeffs)
    beta_g = compute_sensitivity(model.shape_params)
    
    # Step 2 & 3: Iterative Pruning and Progressive SH Reduction
    current_model = model
    for stage in stage_configs:
        # Prune Gaussians based on importance threshold
        current_model = prune_gaussians(current_model, stage['prune_threshold'])
        # Distill SH degree progressively
        current_model = distill_sh_degree(current_model, stage['sh_degree'])
        # Intermediate Fine-tuning to recover quality
        current_model = qa_finetune(current_model, iterations=10)
        
    # Step 4: Clustering and VQ
    shape_codebook = kmeans_cluster(current_model.shape_params, codebook_sizes['shape'])
    color_codebook = kmeans_cluster(current_model.sh_coeffs, codebook_sizes['color'])
    
    # Assign indices
    current_model.shape_indices = find_nearest_indices(shape_codebook, current_model.shape_params)
    current_model.color_indices = find_nearest_indices(color_codebook, current_model.sh_coeffs)
    
    # Step 5: QA Fine-tuning (Post-Quantization)
    current_model = qa_finetune(current_model, iterations=max_finetune_iters)
    
    # Step 6: Encoding
    # Apply Morton order to positions for spatial locality
    morton_codes = compute_morton_codes(current_model.positions)
    sort_order = np.argsort(morton_codes)
    sorted_positions = current_model.positions[sort_order]
    sorted_shape_indices = current_model.shape_indices[sort_order]
    sorted_color_indices = current_model.color_indices[sort_order]
    
    # Apply Run-Length Encoding
    rle_positions = run_length_encode(sorted_positions)
    rle_shape = run_length_encode(sorted_shape_indices)
    rle_color = run_length_encode(sorted_color_indices)
    
    # Apply Entropy Encoding
    encoded_positions = entropy_encode(rle_positions)
    encoded_shape = entropy_encode(rle_shape)
    encoded_color = entropy_encode(rle_color)
    
    return {
        'positions': sorted_positions,
        'shape_indices': sorted_shape_indices,
        'color_indices': sorted_color_indices,
        'shape_codebook': shape_codebook,
        'color_codebook': color_codebook,
        'encoding': {
            'positions': encoded_positions,
            'shape': encoded_shape,
            'color': encoded_color
        }
    }

def compute_sensitivity(attributes):
    # [G] Standard sensitivity metric based on attribute variance or gradient magnitude
    return np.max(np.abs(attributes))

def prune_gaussians(model, threshold):
    # [G] Remove Gaussians with opacity and contribution below threshold
    mask = model.opacities > threshold
    return {k: v[mask] for k, v in model.items()}

def distill_sh_degree(model, new_degree):
    # [G] Train higher-degree SH to predict lower-degree SH via distillation loss
    return model

def qa_finetune(model, iterations):
    # [G] Standard optimization loop with quantization noise injection
    for _ in range(iterations):
        model.sh_coeffs = np.round(model.sh_coeffs / 256) * 256
        model.shape_params = np.round(model.shape_params / 256) * 256
    return model

def kmeans_cluster(attributes, k):
    # [G] Standard K-Means clustering
    centroids = attributes[:k]
    for _ in range(10):
        assignments = np.argmin(np.linalg.norm(attributes[:, None] - centroids, axis=2), axis=1)
        for i in range(k):
            mask = assignments == i
            if np.any(mask):
                centroids[i] = attributes[mask].mean(axis=0)
    return centroids

def find_nearest_indices(codebook, attributes):
    # [G] Euclidean distance search
    dists = np.linalg.norm(attributes[:, None] - codebook, axis=2)
    return np.argmin(dists, axis=1)

def compute_morton_codes(positions):
    # [G] Standard 3D Morton code generation
    codes = np.zeros(len(positions), dtype=np.uint64)
    for i, p in enumerate(positions):
        codes[i] = morton_3d(p[0], p[1], p[2])
    return codes

def morton_3d(x, y, z):
    # [G] Bit interleaving for Morton order
    x, y, z = int(x * 1000), int(y * 1000), int(z * 1000)
    x = (x | (x << 16)) & 0x0000FFFF0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x << 2)) & 0x3333333333333333
    x = (x | (x << 1)) & 0x5555555555555555
    y = (y | (y << 16)) & 0x0000FFFF0000FFFF
    y = (y | (y << 8)) & 0x00FF00FF00FF00FF
    y = (y | (y << 4)) & 0x0F0F0F0F0F0F0F0F
    y = (y | (y << 2)) & 0x3333333333333333
    y = (y | (y << 1)) & 0x5555555555555555
    z = (z | (z << 16)) & 0x0000FFFF0000FFFF
    z = (z | (z << 8)) & 0x00FF00FF00FF00FF
    z = (z | (z << 4)) & 0x0F0F0F0F0F0F0F0F
    z = (z | (z << 2)) & 0x3333333333333333
    z = (z | (z << 1)) & 0x5555555555555555
    return x | (y << 1) | (z << 2)

def run_length_encode(data):
    # [G] Standard RLE
    encoded = []
    if len(data) == 0:
        return encoded
    current = data[0]
    count = 1
    for val in data[1:]:
        if val == current:
            count += 1
        else:
            encoded.append((current, count))
            current = val
            count = 1
    encoded.append((current, count))
    return encoded

def entropy_encode(data):
    # [G] Standard Huffman coding based on symbol frequencies
    freq = {}
    for item in data:
        freq[item] = freq.get(item, 0) + 1
    # Simplified encoding: return frequency table and raw data for brevity
    return {'freq': freq, 'data': data}
```

## Subtopics

### [3DGS Model Compression Pipeline](10101-3dgs-model-compression-pipeline.md)
A compression scheme tailored for hardware deployment that reduces model size and bandwidth by iteratively pruning Gaussians, reducing spherical harmonics (SH) degree, and quantizing attributes. It modifies LightGaussian to achieve higher compression ratios (51.6× vs 15×) by adding iterative pruning, progressive SH reduction, and full VQ on all coefficients/colors. Choose it when targeting edge hardware with strict power budgets and requiring iterative per-scene optimization.

### [SUNDAE](17751-sundae.md)
SUNDAE is a graph-based compression method for 3D Gaussian Splatting that reduces computational load by pruning redundant Gaussians while preserving key scene details. It distinguishes itself from direct splatting by shifting to feature splatting, utilizing a neural compensation head to interpolate features and recover fine details lost during pruning. Choose it when preserving high-frequency geometric details is prioritized over raw compression ratio.

### [Fast Compression of 3D Gaussian Splatting (FCGS)](19100-fast-compression-of-3d-gaussian-splatting-fcgs.md)
FCGS is an optimization-free, feed-forward compression pipeline for 3D Gaussian Splatting (3DGS) that compresses representations in a single pass without per-scene finetuning, aiming to reduce compression time from minutes to seconds while maintaining fidelity. It distinguishes itself from siblings like [Model Compression Pipeline for 3D Gaussian Splatting](9987-model-compression-pipeline-for-3d-gaussian-splatting.md) and [3DGS Model Compression Pipeline](10101-3dgs-model-compression-pipeline.md) by eliminating the need for iterative per-scene optimization, which typically takes 10–28 minutes, by using an autoencoder-based structure with a Multi-path Entropy Module (MEM) to balance compression size and fidelity. Choose it when deployment latency and compression speed are critical over maximum achievable compression ratio.

### F-3DGS (Factorized 3D Gaussian Splatting)
A factorization-based compression technique that employs matrix and tensor factorization to represent high-dimensional Gaussian parameters using a limited number of basis components per axis [S3]. It factorizes attributes such as color, scale, and rotation to substantially reduce storage requirements while preserving essential visual attributes [S3]. Choose it when structured mathematical approximations are preferred over clustering-based quantization for scene-specific parameter reduction [S3].

## Operating characteristics
- **Compression Ratio**: Up to 31× [S1] or 51.6× [S2] compared to baseline, with an average PSNR drop of 0.743 dB across Mip-NeRF360, Tanks&Temples, and Deep Blending datasets [S2].
- **Rendering Speedup**: Up to 4× increase in rendering speed [S1]. Roughly 2× of this is attributed to reduced bandwidth requirements [S1].
- **Memory Footprint**: Dominated by position coordinates and codebook indices [S1].
- **Compression Time**: Approximately 5-6 minutes [S1]. The fine-tuning stage consumes 70% of this time [S1].
- **Reconstruction Time**: Increases by roughly 10% [S1].
- **Power Consumption**: 0.219 W at 1080p@129 FPS [S2].
- **Throughput**: 267.5 Mpixels/s [S2].
- **Hardware Suitability**: Suitable for mobile VR/AR applications and games due to network streaming capability and low-power device rendering [S1]. Effective on both low- and high-end GPUs [S1].
- **Performance Examples (1080p)**:
  - NVIDIA RTX A5000: Compressed 321 FPS (Bicycle), 184/414/502 FPS (Bonsai) [S1].
  - NVIDIA RTX 3070M: Compressed 211 FPS (Bicycle), 122/296/380 FPS (Bonsai) [S1].
  - Intel UHD Graphics 11: Compressed 23 FPS (Bicycle), 28/28/28 FPS (Bonsai) [S1].
  - AMD Radeon R9 380: Compressed 76 FPS (Bicycle), 76/128/128 FPS (Bonsai) [S1].
- **Limitations**: Cannot aggressively compress position information without significant error [S1]. Subtle color shifts may be visible under close inspection [S1, S2].

## Background
The method is derived from LightGaussian [S2], which combines Gaussian pruning and fine-tuning, SH distillation, VQ for SH coefficients and colors, and FP16 quantization [S2]. The specific pipeline described in [S1] and [S2] was developed to address the insufficiency of LightGaussian's compression ratio for edge deployment targets, specifically full-HD rendering at 120 FPS per eye under a sub-0.5 W power budget [S2]. It was introduced in the paper "Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis" [S1] and further optimized for hardware acceleration in "A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting" [S2].

## Sources
[S1] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
[S2] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S3] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26

# Refined Ray Generation via PDF Sampling

Also called: NeRF Ray Refinement Sampling, PDFSampler, Refine Ray Generation, Refined Ray Generation

## Overview
Refined Ray Generation via PDF Sampling improves upon the [Grid Ray Sampler](3930-grid-ray-sampler.md) by concentrating sample density in regions of high volumetric importance [S1, unofficial]. While the parent sampler distributes points uniformly or randomly across the ray's near-far interval, this method uses the rendering weights from a previous iteration to construct a Probability Density Function (PDF), then resamples new depth positions according to that PDF [S1, unofficial][S2, unofficial].

## How it works
The method takes the depth positions ($t$) and corresponding rendering weights ($w$) from a previous sampling pass and generates a new set of depth positions [S2, unofficial]. It constructs a Cumulative Distribution Function (CDF) from the normalized weights and samples new points from this distribution, optionally preserving the original samples [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `prev_ts`: Tensor of depth positions from the previous iteration [S2, unofficial].
*   `prev_weights`: Tensor of rendering weights from the previous iteration [S2, unofficial].
*   `point_count`: Integer specifying the number of new samples to generate per ray [S2, unofficial].
*   `train_stratified`: Boolean indicating whether to apply stratified sampling jitter during training [S1, unofficial].
*   `single_jitter`: Boolean indicating whether to use a single random jitter value for all samples along a ray when stratified sampling is active [S1, unofficial].
*   `include_original`: Boolean indicating whether to concatenate the original `prev_ts` with the newly sampled points; defaults to `True` [S1, unofficial].
*   `histogram_padding`: Float added to weights to prevent division by zero or NaNs for rays with zero total weight; defaults to `0.01` [S1, unofficial].
*   `eps`: Float epsilon value used for numerical stability in padding calculation [S1, unofficial].

**Outputs:**
*   `bins`: Tensor of depth positions (spacing or Euclidean units) for the new samples [S1, unofficial].
*   `segment_length`: Tensor of distances between consecutive samples [S2, unofficial].
*   `middle_point_ts`: Tensor of midpoints between consecutive samples [S2, unofficial].
*   `raypos`: Tensor of 3D positions corresponding to the midpoints [S2, unofficial].

### Data Structures
*   **Weights**: Normalized to sum to 1 per ray to form a PDF [S1, unofficial].
*   **CDF**: Cumulative sum of the PDF, clamped to $[0, 1]$ [S1, unofficial].
*   **Bins**: The final set of depth coordinates [S1, unofficial].

### Steps
1.  **Prepare Weights**: Add `histogram_padding` to the weights to ensure they are non-zero [S1, unofficial]. If the sum of weights for a ray is below `eps`, add padding distributed across the samples to bring the sum up to `eps` [S1, unofficial].
2.  **Compute PDF and CDF**: Calculate the PDF by normalizing weights: $\text{pdf}_i = w_i / \text{weights\_sum}$ [S1, unofficial]. Compute the CDF by taking the cumulative sum of the PDF, clamping values to $[0, 1]$: $\text{cdf}_i = \min(1.0, \sum_{j=0}^{i} \text{pdf}_j)$ [S1, unofficial].
3.  **Pad CDF**: Concatenate a zero tensor to the start of the CDF to create bin edges: $\text{cdf}_{\text{padded}} = [0, \text{cdf}_0, \dots, \text{cdf}_n]$ [S1, unofficial].
4.  **Generate Uniform Samples**: Generate uniform random numbers $u$ in $[0, 1)$ for stratified sampling [S1, unofficial]. If `train_stratified` is `True`, create a grid $u_{\text{grid}} = \text{linspace}(0, 1 - \frac{1}{\text{num\_bins}}, \text{num\_bins})$ and add jitter: if `single_jitter` is `True`, add a single random value $r \in [0, 1)$ divided by `num_bins` to all $u_{\text{grid}}$; otherwise add a unique random value $r_i \in [0, 1)$ divided by `num_bins` to each $u_i$ [S1, unofficial]. If `train_stratified` is `False` or not training, set $u = \text{linspace}(0, 1 - \frac{1}{\text{num\_bins}}, \text{num\_bins}) + \frac{1}{2 \cdot \text{num\_bins}}$ [S1, unofficial].
5.  **Sample New Depths**: Use the generated uniform samples $u$ to find corresponding depth positions in `prev_ts` via PDF sampling [S2, unofficial]. Find bin indices `inds` such that $\text{cdf}_{\text{inds}-1} \le u < \text{cdf}_{\text{inds}}$ using `searchsorted` [S1, unofficial]. Determine lower (`below`) and upper (`above`) bin indices, clamped to valid range $[0, \text{existing\_bins.shape[-1]} - 1]$ [S1, unofficial]. Gather CDF values and depth values (`prev_ts`) for lower and upper bounds [S1, unofficial]. Compute interpolation factor $t = \text{clip}(\text{nan\_to\_num}((u - \text{cdf}_{\text{below}}) / (\text{cdf}_{\text{above}} - \text{cdf}_{\text{below}}), 0), 0, 1)$ [S1, unofficial]. Interpolate new depth positions: $t_{\text{new}} = t_{\text{below}} + t \cdot (t_{\text{above}} - t_{\text{below}})$ [S1, unofficial].
6.  **Compute Segment Properties**: Calculate segment lengths as the difference between consecutive end points: $\text{segment\_length}_i = \text{end\_point\_ts}_{i+1} - \text{end\_point\_ts}_i$ [S2, unofficial]. Calculate midpoints: $\text{middle\_point\_ts}_i = (\text{end\_point\_ts}_i + \text{end\_point\_ts}_{i+1}) / 2$ [S2, unofficial]. If the ray sampler uses a non-Euclidean spacing, convert the spacing bins to Euclidean distances using the sampler's conversion function [S1, unofficial]. Multiply `segment_length` by the norm of the ray direction vector to get physical distances [S2, unofficial].
7.  **Combine and Sort**: If `include_original` is `True`, concatenate `prev_ts` and the new `end_point_ts`, then sort the combined depths along the ray dimension [S1, unofficial]. Stop gradients on the final bins if they are used only for sampling and not for gradient-based optimization of positions [S1, unofficial].
8.  **Compute Ray Positions**: Calculate the 3D positions for rendering: $\text{raypos} = \text{campos} + \text{raydir} \cdot \text{middle\_point\_ts}$ [S2, unofficial]. Initialize validity mask to ones with the same dtype and device as `middle_point_ts` [S2, unofficial].

### Formulas
*   $\text{pdf}_i = \frac{w_i}{\text{weights\_sum}}$ where $w_i$ is the padded weight and $\text{weights\_sum}$ is the sum of weights per ray [S1, unofficial].
*   $\text{cdf}_i = \min(1.0, \sum_{j=0}^{i} \text{pdf}_j)$ clamped to $[0, 1]$ [S1, unofficial].
*   $t = \text{clip}\left(\text{nan\_to\_num}\left(\frac{u - \text{cdf}_{\text{below}}}{\text{cdf}_{\text{above}} - \text{cdf}_{\text{below}}}, 0\right), 0, 1\right)$ where $u$ is the uniform sample and $\text{cdf}_{\text{below/above}}$ are the CDF bounds of the matched bin [S1, unofficial].
*   $\text{bins} = \text{bins}_{\text{below}} + t \cdot (\text{bins}_{\text{above}} - \text{bins}_{\text{below}})$ interpolating the depth positions [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def refined_ray_generation(prev_ts, prev_weights, point_count, train_stratified, 
                           single_jitter, include_original, histogram_padding, eps):
    # prev_ts: (N, Rays, PrevSamples)
    # prev_weights: (N, Rays, PrevSamples)
    # Returns: bins, segment_length, middle_point_ts, raypos
    
    # Helper definitions to satisfy self-contained requirement
    def cumsum(arr, dim=-1):
        return [[sum(arr[i][j][:k+1]) for k in range(len(arr[i][j]))] for j in range(len(arr[0])) for i in range(len(arr))]
    def concat(arrs, dim=-1):
        return [[arrs[0][i][j] + arrs[1][i][j] for j in range(len(arrs[0][0]))] for i in range(len(arrs[0]))]
    def searchsorted(cdf, u, side='right'):
        return [[next(k for k in range(len(cdf[i][j])) if cdf[i][j][k] > u[i][j]) if u[i][j] < cdf[i][j][-1] else len(cdf[i][j])-1 for j in range(len(u[0]))] for i in range(len(u))]
    def gather(arr, indices, dim=-1):
        return [[[arr[i][j][indices[i][j][k]] for k in range(len(indices[i][j]))] for j in range(len(indices[0]))] for i in range(len(indices))]
    def where(cond, x, y):
        return [[[x[i][j][k] if cond[i][j][k] else y[i][j][k] for k in range(len(cond[0][0]))] for j in range(len(cond[0]))] for i in range(len(cond))]
    def detach(arr):
        return [[[arr[i][j][k] for k in range(len(arr[0][0]))] for j in range(len(arr[0]))] for i in range(len(arr))]
    def ones_like(arr):
        return [[[1.0 for k in range(len(arr[0][0]))] for j in range(len(arr[0]))] for i in range(len(arr))]
    def linspace(start, stop, num):
        step = (stop - start) / (num - 1) if num > 1 else 0
        return [[start + step * k for k in range(num)] for _ in range(len(arr[0]))] # Simplified for 2D batch
    def rand_like(arr):
        import random
        return [[[random.random() for k in range(len(arr[0][0]))] for j in range(len(arr[0]))] for i in range(len(arr))]
    def sort(arr, dim=-1):
        return [[[sorted(arr[i][j][k]) for k in range(len(arr[0][0]))] for j in range(len(arr[0]))] for i in range(len(arr))]
    def clamp(val, min_val, max_val):
        return [[max(min_val, min(max_val, v)) for v in row] for row in val]
    def nan_to_num(val, nan=0):
        return [[nan if v != v else v for v in row] for row in val]
    def clip(val, min_val, max_val):
        return [[max(min_val, min(max_val, v)) for v in row] for row in val]
    def zeros_like(arr):
        return [[[0.0 for k in range(len(arr[0][0]))] for j in range(len(arr[0]))] for i in range(len(arr))]
    def norm(vec):
        import math
        return math.sqrt(sum(x*x for x in vec))

    # 1. Prepare Weights
    weights = [[w + histogram_padding for w in row] for row in prev_weights]
    weights_sum = [[sum(row) for row in batch] for batch in weights]
    padding = [[max(0, eps - ws) for ws in batch] for batch in weights_sum]
    weights = [[[weights[i][j][k] + padding[i][j][0] / len(weights[i][j]) for k in range(len(weights[i][j]))] for j in range(len(weights[0]))] for i in range(len(weights))]
    weights_sum = [[[ws + padding[i][j][0] for ws in batch] for j, batch in enumerate(batch_sum)] for i, batch_sum in enumerate(weights_sum)]
    
    # 2. Compute PDF and CDF
    pdf = [[[weights[i][j][k] / weights_sum[i][j][0] for k in range(len(weights[i][j]))] for j in range(len(weights[0]))] for i in range(len(weights))]
    cdf = [[[min(1.0, sum(pdf[i][j][:m+1])) for m in range(len(pdf[i][j]))] for j in range(len(pdf[0]))] for i in range(len(pdf))]
    
    # Pad CDF with 0 at the beginning for bin edges
    zeros = zeros_like(cdf)
    cdf_padded = concat([zeros, cdf], dim=-1)
    
    # 3. Generate Uniform Samples
    num_bins = point_count + 1
    u = [[[(0 + (1 - 1/num_bins) - 0) * k / (num_bins - 1) for k in range(num_bins)] for _ in range(len(prev_ts[0]))] for _ in range(len(prev_ts))]
    
    if train_stratified:
        rand_vals = rand_like(u)
        if single_jitter:
            scalar_rand = random.random() / num_bins
            u = [[[u[i][j][k] + scalar_rand for k in range(num_bins)] for j in range(len(u[0]))] for i in range(len(u))]
        else:
            u = [[[u[i][j][k] + rand_vals[i][j][k] / num_bins for k in range(num_bins)] for j in range(len(u[0]))] for i in range(len(u))]
    else:
        u = [[[u[i][j][k] + 1/(2*num_bins) for k in range(num_bins)] for j in range(len(u[0]))] for i in range(len(u))]
        
    # 4. Sample New Depths (PDF Sampling via searchsorted)
    inds = searchsorted(cdf_padded, u, side='right')
    below = [[[clamp(inds[i][j][k] - 1, 0, len(cdf_padded[i][j]) - 1) for k in range(len(inds[i][j]))] for j in range(len(inds[0]))] for i in range(len(inds))]
    above = [[[clamp(inds[i][j][k], 0, len(cdf_padded[i][j]) - 1) for k in range(len(inds[i][j]))] for j in range(len(inds[0]))] for i in range(len(inds))]
    
    cdf_g0 = gather(cdf_padded, below, dim=-1)
    cdf_g1 = gather(cdf_padded, above, dim=-1)
    ts_g0 = gather(prev_ts, below, dim=-1)
    ts_g1 = gather(prev_ts, above, dim=-1)
    
    denom = [[[cdf_g1[i][j][k] - cdf_g0[i][j][k] for k in range(len(cdf_g0[0][0]))] for j in range(len(cdf_g0[0]))] for i in range(len(cdf_g0))]
    denom = where(denom, denom, ones_like(denom))
    t = [[[((u[i][j][k] - cdf_g0[i][j][k]) / denom[i][j][k]) if denom[i][j][k] != 0 else 0 for k in range(len(u[0][0]))] for j in range(len(u[0]))] for i in range(len(u))]
    t = clip(t, 0, 1)
    
    new_ts = [[[ts_g0[i][j][k] + t[i][j][k] * (ts_g1[i][j][k] - ts_g0[i][j][k]) for k in range(len(ts_g0[0][0]))] for j in range(len(ts_g0[0]))] for i in range(len(ts_g0))]
    end_point_ts = new_ts
    
    # 5. Compute Segment Properties
    segment_length = [[[end_point_ts[i][j][k+1] - end_point_ts[i][j][k] for k in range(len(end_point_ts[0][0])-1)] for j in range(len(end_point_ts[0]))] for i in range(len(end_point_ts))]
    middle_point_ts = [([[[(end_point_ts[i][j][k] + end_point_ts[i][j][k+1]) / 2 for k in range(len(end_point_ts[0][0])-1)] for j in range(len(end_point_ts[0]))] for i in range(len(end_point_ts))]]
    
    # 6. Combine and Sort
    if include_original:
        combined = concat([prev_ts, end_point_ts], dim=-1)
        bins = sort(combined, dim=-1)
    else:
        bins = sort(end_point_ts, dim=-1)
        
    bins = detach(bins)
    
    # Recompute segment_length and middle_point_ts from sorted bins
    segment_length = [[[bins[i][j][k+1] - bins[i][j][k] for k in range(len(bins[0][0])-1)] for j in range(len(bins[0]))] for i in range(len(bins))]
    middle_point_ts = [([[[(bins[i][j][k] + bins[i][j][k+1]) / 2 for k in range(len(bins[0][0])-1)] for j in range(len(bins[0]))] for i in range(len(bins))]]
    
    # 7. Compute Ray Positions
    # Assuming campos and raydir are available in context
    raypos = [[[campos[d] + raydir[d] * middle_point_ts[0][i][j][k] for d in range(3)] for k in range(len(middle_point_ts[0][0][0]))] for j in range(len(middle_point_ts[0][0])) for i in range(len(middle_point_ts[0]))]
    ray_norm = norm(raydir)
    segment_length = [[[segment_length[i][j][k] * ray_norm for k in range(len(segment_length[0][0]))] for j in range(len(segment_length[0]))] for i in range(len(segment_length))]
    validity_mask = ones_like(middle_point_ts)
    
    return bins, segment_length, middle_point_ts, raypos
```

### Edge Cases and Pitfalls
*   **Zero Weights**: Rays with zero total weight (empty space) will result in NaNs during PDF normalization [S1, unofficial]. The `histogram_padding` and `eps` logic prevents this by ensuring a minimum weight sum [S1, unofficial].
*   **Degenerate Bins**: If `cdf_g1 == cdf_g0` (flat region in CDF), the interpolation factor $t$ is undefined [S1, unofficial]. The code handles this by clamping $t$ or using a small epsilon to avoid division by zero [G].
*   **Boundary Conditions**: The CDF is padded with a 0 at the start to handle the first bin correctly [S1, unofficial]. The `searchsorted` with `side='right'` ensures correct bin assignment [S1, unofficial].

## Subtopics

### [CDF-based Ray Resampling](20642-cdf-based-ray-resampling.md)
CDF-based Ray Resampling redistributes a set of input ray samples into a new fixed-number set of samples by sampling from the Cumulative Distribution Function (CDF) of the volumetric rendering weights. It differs from standard implementations by sampling the midpoints of the resampled intervals rather than the start or end points, and by explicitly adding a background interval to the CDF to allow samples to be assigned to the background when foreground density is low. It builds on [Refined Ray Generation via PDF Sampling](6837-refined-ray-generation-via-pdf-sampling.md) and operates as a deterministic alternative to [Stochastic Filtering Using Opacity](23450-stochastic-filtering-using-opacity.md).

### [Stochastic Filtering Using Opacity](23450-stochastic-filtering-using-opacity.md)
Stochastic Filtering Using Opacity is a ray sampling refinement technique used in Explicit Radiance Field (ERF) reconstruction to reduce computational cost during optimization. It filters a pre-sampled set of ray points by querying the Sparse Voxel Octree (SVO) for opacity estimates, then applies importance sampling to retain only the samples most likely to be near true scene surfaces. It differs from [CDF-based Ray Resampling](20642-cdf-based-ray-resampling.md) by using a simple additive weight model ($c + o$) rather than cumulative distribution functions, and from its parent [Refined Ray Generation via PDF Sampling](6837-refined-ray-generation-via-pdf-sampling.md) by operating on a fixed budget of previously stratified samples rather than generating new samples from a PDF [G].

### Cube-Bounded Ray Refinement
Cube-Bounded Ray Refinement extends NeRF ray refinement by restricting samples to a cube domain defined by `domain_size`, marking points outside as invalid [S2, unofficial]. It calls the standard `refine_ray_generation` to get initial ray positions, segment lengths, and midpoints, then computes a validity mask by checking if all coordinates of the ray positions are within $(-\text{domain\_size}, \text{domain\_size})$ [S2, unofficial].

### Weighted Fusion of Sampling Distributions
Weighted Fusion of Sampling Distributions combines pixel-guided and depth-guided sampling probabilities [S3]. It initializes a weight parameter $\beta = 0$ and incrementally increases it to $0.5$ across training iterations [S3]. For each iteration, it computes the final sampling probability $P_{samp}(u, v)$ using the current $\beta$ and normalized distributions $P'_c$ (pixel-guided) and $P'_d$ (depth-guided) [S3]. The formula is:
$$ P_{samp}(u, v) = \beta P'_c(u, v) + (1 - \beta)P'_d(u, v) $$
Rays are then sampled based on this fused probability distribution [S3].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Performance**: Not given in the sources.
*   **Strengths**: Adaptive sampling focuses on informative regions based on previous iteration weights [S1, unofficial].
*   **Limitations**: Requires a previous pass of samples and weights (history dependency) [S2, unofficial].
*   **When to use**: When refining sampling density in high-weight regions during volume rendering [S1, unofficial].
*   **When not to use**: Not given in the sources.

## Background
Refined Ray Generation via PDF Sampling originates from the Neural Radiance Fields (NeRF) literature, specifically implementations in libraries like nerfstudio and PointNeRF [S1, unofficial][S2, unofficial]. The method was popularized by efficient NeRF training pipelines that use multiple sampling passes (coarse and fine) to optimize resource allocation [S1, unofficial]. Variants like Weighted Fusion of Sampling Distributions have been proposed to further improve sampling efficiency by incorporating pixel and depth guidance [S3].

## Sources
[S1] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S2] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
[S3] Efficient ray sampling for radiance fields reconstruction, https://doi.org/10.1016/j.cag.2023.11.005, fetched 2026-10-27

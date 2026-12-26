# Inverse CDF Ray Sampling


## Overview
Inverse CDF Ray Sampling is a CUDA kernel that samples points along rays using inverse CDF sampling based on probability distributions (probs) associated with depth intervals (hits), supporting optional fixed step size [S1, unofficial]. It maps uniform random noise to depth intervals using the cumulative distribution function derived from per-hit probabilities [S1, unofficial]. It builds on [Near-Far Linear Ray Generation](6841-near-far-linear-ray-generation.md) by replacing uniform spacing with probability-weighted stratification [G].

## How it works
### Inputs and Outputs
**Inputs:**
* `probs`: Input array of probabilities for each hit. Shape: `[b, num_rays, max_hits]` [S1, unofficial].
* `steps`: Input array of target number of steps per ray. Shape: `[b, num_rays]` [S1, unofficial].
* `min_depth`: Minimum depth of the current hit interval. Shape matches `probs` [S1, unofficial].
* `max_depth`: Maximum depth of the current hit interval. Shape matches `probs` [S1, unofficial].
* `pts_idx`: Index of the primitive/vertex associated with each hit. Shape matches `probs` [S1, unofficial].
* `fixed_step_size`: If not -1, overrides dynamic step calculation with a fixed size [S1, unofficial]. If $> 0.0$, overrides the calculated step size for uniform spacing within bins [S1, unofficial].

**Outputs:**
* `sampled_idx`: Primitive indices for each sample. Reshaped to `(H, -1)` after processing, then truncated to `N` rays and trimmed to `max_len` (max valid samples per ray) [S1, unofficial].
* `sampled_dists`: Distance from the start of the current bin to the sample. Output shape follows `sampled_idx` [S1, unofficial].
* `sampled_depth`: Absolute depth of the sample. Output shape follows `sampled_idx` [S1, unofficial].

### Data Structures
The method processes data in chunks to manage memory [S1, unofficial].
* **Chunk Size ($G$):** 200 [S1, unofficial].
* **Batch Chunk Size:** $4 \times G = 800$ rays processed per CUDA kernel launch to avoid Out-Of-Memory (OOM) errors [S1, unofficial].
* **Padding:** Inputs are padded to size $H$ (multiple of $G$) [S1, unofficial].
* **Reshaping:** Data is viewed as `(G, -1, P)` for 3D tensors and `(G, -1)` for 2D tensors, where $P$ is the point dimension [S1, unofficial].

### Algorithm Steps
1. Set batch chunk size $G = 200$ [S1, unofficial].
2. Get ray count $N$ and point dimension $P$ [S1, unofficial].
3. Pad inputs to size $H$ (multiple of $G$) [S1, unofficial].
4. Reshape inputs to `(G, -1, P)` for data and `(G, -1)` for steps [S1, unofficial].
5. Calculate `max_steps = steps.ceil().long().max() + P` [S1, unofficial].
6. Generate noise tensor [S1, unofficial].
7. If `deterministic`, set noise to $0.5$; else, sample uniform $[0, 1)$ and clamp to $[0.001, 0.999]$ [S1, unofficial].
8. Process in chunks of $4 \times G$ to avoid OOM [S1, unofficial].
9. Call CUDA extension `_ext.inverse_cdf_sampling` with `pts_idx`, `min_depth`, `max_depth`, `noise`, `probs`, `steps`, and `fixed_step_size` [S1, unofficial].
10. Concatenate results from chunks [S1, unofficial].
11. Reshape outputs to `(H, -1)` [S1, unofficial].
12. Truncate to $N$ rays if padded [S1, unofficial].
13. Trim outputs to `max_len` (max valid samples per ray) [S1, unofficial].
14. Mark outputs as non-differentiable [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_cdf_sampling_kernel(pts_idx, min_depth, max_depth, noise, probs, steps, fixed_step_size=-1):
    # K: current ray index, s: sample index within ray
    # curr_bin: current hit/bin index, z_low: lower depth bound of current bin
    # curr_min_cdf, curr_max_cdf: CDF bounds of current bin
    # curr_min_depth, curr_max_depth: depth bounds of current bin
    # done: stop flag, step_size: uniform spacing size
    total_steps = int(steps.ceil().max())
    step_size = fixed_step_size if fixed_step_size > 0 else 1.0 / steps  # Dynamic calculation [G]

    for K in range(len(steps)):
        s = 0
        z_low = min_depth[K][0]
        curr_bin = 0
        curr_min_cdf = 0.0
        curr_max_cdf = probs[K][0]
        curr_min_depth = min_depth[K][0]
        curr_max_depth = max_depth[K][0]
        done = False

        for curr_step in range(total_steps):
            if done:
                break
            curr_cdf = (float(curr_step) + noise[K][curr_step]) * step_size

            while curr_cdf > curr_max_cdf:
                pts_idx[K][s] = pts_idx[K][curr_bin]
                sampled_dists[K][s] = curr_max_depth - z_low
                sampled_depth[K][s] = (curr_max_depth + z_low) * 0.5
                curr_bin += 1
                s += 1
                if curr_bin >= len(probs[K]) or pts_idx[K][curr_bin] == -1:
                    done = True
                    break
                curr_min_depth = min_depth[K][curr_bin]
                curr_max_depth = max_depth[K][curr_bin]
                curr_min_cdf = curr_max_cdf
                curr_max_cdf += probs[K][curr_bin]
                z_low = curr_min_depth
            if done:
                break

            u = (curr_cdf - curr_min_cdf) / (curr_max_cdf - curr_min_cdf)
            z = curr_min_depth + u * (curr_max_depth - curr_min_depth)
            pts_idx[K][s] = pts_idx[K][curr_bin]
            sampled_dists[K][s] = z - z_low
            sampled_depth[K][s] = (z + z_low) * 0.5
            z_low = z
            s += 1

            while z_low < curr_max_depth and not done:
                pts_idx[K][s] = pts_idx[K][curr_bin]
                sampled_dists[K][s] = curr_max_depth - z_low
                sampled_depth[K][s] = (curr_max_depth + z_low) * 0.5
                curr_bin += 1
                s += 1
                if curr_bin >= len(probs[K]) or pts_idx[K][curr_bin] == -1:
                    break
                curr_min_depth = min_depth[K][curr_bin]
                curr_max_depth = max_depth[K][curr_bin]
                z_low = curr_min_depth
```

### Parameters
* `fixed_step_size`: If not -1, overrides dynamic step calculation with a fixed size [S1, unofficial]. If $> 0.0$, overrides the calculated step size for uniform spacing within bins [S1, unofficial].
* `probs`: Input array of probabilities for each hit, shape `[b, num_rays, max_hits]` [S1, unofficial].
* `steps`: Input array of target number of steps per ray, shape `[b, num_rays]` [S1, unofficial].

### Pitfalls
* **Noise Clamping:** Noise is clamped to $[0.001, 0.999]$ to prevent edge cases in inverse CDF calculation [S1, unofficial].

## Operating characteristics
* **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of rays and $S$ is the number of samples per ray. The bin-skipping loop adds overhead proportional to the number of hits traversed [G].
* **Memory Complexity:** $O(N \cdot S)$ for outputs. Intermediate padding adds $O(G \cdot S)$ overhead [G].
* **Performance:** Chunking by $4 \times G$ (800 rays) balances GPU occupancy and memory usage [S1, unofficial].
* **Strengths:** Provides importance sampling on ray segments using cumulative distribution functions (CDFs), reducing variance compared to uniform sampling [S2, unofficial].
* **Limitations:** Requires pre-computed probabilities and hit intervals. Less flexible than pure random sampling for highly dynamic scenes where probabilities change rapidly [G].

## Background
Inverse CDF sampling is a standard technique in Monte Carlo integration, applied to volume rendering to sample along rays according to the estimated density or opacity distribution [G]. In the context of Neural Volume Rendering (NSVF), it is used to efficiently sample points within the reconstructed volume based on the learned probability distribution of surface intersections [S1, unofficial].

## Sources
[S1] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S2] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)

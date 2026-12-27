# Cached Supervision

Also called: CachedSupervisor, Disk Cache Supervision

## Overview
Cached Supervision is a training-time supervision method that provides depth targets by loading pre-generated ray data (origins, directions, ground-truth depth, and hit flags) from a disk cache file, eliminating the need for runtime model queries or rasterization to generate supervision signals [S1, unofficial]. It achieves speed comparable to Gaussian Splatting (GS) supervision while maintaining NeuS-quality accuracy, distinguishing it from methods like GSSupervisor that may incur query overhead [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A path to a precomputed cache file (`.pt`), a batch size, and a `march_ratio` parameter [S1, unofficial].
*   **Output:** A batch of ray origins, directions, ground-truth depths, and hit flags suitable for loss computation [S1, unofficial].

**Data Structures:**
The cache data structure is loaded from `torch.load` and contains four keys: `origins` (tensor of ray origins), `dirs` (tensor of ray directions), `t_gt` (tensor of ground-truth depth values), and `hit_gt` (tensor of boolean hit flags) [S1, unofficial].

**Parameters:**
*   `cache_path`: String path to the cache file [S1, unofficial].
*   `march_ratio`: Float controlling the fraction of rays perturbed for ray-march self-consistency. Typical value: $0.5$ [S1, unofficial].

**Algorithm Steps:**
1. Initialize by loading cache data, converting tensors to the target device, and computing `hit_indices` as the indices of rays where `hit_gt` is true [S1, unofficial].
2. Sample a batch of size `batch_size` by selecting random indices from the total number of cached rays [S1, unofficial].
3. Retrieve `origins`, `dirs`, `t_gt`, and `hit_gt` for the selected indices and clone them [S1, unofficial].
4. Set `t_gt` to zero for rays that did not hit the surface (where `hit_gt` is false) [S1, unofficial].
5. If `march_ratio > 0` and there are hit rays, calculate `n_march` as the rounded integer product of `batch_size` and `march_ratio` [S1, unofficial].
6. For the last `n_march` rays in the batch, select random source indices from `hit_indices` [S1, unofficial].
7. Generate random fractions `s_frac` uniformly between $0.05$ and $0.9$ [S1, unofficial].
8. Compute perturbed depth $s$ as $s_{\text{frac}}$ multiplied by the source ground-truth depth $t_{\text{gt, src}}$ [S1, unofficial].
9. Update the origins of the last `n_march` batch elements to be the source origin plus $s$ times the source direction [S1, unofficial].
10. Keep the directions of the last `n_march` batch elements as the source directions [S1, unofficial].
11. Update the ground-truth depth of the last `n_march` batch elements to be the source depth minus the perturbed depth $s$ [S1, unofficial].
12. Mark the last `n_march` batch elements as hits [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def cached_supervision(cache_path: str, batch_size: int, march_ratio: float, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # 1. Load cache data and convert to target device
    cache = torch.load(cache_path, map_location=device)
    origins = cache['origins'].to(device)
    dirs = cache['dirs'].to(device)
    t_gt = cache['t_gt'].to(device)
    hit_gt = cache['hit_gt'].to(device)

    n_total = origins.shape[0]

    # 2. Compute hit_indices
    hit_indices = torch.nonzero(hit_gt, as_tuple=True)[0]

    # 3. Sample batch indices and retrieve data
    batch_indices = torch.randint(0, n_total, (batch_size,))
    batch_origins = origins[batch_indices].clone()
    batch_dirs = dirs[batch_indices].clone()
    batch_t_gt = t_gt[batch_indices].clone()
    batch_hit_gt = hit_gt[batch_indices].clone()

    # 4. Zero out depth for non-hit rays
    batch_t_gt[~batch_hit_gt] = 0.0

    # 5-12. Ray-march self-consistency perturbation
    if march_ratio > 0 and len(hit_indices) > 0:
        n_march = int(round(batch_size * march_ratio))

        # 6. Select source indices from hit rays
        src_indices = hit_indices[torch.randint(0, len(hit_indices), (n_march,))]

        # 7. Generate random fractions uniformly in [0.05, 0.9]
        s_frac = torch.rand(n_march, device=device) * 0.85 + 0.05

        # Get source data
        src_origins = origins[src_indices]
        src_dirs = dirs[src_indices]
        src_t = t_gt[src_indices]

        # 8. Compute perturbed depth
        s = s_frac * src_t

        # 9-12. Update last n_march batch elements
        last_n_indices = torch.arange(batch_size - n_march, batch_size)

        batch_origins[last_n_indices] = src_origins + s.unsqueeze(1) * src_dirs
        # 10. Directions remain unchanged
        batch_t_gt[last_n_indices] = src_t - s
        batch_hit_gt[last_n_indices] = True

    return batch_origins, batch_dirs, batch_t_gt, batch_hit_gt
```

**Edge Cases and Pitfalls:**
*   **Empty Hit Indices:** If no rays hit the surface in the cache, the ray-march perturbation step is skipped to avoid indexing errors [S1, unofficial].
*   **Precision:** Ensure tensors are moved to the correct device before operations to avoid CPU/GPU mismatch errors [G].
*   **Cache Consistency:** The cache must be generated with the same camera model and scene geometry as the training setup to prevent incorrect supervision signals [G].

## Subtopics

### GSSupervisor
A comparison baseline that may query a model for supervision, potentially incurring higher latency than the disk-based Cached Supervision [S1, unofficial]. Gaussian Splatting Supervision

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Achieves speed comparable to Gaussian Splatting supervision, significantly faster than methods requiring runtime model queries or rasterization for supervision [S1, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Decouples supervision generation from training, allowing for high-speed training loops. Maintains NeuS-quality accuracy by providing precise depth targets [S1, unofficial].
*   **Limitations:** Requires significant disk space for large caches. Less flexible for dynamic scenes where ground truth changes frequently, as the cache must be regenerated [G].
*   **When to Use:** Ideal for static scene reconstruction where training speed is critical and ground truth can be precomputed. Not suitable for dynamic scenes or interactive applications requiring on-the-fly supervision generation [G].

## Background
Not given in the sources.

## Sources
[S1] smlab-niser/ddf-gs, https://github.com/smlab-niser/ddf-gs, fetched 2026-11-06 (unofficial)

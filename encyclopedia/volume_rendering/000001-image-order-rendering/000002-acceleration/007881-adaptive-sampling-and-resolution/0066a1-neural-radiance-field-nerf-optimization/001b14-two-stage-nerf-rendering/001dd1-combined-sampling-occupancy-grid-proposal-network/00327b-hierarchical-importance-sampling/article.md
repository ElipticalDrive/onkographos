# Hierarchical Importance Sampling
## Overview
Hierarchical Importance Sampling is a strategy for efficiently selecting sample points along rays in Neural Radiance Fields (NeRF) by using coarse density estimates to guide the placement of fine samples [S1][S2, unofficial]. It employs multiple levels of importance sampling to reduce the number of samples required for rendering [S2, unofficial]. For the NeRF synthetic dataset, it uses an occupancy grid for efficient sampling, while for real-world 360 datasets, it uses two levels of importance sampling implemented by Multiresolution Hash Grids (MHGs) [S1][S2, unofficial]. It builds on [Combined Sampling (Occupancy Grid + Proposal Network)](1626-combined-sampling-occupancy-grid-proposal-network.md) [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Ray origin $\mathbf{o}$ and direction $\mathbf{d}$.
- Input: Coarse density field and fine density field (implemented via MHGs) [S1][S2, unofficial].
- Input: Number of samples per proposal level (64) [S2, unofficial].
- Input: Number of final samples on the radiance field (32) [S1][S2, unofficial].
- Output: Set of 32 sample positions along the ray [G].

**Data Structures:**
- **Multiresolution Hash Grid (MHG):** Used to model density fields for the proposal levels [S1][S2, unofficial].
  - Structure: Array of hash tables, one per resolution level.
  - Hashing levels ($L$): 10 [S1][S2, unofficial].
  - Feature channels per level ($C$): 1 [S1][S2, unofficial].
  - The density at a point $\mathbf{x}$ is computed by querying the MHG [S1][S2, unofficial].

**Steps:**
1. **First-Level Proposal:** Generate initial sample points along the ray. Evaluate the first MHG density field at these points. Use importance sampling to select 64 points, concentrating them in high-density regions [S2, unofficial].
2. **Second-Level Proposal:** Evaluate the second MHG density field at the first-level points. Use importance sampling to select another 64 points, further refining the distribution [S1][S2, unofficial].
3. **Final Sampling:** From the refined distribution, select 32 final samples to query the radiance field for color and density [S2, unofficial].

**Formulas:**
- Discrete importance sampling selects index $i$ with probability $p_i = \frac{w_i}{\sum_j w_j}$, where $w_i$ is the density at the $i$-th candidate point [G].

**Parameters:**
- Samples per proposal level: 64 [S2, unofficial].
- Final samples on radiance field: 32 [S1][S2, unofficial].
- MHG Hashing Levels: 10 [S1][S2, unofficial].
- MHG Feature Channels: 1 per level [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def hierarchical_importance_sampling(ray_o, ray_d, coarse_mhg, fine_mhg, n_proposal=64, n_fine=32):
    # Step 1: Generate initial candidates along the ray parameter t
    t_candidates = sorted([random.uniform(0, 1) for _ in range(n_proposal)])
    points_candidates = [ray_o + t * ray_d for t in t_candidates]

    # Step 2: First-level importance sampling
    densities_1 = [coarse_mhg(p) for p in points_candidates]
    t_proposal_1 = importance_sample(t_candidates, densities_1, n_proposal)
    points_proposal_1 = [ray_o + t * ray_d for t in t_proposal_1]

    # Step 3: Second-level importance sampling
    densities_2 = [fine_mhg(p) for p in points_proposal_1]
    t_proposal_2 = importance_sample(t_proposal_1, densities_2, n_proposal)
    points_proposal_2 = [ray_o + t * ray_d for t in t_proposal_2]

    # Step 4: Final sampling
    densities_3 = [fine_mhg(p) for p in points_proposal_2]
    t_final = importance_sample(t_proposal_2, densities_3, n_fine)
    points_final = [ray_o + t * ray_d for t in t_final]

    return points_final

def importance_sample(t_values, densities, n_samples):
    # [G] Standard discrete importance sampling
    total_density = sum(densities)
    if total_density == 0:
        return t_values[:n_samples]
    probs = [d / total_density for d in densities]
    cdf = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    samples = []
    for _ in range(n_samples):
        u = random.random()
        idx = 0
        while idx < len(cdf) - 1 and cdf[idx] < u:
            idx += 1
        samples.append(t_values[idx])
    return samples
```

**Edge Cases:**
- **Zero Density:** If all densities are zero, uniform sampling is a fallback [G].
- **Boundary Conditions:** Ensure ray segments are clipped to the bounding box of the hash grid [G].
- **Degenerate Input:** Handle rays with zero direction or origin outside bounds [G].

## Operating characteristics
- **Time Complexity:** Dominated by hash grid lookups and density evaluations at each sampling level [S2, unofficial]. Two levels of sampling increase density queries compared to single-level, but reduce the number of expensive fine radiance field evaluations [S2, unofficial].
- **Memory Complexity:** Depends on the size of the MHG. With 10 levels and 1 feature channel, the memory footprint is constrained [S1][S2, unofficial].
- **Performance:** Reduces the number of samples required for rendering, specifically lowering the final valuable sampling count to 32 [S2, unofficial]. Measured on an RTX 3090 GPU [S1][S2, unofficial].
- **Strengths:** Efficiently focuses samples on geometry, reducing noise and improving quality with fewer samples [S2, unofficial].
- **Limitations:** Not given in the sources.

## Background
- **Origin:** Described in Volume Feature Rendering for fast NeRF reconstruction [S1][S2, unofficial].
- **Development:** Adapts Zip-NeRF's two-level importance sampling approach [S1][S2, unofficial].
- **Usage:** Applied to NeRF synthetic and real-world 360 datasets [S1][S2, unofficial].

## Sources
[S1] Volume Feature Rendering for Fast Neural Radiance Field Reconstruction, https://papers.neurips.cc/paper_files/paper/2023/file/ce182e31662883d4decc84a0255335b6-Paper-Conference.pdf, fetched 2026-10-27
[S2] Volume Feature Rendering for Fast Neural Radiance Field ..., https://www.researchgate.net/publication/371136390_Volume_Feature_Rendering_for_Fast_Neural_Radiance_Field_Reconstruction, fetched 2026-10-27 (unofficial)

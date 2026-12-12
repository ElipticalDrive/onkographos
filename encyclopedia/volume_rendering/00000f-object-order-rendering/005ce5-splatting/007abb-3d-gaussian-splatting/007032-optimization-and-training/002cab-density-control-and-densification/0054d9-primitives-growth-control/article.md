# Primitives Growth Control

Also called: Budget control, Growth Control

## Overview
Primitives Growth Control (GC) is a mechanism to limit the maximum number of Gaussian primitives during the training of 3D Gaussian Splatting, preventing out-of-memory errors and controlling the growth rate to reduce overfitting [S1, S2]. It sets itself apart from standard densification by enforcing a strict upper bound on the primitive count and scheduling the growth curve to delay the peak number of Gaussians until the end of the training phase, whereas standard methods often allow unbounded or early-peaking growth [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: Current set of $N$ Gaussian primitives, current iteration $I$, start/end iterations for control $I_{start}, I_{end}$, maximum budget $N_{max}$, and densification candidates (primitives selected for cloning or splitting by the parent method) [S1, S2].
- Output: A filtered subset of densification candidates and the updated primitive set, constrained by the budget [S1, S2].

**Data Structures:**
- `Gaussian`: Inherits from [Optimization and Training](17385-optimization-and-training.md). Fields include position $\mathbf{p}$, scale $\mathbf{s}$, rotation $\mathbf{q}$, opacity $\alpha$, and accumulated gradient magnitude $|\nabla_{\mathbf{p}} \mathcal{L}|$ or a specific densification score $\tau_k$ [G, S1].
- `Budget`: A scalar integer representing the maximum allowed primitives $N_{max}$ [S1, S2].

**Parameters:**
- $N_{max}$: User-defined final budget. Typical values: 3M for bicycle, garden, stump; 1.5M for flowers, treehill, drjohnson, truck; 1M for remaining scenes [S2]. Alternatively, set to the median primitive count of the baseline 3DGS run for comparable models [S1].
- Growth Fraction: In some implementations, new primitives are limited to a fixed fraction (e.g., 5%) of the current primitive count at each step [S1].
- $I_{start}, I_{end}$: Iterations defining the control window [S2].

**Steps:**
1. **Calculate Budget:** Determine the allowed cumulative primitive count for the current iteration $I$ using the smooth convex curve formula [S2]:
   $$ N_{budget} = N_{max} \cdot \sqrt{\frac{I - I_{start}}{I_{end} - I_{start}}} $$
   where $N_{budget}$ is the cumulative budget or target count [S2].
2. **Identify Candidates:** Gather all primitives selected for densification (cloning or splitting) by the parent densification logic based on gradient thresholds [G]. Let this set be $C$.
3. **Apply Budget Constraint:** Calculate the allowed increment as $\max(0, \lfloor N_{budget} \rfloor - N_{current})$ [S2]. If $|C|$ exceeds this increment:
   - Sort $C$ by densification score (e.g., gradient magnitude or $\tau_k$) in descending order [S1].
   - Retain only the top $N_{new\_limit}$ primitives from $C$ [S1].
   If $|C|$ fits within the increment, retain all $C$ [S1].
4. **Execute Densification:** Perform cloning or splitting on the retained candidates [G].
   - For cloning: Place clone at same position, halve opacity [G].
   - For splitting: Sample new positions from $\mathcal{N}(\mathbf{p}, \mathbf{S})$, reduce scale, halve opacity [G].
5. **Prune:** Remove primitives with opacity $\alpha < 0.025$ or excessive size as per standard pruning rules [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def primitives_growth_control(gaussians, candidates, iteration, I_start, I_end, N_max):
    """
    Controls the growth of Gaussian primitives based on a smooth convex budget curve.
    
    Args:
        gaussians: List of active Gaussian primitives.
        candidates: List of primitives selected for densification, each with a 'score' attribute.
        iteration: Current training iteration I.
        I_start: Start iteration of the control phase.
        I_end: End iteration of the control phase.
        N_max: Maximum allowed total primitives.
        
    Returns:
        filtered_candidates: List of candidates to actually densify.
    """
    N_current = len(gaussians)
    
    # Calculate cumulative budget using the smooth convex curve [S2]
    progress = (iteration - I_start) / (I_end - I_start)
    progress = max(0.0, min(1.0, progress))  # Clamp to [0, 1]
    N_budget_total = N_max * (progress ** 0.5)
    
    # Determine allowed increment
    max_new_primitives = int(N_budget_total) - N_current
    
    # If budget is negative or zero, no new primitives allowed
    if max_new_primitives <= 0:
        return []
    
    # If candidates fit within budget, allow all
    if len(candidates) <= max_new_primitives:
        return candidates
    
    # If candidates exceed budget, select top candidates by score [S1]
    sorted_candidates = sorted(candidates, key=lambda g: g.score, reverse=True)
    filtered_candidates = sorted_candidates[:max_new_primitives]
    
    return filtered_candidates
```

**Edge Cases and Pitfalls:**
- **Precision:** The square root in the budget formula can yield non-integer budgets. Use `int()` or `floor()` to determine the number of new primitives [S2].
- **Overfitting:** Without GC, the number of Gaussians peaks early, increasing rendering overhead and overfitting risk [S2]. GC delays the peak to the end of training [S2].

## Subtopics

### Adaptive Control of Primitives
Adaptive Control of Primitives is a variant that dynamically adjusts the primitive set by subdividing edges with excessive view-space length and pruning triangles with low pixel coverage [S3, unofficial]. It differs from standard GC by operating on a triangle mesh representation rather than pure Gaussians, aiming to balance fidelity and compactness [S3, unofficial].
- **Steps:** Periodically (every 100 iterations) subdivide edges whose view-space length exceeds 1/5 of the image height, computed on a random subset of 20 training views [S3, unofficial]. Prune triangles with low pixel coverage across training views until the target budget is met [S3, unofficial].
- **Parameters:** Edge splitting threshold: 1/5 of image height [S3, unofficial]. Frequency: Every 100 iterations [S3, unofficial].

## Operating characteristics
- **Time Complexity:** The budget calculation is $O(1)$ [G]. Sorting candidates is $O(K \log K)$ where $K$ is the number of candidates [G]. Pruning is $O(N)$ [G]. The method introduces no additional training or rendering overhead [S2].
- **Memory Complexity:** Bounded by $N_{max}$, preventing out-of-memory errors [S1, S2].
- **Measured Performance:** On Mip-NeRF 360 scenes, GC reduces the peak number of Gaussians and training time while maintaining or improving rendering quality compared to standard 3DGS [S2]. Budgets of 3M, 1.5M, and 1M were used for different scenes, achieving comparable or better PSNR with fewer primitives [S2].
- **Strengths:** Prevents OOM, reduces overfitting, controls training time, allows longer densification periods (e.g., 27k iterations vs 15k) [S1, S2].
- **Limitations:** Requires careful tuning of $N_{max}$ and control curve parameters [S2].
- **When to Use:** When training on large scenes with limited GPU memory, or when overfitting is observed with standard densification [S1, S2].
- **When Not to Use:** When maximum reconstruction fidelity is required regardless of memory or time costs, and hardware allows for large primitive counts [S1].

## Background
Primitives Growth Control was introduced to address the unpredictable growth of Gaussian primitives in 3D Gaussian Splatting, which could lead to out-of-memory issues [S1]. It was proposed in "Revising Densification in Gaussian Splatting" (2024) as a global limit and growth rate controller [S1]. Later, "Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering" (2025) introduced a smooth convex curve to delay the peak Gaussian count, reducing overfitting and training time [S2]. The method is used in various Gaussian Splatting variants to stabilize training and improve efficiency [S1, S2].

## Sources
[S1] Revising Densification in Gaussian Splatting, https://doi.org/10.1007/978-3-031-73036-8_20, fetched 2026-10-26
[S2] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
[S3] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)

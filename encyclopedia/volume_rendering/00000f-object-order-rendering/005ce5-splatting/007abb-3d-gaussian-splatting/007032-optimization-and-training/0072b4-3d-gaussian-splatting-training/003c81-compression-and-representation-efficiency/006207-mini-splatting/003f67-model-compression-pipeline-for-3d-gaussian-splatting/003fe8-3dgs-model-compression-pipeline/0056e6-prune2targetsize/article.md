# Prune2TargetSize

Also called: Top-down pruning and recovery

## Overview
Prune2TargetSize is an algorithm designed to reduce a pretrained 3D Gaussian Splatting (3DGS) model to a precise target number of splats while maintaining visual quality [S1]. It solves the problem of unpredictable model size in standard 3DGS training, where hyperparameters like cloning thresholds and densification intervals interact in complex, scene-dependent ways, making it impossible to guarantee a specific final splat count [S1]. Unlike bottom-up approaches that grow splats to a target, this method uses a top-down strategy of iterative pruning and recovery, which has been found to perform better in practice [S1].

## How it works
**Inputs:**
- $G$: A pretrained 3DGS model [S1].
- $d$: The target number of splats for the output layer [S1].
- $r$: The maximum pruning ratio per iteration (hyperparameter) [S1].
- $I$: Training view images [S1].
- $P$: Camera poses associated with images $I$ [S1].

**Outputs:**
- $G_L$: A list of $d$ splats, sorted in descending order of global significance score [S1].

**Data Structures:**
- The 3DGS model $G$ consists of a set of splats $G_i$ [S1]. The internal layout of each splat is inherited from the base 3DGS implementation [S1].
- Global significance score $S$ is a scalar value for each splat, computed by `CalGS` [S1]. The exact formula for `CalGS` is not provided in the source text, but it references external work [10] for the calculation [S1].

**Algorithm Steps:**
1. Initialize $G^* \leftarrow G$ [S1].
2. Compute current splat count $n = \text{NumOfGS}(G^*)$ [S1].
3. While $n > d$:
    a. Compute global significance scores $S$ for all splats in $G^*$ using $I$ and $P$ via `CalGS` [S1].
    b. If $n \times (1 - r) > d$:
        i. Prune the bottom $r$ fraction of splats (those with the lowest $S$) from $G^*$ [S1].
        ii. Run Recovery training on the pruned $G^*$ with `IsRefinementIteration=True` [S1]. This allows cloning, splitting, and pruning [S1].
        iii. Update $n = \text{NumOfGS}(G^*)$ [S1].
    c. Else (if $n \times (1 - r) \le d$):
        i. Prune $G^*$ to remove exactly $n - d$ splats (those with the lowest $S$) [S1].
        ii. Run Finetune training on $G^*$ with `IsRefinementIteration=False` [S1]. This disables cloning, splitting, and pruning [S1].
        iii. Update $n = \text{NumOfGS}(G^*)$ [S1].
4. Compute final global significance scores $S$ for the pruned model $G^*$ [S1].
5. Sort splats in $G^*$ in descending order of $S$ to produce $G_L$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def Prune2TargetSize(G_pretrained, target_size_d, max_pruning_ratio_r, images_I, poses_P):
    """
    Reduces a pretrained 3DGS model to a precise target number of splats.
    """
    G_star = G_pretrained
    n = len(G_star)

    while n > target_size_d:
        scores = CalGS(G_star, images_I, poses_P)

        if n * (1 - max_pruning_ratio_r) > target_size_d:
            num_to_prune = int(n * max_pruning_ratio_r)
            sorted_indices = sorted(range(n), key=lambda i: scores[i])
            prune_indices = set(sorted_indices[:num_to_prune])
            G_star = [s for i, s in enumerate(G_star) if i not in prune_indices]
            # Recovery training: allows cloning, splitting, and pruning [S1]
            n = len(G_star)
        else:
            num_to_prune = n - target_size_d
            sorted_indices = sorted(range(n), key=lambda i: scores[i])
            prune_indices = set(sorted_indices[:num_to_prune])
            G_star = [s for i, s in enumerate(G_star) if i not in prune_indices]
            # Finetune training: disables cloning, splitting, and pruning [S1]
            n = len(G_star)

    final_scores = CalGS(G_star, images_I, poses_P)
    sorted_indices = sorted(range(len(G_star)), key=lambda i: final_scores[i], reverse=True)
    G_L = [G_star[i] for i in sorted_indices]
    return G_L

def CalGS(model, images, poses):
    # Computes global significance score for each splat [S1]
    # Exact formula is in external reference [10]
    return [0.0] * len(model)
```

**Parameters:**
- $r$: Maximum pruning ratio. Not given in the sources.
- $d$: Target number of splats. Scene-dependent, with examples like 45k splats per layer given in the source [S1].

**Edge Cases and Pitfalls:**
- Standard 3DGS hyperparameters (e.g., $\tau_p$ for cloning/splitting, densification interval) do not allow precise control over the total splat count because their interactions are complex and scene-dependent [S1].
- The mapping between hyperparameter settings and total splat count is unclear and can change across different 3D scenes [S1].
- The algorithm assumes `CalGS` can compute a consistent global significance score for all splats [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Strengths:** Provides precise control over the final model size (number of splats) [S1]. The top-down approach (prune then grow) is preferred over bottom-up approaches because it worked better in practice [S1].
- **Limitations:** Requires a pretrained model as a starting point [S1].
- **When to use:** When hardware deployment requires a strict upper bound on model size or bandwidth, and visual quality must be preserved as much as possible [S1].
- **When not to use:** When computational resources for iterative training are limited, or when an approximate size is acceptable [S1].

## Background
Prune2TargetSize was introduced in the paper "L3GS: Layered 3D Gaussian Splats for Efficient 3D Scene Delivery" published at ACM MOBICOM ’25 in November 2025 [S1]. It is part of the L3GS pipeline, which aims to create layered 3DGS models for efficient scene delivery [S1]. The method addresses the lack of precise control over model size in standard 3DGS training [S1].

## Sources
[S1] L3GS: Layered 3D Gaussian Splats for Efficient 3D Scene Delivery, https://doi.org/10.1145/3680207.3723485, fetched 2026-10-27

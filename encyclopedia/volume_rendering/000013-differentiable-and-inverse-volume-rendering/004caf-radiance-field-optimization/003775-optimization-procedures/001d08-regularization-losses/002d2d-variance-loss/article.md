# Variance Loss

Also called: Total variance loss, Variance Loss Addition, Variance-based loss, Voxel disparity loss, addVarianceLoss

## Overview
Variance Loss is a regularization technique for radiance field optimization that adds a variance-based loss term to the scene optimization, either as a total variance loss or a voxel disparity loss [S1, unofficial]. It explicitly penalizes the statistical spread of scene parameters to suppress floating artifacts and enforce geometric consistency, distinguishing itself from gradient-magnitude-only regularizers by targeting distribution ambiguity in low-texture regions [S1, 9362-variance-regularization.md, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene representation (sparse or dense voxels/Gaussians), optimization state (`batchIndex`), and configuration parameters (`varianceCoefficient`, `varianceType`, `shCoefficient`, `neighborNums`, `varianceLossInterval`) [S1, unofficial].
*   **Outputs:** A scalar loss value $\mathcal{L}_{var}$ and its gradients with respect to the scene parameters, which are added to the optimizer's gradient buffer [S1, 1413-regularization-losses.md, unofficial].

**Data Structures:**
The implementation relies on a configuration struct containing:
*   `varianceType` (int): 0 for total variance loss, non-zero for voxel disparity loss [S1, unofficial].
*   `varianceCoefficient` (float): Weight $\lambda_{var}$ for the variance term [S1, unofficial].
*   `shCoefficient` (float): Weight for spherical harmonic regularization [S1, unofficial].
*   `neighborNums` (int): Number of spatial neighbors considered for variance calculation [S1, unofficial].
*   `varianceLossInterval` (int): Frequency of applying the loss, checked via `batchIndex % varianceLossInterval == 0` [S1, unofficial].

**Algorithm Steps:**
1.  **Scheduling Check:** Evaluate whether to compute the loss. The loss is applied if the scene is not sparse (`!scene.sparse`) OR if the current `batchIndex` is divisible by `varianceLossInterval` [S1, unofficial]. Skip only if the scene is sparse AND the batch index is not a multiple of the interval [S1, unofficial].
2.  **Neighbor Selection:** Identify `neighborNums` neighboring voxels or points for the variance calculation [S1, unofficial].
3.  **Variance Calculation:** Compute the variance of the relevant field values based on `varianceType` [S1, unofficial].
    *   If `varianceType` == 0 (Total Variance): Calculate the variance of feature values (e.g., density or color) among the selected neighbors [S1, unofficial].
    *   If `varianceType` != 0 (Voxel Disparity): Calculate the variance of inverse depth (disparity) values among the neighbors [S1, unofficial].
4.  **SH Regularization:** If `shCoefficient` > 0, compute the variance of the spherical harmonic coefficients to enforce smooth color variations [S1, unofficial].
5.  **Loss Aggregation:** Sum the computed variance terms and scale the result by `varianceCoefficient` to obtain $\mathcal{L}_{var}$ [S1, unofficial].
6.  **Gradient Injection:** Compute $\nabla_\Theta \mathcal{L}_{var}$ and add it to the optimizer's gradient buffer alongside the primary loss gradients [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def add_variance_loss(scene, optimizer, batch_index, config):
    """
    Adds variance-based regularization to the optimization step.
    Args:
        scene: The radiance field scene object.
        optimizer: The optimizer instance for gradient injection.
        batch_index: Current optimization iteration count.
        config: Object containing varianceCoefficient, varianceType, 
                shCoefficient, neighborNums, varianceLossInterval.
    """
    # Step 1: Scheduling Check
    # Apply if scene is not sparse OR batch index is a multiple of the interval [S1, unofficial]
    if scene.is_sparse and (batch_index % config.varianceLossInterval != 0):
        return

    total_loss = 0.0

    # Step 2: Neighbor Selection
    neighbors = scene.get_neighbors(config.neighborNums)

    # Step 3: Variance Calculation
    if config.varianceType == 0:
        # Total Variance Loss: variance of feature values among neighbors [S1, unofficial]
        values = [n.feature for n in neighbors]
        total_loss += compute_variance(values)
    else:
        # Voxel Disparity Loss: variance of inverse depth among neighbors [S1, unofficial]
        values = [n.disparity for n in neighbors]
        total_loss += compute_variance(values)

    # Step 4: SH Regularization
    if config.shCoefficient > 0:
        sh_values = [n.sh_coeff for n in neighbors]
        total_loss += config.shCoefficient * compute_variance(sh_values)

    # Step 5: Loss Aggregation
    total_loss *= config.varianceCoefficient

    # Step 6: Gradient Injection
    # Compute gradients w.r.t scene parameters and add to optimizer buffer [G]
    gradients = compute_gradients(total_loss, scene.parameters)
    optimizer.add_gradients(gradients)

def compute_variance(values):
    """Computes the statistical variance of a list of scalar values."""
    if len(values) == 0:
        return 0.0
    mean_val = sum(values) / len(values)
    return sum((v - mean_val) ** 2 for v in values) / len(values)

def compute_gradients(loss, params):
    """Computes the gradient of the loss with respect to the scene parameters."""
    # Standard automatic differentiation step [G]
    return autograd.backward(loss, params)
```

**Parameters:**
*   `varianceCoefficient`: Coefficient for the variance loss [S1, unofficial].
*   `varianceLossInterval`: Interval at which variance loss is added [S1, unofficial].
*   `neighborNums`: Number of neighbors for variance loss calculation [S1, unofficial].
*   Typical values for these parameters are Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Variance calculations are sensitive to floating-point precision, especially for small variance values in smooth regions [G].
*   **Degenerate Input:** If a neighbor has no valid data (e.g., empty space), it should be excluded from the variance calculation to avoid NaNs or incorrect means [G].
*   **Boundary Conditions:** Neighbors at the boundary of the volume may have fewer than `neighborNums` valid neighbors; the variance formula must handle variable neighborhood sizes [G].

## Subtopics

### [F2-NeRF Training Loss](7645-f2-nerf-training-loss.md)
The F2-NeRF training loss extends standard NeRF optimization by adding a disparity loss (penalizing large inverse depths to reduce floaters) and a total variation loss (encouraging feature consistency at octree node borders). It is chosen for free-trajectory and unbounded volume rendering where geometric instability is prevalent.

### [Variance Regularization](9362-variance-regularization.md)
Variance Regularization constrains the variance of the weight distribution along rays and the variance of color values to enforce compact, unambiguous scene representations in low-texture regions. It is chosen when photometric loss alone leads to ambiguous density/color distributions.

### Inter and Intra LoD Variance Measure
This variant measures the smoothness of image degradation across Level of Detail (LoD) transitions [S2, unofficial]. Inter LoD variance $V_{inter}^m$ measures if the same patch degrades smoothly across consecutive LoD transitions:
$$ V_{inter}^m = \frac{1}{|P|} \sum_{p \in P} \text{Var}_t [\Delta_t^m(p)] $$
Intra LoD variance $V_{intra}^m$ measures if one LoD transition degrades the image uniformly across patches:
$$ V_{intra}^m = \frac{1}{T - 1} \sum_{t=1}^{T-1} \text{Var}_{p \in P} [\Delta_t^m(p)] $$
where $P$ is the set of patches, $T$ is the number of LoD levels, and $\Delta_t^m(p)$ is the difference in rendering for patch $p$ at LoD $t$ [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Effectively reduces floating artifacts and noise in unbounded scenes; improves geometric consistency in low-texture areas [S1, 9362-variance-regularization.md, unofficial].
*   **Limitations:** Adds computational overhead; requires careful tuning of `varianceCoefficient` to avoid over-smoothing [S1, unofficial].
*   **When to Use:** When using neural radiance fields or voxel-based representations in unbounded or sparse scenes where floaters are a problem [S1, 7645-f2-nerf-training-loss.md, unofficial].
*   **When Not to Use:** For bounded, well-textured scenes where photometric loss is sufficient, or when computational resources are extremely limited [G].

## Background
Variance Loss originates from implementations in open-source radiance field optimization frameworks, specifically noted in the Clear-plenoxels repository [S1, unofficial]. The concept of using variance to regularize radiance fields has been further explored in the context of Level of Detail (LoD) management in KoalaGS [S2, unofficial].

## Sources
[S1] nortonBryan/Clear-plenoxels, https://github.com/nortonBryan/Clear-plenoxels, fetched 2026-10-27 (unofficial)
[S2] KoalaGS: Complexity-Aware Continuous Level of Detail for Gaussian Splatting, https://arxiv.org/abs/2610.28615, fetched 2026-10-26 (unofficial)

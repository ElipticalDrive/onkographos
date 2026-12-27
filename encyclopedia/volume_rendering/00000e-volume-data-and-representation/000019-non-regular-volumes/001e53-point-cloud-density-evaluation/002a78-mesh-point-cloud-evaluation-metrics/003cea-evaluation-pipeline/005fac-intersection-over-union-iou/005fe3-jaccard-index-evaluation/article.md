# Jaccard Index Evaluation
Also called: Intersection over Union, IoU for Volumes, Jaccard Index

## Overview
A metric used to evaluate voxel segmentation quality by computing the Jaccard index between target and predicted voxel grids [S3, unofficial]. It measures spatial overlap within a specified region [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Inputs: `target` (ground-truth voxel grid), `pred` (predicted voxel grid), `region` (spatial mask restricting evaluation) [S1, S3, unofficial].
- Output: The Jaccard index (IoU) for the evaluated region [S2, unofficial].

**Data Structures:**
- `target.voxel` and `pred.voxel`: Arrays matching the evaluation grid [S3, unofficial].
- `region`: A boolean array defining the active evaluation volume [S1, unofficial].

**Steps:**
1. For each class, extract binary masks for the target and predicted voxel grids within the `region` mask [S1, S3, unofficial].
2. Compute the intersection count by counting non-zero elements in the bitwise AND of the target, predicted, and region masks [S1, unofficial].
3. Compute the union count by counting non-zero elements in the bitwise OR of the target and predicted masks, masked by the region [S1, unofficial].
4. Calculate the denominator as $n_a + n_b - \text{shared}$, where $n_a$ and $n_b$ are the voxel counts in the target and predicted masks, and $\text{shared}$ is the intersection count [S2, unofficial].
5. If the denominator is zero, return 1.0 because two empty sets are identical [S2, unofficial]. Otherwise, return $\text{shared} / \text{denominator}$ [S2, unofficial].

**Formulas:**
The Jaccard index is defined as $J = \frac{|A \cap B|}{|A \cup B|} = \frac{\text{shared}}{n_a + n_b - \text{shared}}$ [S2, unofficial].

**Parameters:**
- `num_classes`: Specifies the number of distinct classes for multi-class evaluation [S3, unofficial].

**Edge Cases and Pitfalls:**
- Empty sets are handled by returning 1.0 when the union is zero [S2, unofficial].
- The two sets must live on the same lattice with identical grid origin and spacing, as coordinates are compared as given [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_jaccard_index(target, pred, region, num_classes):
    """Compute mean Jaccard Index (IoU) for voxel grids within a region.
    Inputs are expected as 1D sequences or flattened grids for iteration."""
    total_iou = 0.0
    count = 0
    for c in range(num_classes):
        # Extract binary masks for class c
        mask_a = [1 if v == c else 0 for v in target]
        mask_b = [1 if v == c else 0 for v in pred]
        active = [1 if r else 0 for r in region]
        
        # Apply region mask
        active_a = [a & r for a, r in zip(mask_a, active)]
        active_b = [b & r for b, r in zip(mask_b, active)]
        
        # Compute intersection and union counts
        intersection = [a & b for a, b in zip(active_a, active_b)]
        union = [a | b for a, b in zip(active_a, active_b)]
        
        n_intersection = sum(intersection)
        n_union = sum(union)
        
        # Handle empty sets
        if n_union == 0:
            iou = 1.0
        else:
            iou = n_intersection / n_union
            
        total_iou += iou
        count += 1
        
    return total_iou / count if count > 0 else 0.0
```

## Subtopics

### Modified Jaccard Index with Spatial Tolerance
A metric to measure the spatial overlap between a set of voxels with the highest variances and a set of voxels with the highest errors, relaxing the strict intersection requirement of the standard Jaccard index [S4]. It differs from the standard variant by expanding the top-error voxel set with one-voxel neighbors of its original members before computing the intersection and union [S4]. Choose this when evaluating uncertainty quantification in scene representation networks, specifically to assess whether high-variance voxels are spatially adjacent to high-error voxels rather than requiring exact coincidence [S4]. It typically evaluates the top 1% or 5% ranked variances and errors [S4].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Strengths:** Provides a clear, interpretable overlap score [S2, unofficial]. The modified variant accounts for spatial proximity when exact voxel coincidence is not guaranteed [S4].
- **Limitations:** Requires identical grid spacing for both masks [S2, unofficial]. The modified variant requires computing variance and error maps, which are not available for non-uncertain models [S4].
- **When to Use:** For voxel segmentation tasks evaluating predicted voxel grids against ground truth [S3, unofficial]. Use the modified variant when evaluating models that output variance estimates alongside predictions, particularly in super-resolution or reconstruction tasks [S4].

## Background
The Jaccard Index, also known as Intersection over Union (IoU), is a classic set similarity metric [S2, unofficial]. In volume rendering and voxel segmentation, it has been adopted to evaluate the quality of predicted voxel grids against ground truth [S3, unofficial]. The Modified Jaccard Index with Spatial Tolerance was proposed in the context of Regularized Multi-Decoder Ensembles for error-aware scene representation, specifically to evaluate the correlation between prediction variance and reconstruction error in super-resolution networks [S4].

## Sources
[S1] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)
[S2] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
[S3] cvlab-epfl/voxel2mesh, https://github.com/cvlab-epfl/voxel2mesh, fetched 2026-10-27 (unofficial)
[S4] Regularized Multi-Decoder Ensemble for an Error-Aware Scene Representation Network, https://doi.org/10.1109/tvcg.2024.3456357, fetched 2026-10-26

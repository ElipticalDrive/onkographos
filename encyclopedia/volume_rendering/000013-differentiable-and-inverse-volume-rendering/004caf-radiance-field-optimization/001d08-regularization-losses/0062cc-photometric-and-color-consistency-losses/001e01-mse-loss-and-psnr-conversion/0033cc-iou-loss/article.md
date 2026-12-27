# IoU Loss

Also called: Intersection over Union (IoU) Loss

## Overview
IoU Loss is a binary segmentation loss metric that computes the ratio of overlapping voxels above a threshold to the total union of predicted and target voxels [S1, unofficial]. It measures structural overlap on discrete voxel grids rather than continuous intensity differences.

## How it works
**Inputs and Outputs:**
- **Input:** A predicted density field $\hat{v}$ and a target binary mask $t_v$ [S1, unofficial].
- **Output:** A scalar loss value $L_{\text{IoU}} = 1 - \text{IoU}$ [S1, unofficial].

**Data Structures:**
- Not given in the sources.

**Parameters:**
- **Threshold ($\tau$):** Prediction threshold for binarization, default 0.9 [S1, unofficial].

**Formula:**
The Intersection over Union is calculated as:
$$
\text{IoU} = \frac{|\{v \mid \hat{v} > \tau\} \cap \{v \mid t_v > 0\}|}{|\{v \mid \hat{v} > \tau\} \cup \{v \mid t_v > 0\}|}
$$
Where $|\cdot|$ denotes set cardinality, $\{v \mid \hat{v} > \tau\}$ is the set of predicted voxels exceeding $\tau$, and $\{v \mid t_v > 0\}$ is the set of target voxels [S1, unofficial].

**Steps:**
1. **Binarize Prediction:** Create a binary mask $\hat{m}$ where $\hat{m}_v = 1$ if $\hat{v}_v > \tau$, else $0$ [S1, unofficial].
2. **Compute Intersection:** Calculate the cardinality of voxels where both $\hat{m}_v = 1$ and $t_v = 1$ [S1, unofficial].
3. **Compute Union:** Calculate the cardinality of voxels where $\hat{m}_v = 1$ or $t_v = 1$ [S1, unofficial].
4. **Calculate IoU:** Divide intersection by union [S1, unofficial].
5. **Compute Loss:** $L_{\text{IoU}} = 1 - \text{IoU}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iou_loss(predicted_density, target_mask, threshold=0.9):
    pred_binary = (predicted_density > threshold).float()
    intersection = (pred_binary * target_mask).sum()
    union = (pred_binary | target_mask).sum()
    if union == 0:
        return 0.0
    iou = intersection / union
    return 1.0 - iou
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** Occurs when the union is empty. Not given in the sources. [G] Standard convention returns 0 loss if both masks are empty.

## Subtopics

### [Instance Segmentation Loss](10594-instance-segmentation-loss.md)
Instance Segmentation Loss trains the instance branch of a radiance field to produce 3D-consistent instance segmentation maps by minimizing a cross-entropy loss against multi-view 2D ground truth labels. It addresses the inherent 3D inconsistency of 2D segmentation predictions by combining instance classification with a depth-aware smoothness regularization term. Unlike [IoU Loss](7110-iou-loss.md), which measures overlap on discrete voxel grids, this method operates on continuous ray-based volume predictions and is specifically designed for differentiable volume rendering pipelines where the density and color fields are pre-trained.

### [Mean Intersection over Union (mIoU)](12965-mean-intersection-over-union-miou.md)
Mean Intersection over Union (mIoU) is a segmentation evaluation metric that quantifies the overlap between predicted and ground-truth masks by averaging the Intersection over Union (IoU) across all semantic classes. It serves as a standard accuracy measure for semantic segmentation tasks, distinct from pixel accuracy which can be skewed by class imbalance.

### [Bounding Box Regression Loss Selection](13816-bounding-box-regression-loss-selection.md)
Bounding Box Regression Loss Selection determines the objective function used to optimize the geometric parameters (position, size, orientation) of 3D bounding boxes during radiance-field-based object detection. It solves the problem of converging to accurate box coordinates by balancing overlap maximization against center-distance minimization. It differs from its parent, [IoU Loss](7110-iou-loss.md), by incorporating additional geometric penalties (such as center distance) to improve convergence speed and handling oriented (rotated) boxes, which standard axis-aligned IoU does not natively support.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Dr. TVAM – Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://github.com/rgl-epfl/drtvam, fetched 2026-10-26 (unofficial)

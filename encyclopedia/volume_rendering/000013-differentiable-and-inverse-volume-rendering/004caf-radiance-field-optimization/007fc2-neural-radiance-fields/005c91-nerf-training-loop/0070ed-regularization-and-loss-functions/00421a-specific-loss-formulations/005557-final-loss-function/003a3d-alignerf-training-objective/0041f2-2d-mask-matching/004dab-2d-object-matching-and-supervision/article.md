# 2D Object Matching and Supervision

Also called: Hungarian Algorithm Association, sIoU/CES Cost Calculation, 2D Object Supervision with Hungarian Matching, Hungarian Association, Instance Matching, Optimal Association and Supervision, SAM Instance Matching

## Overview
This method supervises 3D object decomposition by associating predicted 2D object masks with ground truth 2D object masks across multiple views using the Hungarian algorithm [S2, unofficial]. It solves the problem of variable object counts and ordering inconsistencies across different camera views, ensuring that the 3D object field learns consistent instance identities [S2, unofficial]. Unlike simple pixel-wise losses, it handles the permutation invariance of object instances by finding the optimal bipartite matching between predicted and ground truth masks based on Soft Intersection-over-Union (sIoU) and Cross-Entropy Score (CES) costs [S2, unofficial]. In the context of AligNeRF, it also associates SAM instance masks with registry entries to maintain global instance IDs [S1, unofficial].

## How it works
The method operates in two distinct contexts depending on the source: supervising a 3D Object Field (DM-NeRF) [S2, unofficial] and associating SAM masks with a Gaussian registry (DIGS) [S1, unofficial]. Both use the Hungarian algorithm for optimal assignment [S1, S2, unofficial].

### Inputs and Outputs
**DM-NeRF Context [S2, unofficial]:**
*   **Inputs:**
    *   $L$: Number of rendered image pairs [S2, unofficial].
    *   $I_l \in \mathbb{R}^{U \times V \times (H+1)}$: 2D object prediction for view $l$, where $U, V$ are image dimensions and $H$ is the predefined number of solid objects [S2, unofficial].
    *   $\bar{I}_l \in \mathbb{R}^{U \times V \times T}$: 2D ground truth object labels for view $l$, where $T$ is the number of ground truth objects [S2, unofficial].
*   **Outputs:**
    *   $\ell_{2d\_obj}$: The final 2D object supervision loss [S2, unofficial].
    *   Reordered predicted masks aligned with ground truth indices [S2, unofficial].

**DIGS Context [S1, unofficial]:**
*   **Inputs:**
    *   $\{\Omega_i\}$: Set of SAM instance masks for a frame [S1, unofficial].
    *   $\{R_j\}$: Set of predicted regions from the registry [S1, unofficial].
    *   $\theta_{iou}$: IoU threshold for matching [S1, unofficial].
*   **Outputs:**
    *   $\sigma^*$: Optimal matching permutation [S1, unofficial].
    *   $\phi(i)$: Global ID assignment for each SAM mask [S1, unofficial].

### Data Structures
1.  **Cost Matrix ($C$):** A 2D matrix where $C_{h,t}$ represents the cost of associating predicted object $h$ with ground truth object $t$ [S2, unofficial].
2.  **Matching Permutation ($\sigma$):** A mapping from predicted indices to ground truth indices [S2, unofficial].
3.  **Global ID Map ($\phi$):** A function mapping SAM mask indices to persistent instance IDs [S1, unofficial].

### Steps
1.  **Reshape Inputs (DM-NeRF only):** For each image pair $l$, extract the first $H$ dimensions of $I_l$ (solid object predictions) and reshape into $M \in \mathbb{R}^{N \times H}$, where $N = U \times V$ [S2, unofficial]. Reshape $\bar{I}_l$ into $\bar{M} \in \mathbb{R}^{N \times T}$ [S2, unofficial].
2.  **Compute Cost Matrix:** Calculate the cost $C_{h,t}$ for each pair of predicted mask $h$ and ground truth mask $t$ [S2, unofficial]. The total cost is the sum of sIoU and CES components: $C_{h,t} = C^{sIoU}_{h,t} + C^{CES}_{h,t}$ [S2, unofficial].
3.  **Hungarian Association:** Feed the cost matrix $C$ into the Hungarian algorithm (Kuhn, 1955) to find the optimal permutation $\sigma^*$ that minimizes the total cost [S2, S1, unofficial].
4.  **Reorder and Assign (DM-NeRF only):** Reorder the predicted object masks $M$ according to $\sigma^*$ so that the $t$-th predicted mask aligns with the $t$-th ground truth mask [S2, unofficial].
5.  **Global ID Assignment (DIGS only):** Assign global IDs based on match quality: $\phi(i) = ID(R_{\sigma^*(i)})$ if $C_{i,\sigma^*(i)} \ge \theta_{iou}$, else $NewID()$ [S1, unofficial]. If the maximum IoU for a mask is $\ge \theta_{iou}$, inherit the best overlapping ID (greedy fallback) to handle many-to-one matching under occlusion fragmentation [S1, unofficial].
6.  **Compute Loss (DM-NeRF only):** Calculate the loss for each image pair $l$ by averaging the costs of the matched pairs: $sIoU_l = \frac{1}{T} \sum_{t=1}^T (C^{sIoU}_{t,t})$ and $CES_l = \frac{1}{T} \sum_{t=1}^T (C^{CES}_{t,t})$ [S2, unofficial]. The final loss is the average over all $L$ images: $\ell_{2d\_obj} = \frac{1}{L} \sum_{l=1}^L (sIoU_l + CES_l)$ [S2, unofficial].

### Formulas
*   **Soft Intersection-over-Union (sIoU) Cost [S2, unofficial]:**
    $$ C^{sIoU}_{h,t} = \frac{ - \sum_{n=1}^N (M^n_h * \bar{M}^n_t) }{ \sum_{n=1}^N M^n_h + \sum_{n=1}^N \bar{M}^n_t - \sum_{n=1}^N (M^n_h * \bar{M}^n_t) } $$
    *Note: Source [S2, unofficial] presents two conflicting formulas for sIoU; Eq. 3 includes a negative sign for minimization, while Eq. 11 lacks it [S2, unofficial]. The negative formulation is used here to align with Hungarian minimization.*
*   **Cross-Entropy Score (CES) Cost [S2, unofficial]:**
    $$ C^{CES}_{h,t} = -\frac{1}{N} \sum_{n=1}^{N} \left[ \bar{M}^n_t \log M^n_h + (1 - \bar{M}^n_t) \log (1 - M^n_h) \right] $$
*   **DIGS Context Cost [S1, unofficial]:**
    $$ C_{i,j} = \frac{ |\Omega_i \cap R_j| }{ |\Omega_i \cup R_j| } $$
    The Hungarian algorithm minimizes $\sum_i (1 - C_{i,\sigma(i)})$, effectively maximizing IoU [S1, unofficial].
*   **Optimal Matching [S1, unofficial]:**
    $$ \sigma^* = \arg\min_\sigma \sum_i (1 - C_{i,\sigma(i)}) $$
*   **Global ID Assignment [S1, unofficial]:**
    $$ \phi(i) = ID(R_{\sigma^*(i)}) \text{ if } C_{i,\sigma^*(i)} \ge \theta_{iou}, \text{ else } NewID() $$
*   **Final Loss Terms [S2, unofficial]:**
    $$ sIoU_l = \frac{1}{T}\sum_{t=1}^T(\boldsymbol{C}^{sIoU}_{t,t}), \quad CES_l = \frac{1}{T}\sum_{t=1}^T(\boldsymbol{C}^{CES}_{t,t}), \quad \ell_{2d\_obj} = \frac{1}{L}\sum_{l=1}^L (sIoU_l + CES_l) $$

### Parameters
*   $\theta_{iou}$: IoU threshold for matching. Value: 0.4 [S1, unofficial].
*   $H$: Predefined number of objects in prediction [S2, unofficial].
*   $T$: Number of ground truth objects [S2, unofficial].

### Edge Cases and Pitfalls
*   **Variable Object Counts:** The number of ground truth objects $T$ varies per view, while $H$ is fixed [S2, unofficial].
*   **Occlusion Fragmentation:** In DIGS, occlusion can cause one object to fragment into multiple SAM masks [S1, unofficial]. The greedy fallback (inheriting ID if max IoU $\ge \theta_{iou}$) allows many-to-one matching [S1, unofficial].
*   **Cost Sign Conflict:** The sIoU formula in [S2, unofficial] has conflicting signs between equations [S2, unofficial]. Implementation must ensure the cost is minimized (negative IoU) consistently with the Hungarian solver [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_siou_cost(M_h, M_t):
    """Compute sIoU cost between predicted mask M_h and ground truth M_t."""
    intersection = np.sum(M_h * M_t)
    sum_h = np.sum(M_h)
    sum_t = np.sum(M_t)
    union = sum_h + sum_t - intersection
    if union == 0:
        return 0.0
    iou = intersection / union
    return -iou  # Negative IoU for minimization

def compute_ces_cost(M_h, M_t, epsilon=1e-7):
    """Compute Cross-Entropy Score cost."""
    M_h_clipped = np.clip(M_h, epsilon, 1 - epsilon)
    ce = -np.mean(M_t * np.log(M_h_clipped) + (1 - M_t) * np.log(1 - M_h_clipped))
    return ce

def hungarian_association(M_pred, M_gt):
    """Associate predicted masks with ground truth masks using Hungarian algorithm."""
    H = M_pred.shape[1]
    T = M_gt.shape[1]
    cost_matrix = np.zeros((H, T))
    for h in range(H):
        for t in range(T):
            cost_matrix[h, t] = compute_siou_cost(M_pred[:, h], M_gt[:, t]) + compute_ces_cost(M_pred[:, h], M_gt[:, t])
    # Solve Hungarian algorithm (Kuhn, 1955) using a standard O(n^3) solver
    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    # Reorder predicted masks to align with ground truth indices
    M_pred_reordered = M_pred[:, col_indices]
    return M_pred_reordered

def compute_2d_obj_loss(M_pred_batch, M_gt_batch):
    """Compute the final 2D object loss over L image pairs."""
    L = len(M_pred_batch)
    total_loss = 0.0
    for l in range(L):
        M_pred = M_pred_batch[l]
        M_gt = M_gt_batch[l]
        T = M_gt.shape[1]
        M_pred_aligned = hungarian_association(M_pred, M_gt)
        s_iou_sum = 0.0
        ces_sum = 0.0
        for t in range(T):
            s_iou_sum += compute_siou_cost(M_pred_aligned[:, t], M_gt[:, t])
            ces_sum += compute_ces_cost(M_pred_aligned[:, t], M_gt[:, t])
        s_iou_l = s_iou_sum / T
        ces_l = ces_sum / T
        total_loss += (s_iou_l + ces_l)
    return total_loss / L

def assign_global_ids_digs(sam_masks, registry_regions, theta_iou=0.4):
    """Assign global IDs to SAM masks based on IoU with registry regions."""
    N_sam = len(sam_masks)
    N_reg = len(registry_regions)
    if N_sam == 0 or N_reg == 0:
        return [None] * N_sam
    cost_matrix = np.zeros((N_sam, N_reg))
    for i in range(N_sam):
        for j in range(N_reg):
            intersection = np.sum(sam_masks[i] & registry_regions[j])
            union = np.sum(sam_masks[i] | registry_regions[j])
            iou = intersection / union if union > 0 else 0.0
            cost_matrix[i, j] = 1.0 - iou
    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    global_ids = [None] * N_sam
    for i in range(N_sam):
        if i in row_indices:
            idx = np.where(row_indices == i)[0][0]
            j = col_indices[idx]
            iou = 1.0 - cost_matrix[i, j]
            if iou >= theta_iou:
                global_ids[i] = registry_regions[j].id  # Inherit best overlapping ID
            else:
                global_ids[i] = "NewID()"
        else:
            global_ids[i] = "NewID()"
    return global_ids
```

## Subtopics

### HIGS Object Grounding Loss
A loss function for training the object grounding model that matches predicted objects to ground-truth objects and computes prediction errors [S3, unofficial]. It matches predicted and ground-truth objects using the Hungarian algorithm with a distance composed of: (1) product of predicted target world confidence and ground-truth words referring to the target object (binary masks), plus (2) L1 norm and generalized IoU between predicted objects and ground-truth objects [S3, unofficial]. It computes focal loss for target word prediction, L1 loss and generalized IoU loss for object bounding-box prediction, and cross-entropy and dice loss for grid mask prediction [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Handles variable object counts and ordering invariance effectively [S2, unofficial]. DIGS uses it for efficient streaming instance management [S1, unofficial].
*   **Limitations:** Requires ground truth 2D masks for supervision [S2, unofficial].

## Background
The method originates from DM-NeRF (Yang et al., 2019b), which introduced the Optimal Association and Supervision strategy using the Hungarian algorithm for 3D scene decomposition [S2, unofficial]. It builds on the Hungarian algorithm (Kuhn, 1955) for bipartite matching [S2, unofficial]. DIGS adapts this approach for open-vocabulary 3D segmentation by associating SAM masks with a Gaussian registry [S1, unofficial].

## Sources
[S1] DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation, https://doi.org/10.48550/arxiv.2610.16177, fetched 2026-10-26 (unofficial)
[S2] DM-NeRF: 3D Scene Geometry Decomposition and Manipulation from 2D Images, https://arxiv.org/abs/2208.07227v2, fetched 2026-10-26 (unofficial)
[S3] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)

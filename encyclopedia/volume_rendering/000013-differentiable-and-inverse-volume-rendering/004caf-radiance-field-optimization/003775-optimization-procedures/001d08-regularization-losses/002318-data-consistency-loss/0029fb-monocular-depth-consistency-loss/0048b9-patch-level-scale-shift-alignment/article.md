# Patch-level Scale-Shift Alignment

Also called: Patch-level fitting, Patch-level scale-shift adjustment, Patch-wise scale-shift fitting, Patch-wise scale-shift invariant loss

## Overview
Patch-level Scale-Shift Alignment is a regularization technique that adapts monocular depth estimation (MDE) outputs to a Neural Radiance Field (NeRF) scene by optimizing scale and shift parameters locally per image patch rather than globally per image [S1, unofficial]. It solves the problem of local misalignment errors that arise when a single global transformation fails to account for depth inconsistencies among different objects within the same scene [S1, unofficial]. Unlike its sibling [Monocular Depth Consistency Loss](4668-monocular-depth-consistency-loss.md), which computes a single scale-shift pair for the entire batch or image, this method partitions the depth map into non-overlapping patches to minimize local alignment errors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $S$: The set of images in the scene [S1, unofficial].
    *   $D^*_i(p)$: The predicted depth value at pixel $p$ for image $i \in S$ (rendered or estimated) [S1, unofficial].
    *   $\bar{D}_i(p)$: The target depth value at pixel $p$ for image $i \in S$ (monocular depth prior or ground truth) [S1, unofficial].
    *   $P$: The set of pixels belonging to a specific non-overlapping patch [S1, unofficial].
*   **Outputs:**
    *   $w_i$: The scale parameter for the patch [S1, unofficial].
    *   $q_i$: The shift parameter for the patch [S1, unofficial].
    *   $L$: The total alignment loss [S1, unofficial].

**Data Structures:**
*   The depth map is partitioned into a grid of non-overlapping patches [S1, unofficial].
*   Standard implementation uses a patch resolution of $80 \times 80$ pixels [S1, unofficial].

**Parameters:**
*   **Patch Resolution:** $80 \times 80$ pixels. This size balances local adaptability against computational overhead [S1, unofficial].

**Steps:**
1.  Partition the depth map of each image $i \in S$ into non-overlapping patches of size $80 \times 80$ pixels [S1, unofficial].
2.  For each patch $P$ in each image $i$, define the optimization objective to find scale $w_i$ and shift $q_i$ that minimize the alignment error between the predicted depth $D^*_i(p)$ and the target depth $\bar{D}_i(p)$ [S1, unofficial].
3.  Solve for the optimal parameters $(w_i, q_i)$ using a closed-form least-squares solution [S1, unofficial].
4.  Compute the loss contribution for the patch using the aligned parameters [S1, unofficial].
5.  Sum the loss contributions across all patches and all images in the set $S$ to obtain the total loss $L$ [S1, unofficial].

**Formulas:**
The total loss is defined as [S1, unofficial]:

$$
L = \sum_{I_i \in S} \sum_{p \in P} \| (w_i D^*_i(p) + q_i) - \bar{D}_i(p) \|
$$

where $w_i$ and $q_i$ are the patch-specific scale and shift, $D^*_i(p)$ is the predicted depth, and $\bar{D}_i(p)$ is the target depth. The norm $\| \cdot \|$ denotes the L2 norm (or squared error) consistent with the least-squares optimization criterion [S1, unofficial].

The parameters $(w_i, q_i)$ are determined by minimizing the sum of squared errors within the patch [S1, unofficial]:

$$
(w_i, q_i) = \arg \min_{w_i, q_i} \sum_{p \in P} \| (w_i D^*_i(p) + q_i) - \bar{D}_i(p) \|^2
$$

This can be rewritten in matrix form. Let $h_i = [w_i, q_i]^T$ and $\vec{D}_i(p) = [D^*_i(p), 1]^T$. The optimal $h_i$ is given by [S1, unofficial]:

$$
h_i^{opt} = \left( \sum_{p \in P} \vec{D}_i(p) \vec{D}_i(p)^T \right)^{-1} \left( \sum_{p \in P} \vec{D}_i(p) \bar{D}_i(p) \right)
$$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def patch_level_scale_shift_alignment(predicted_depth, target_depth, patch_size=80):
    """
    Computes the patch-level scale-shift alignment loss.
    
    Args:
        predicted_depth (np.ndarray): 2D array of shape (H, W), predicted depth D*.
        target_depth (np.ndarray): 2D array of shape (H, W), target depth D_bar.
        patch_size (int): Size of the square patches (default 80).
        
    Returns:
        float: Total loss L.
    """
    H, W = predicted_depth.shape
    total_loss = 0.0
    
    for y in range(0, H, patch_size):
        for x in range(0, W, patch_size):
            y_end = min(y + patch_size, H)
            x_end = min(x + patch_size, W)
            
            p_pred = predicted_depth[y:y_end, x:x_end]
            p_target = target_depth[y:y_end, x:x_end]
            
            pred_flat = p_pred.flatten()
            target_flat = p_target.flatten()
            N = len(pred_flat)
            
            if N == 0:
                continue
            
            # Construct feature vector [D*, 1] for each pixel
            features = np.column_stack((pred_flat, np.ones(N)))
            
            # Compute closed-form least-squares solution: h = (X^T X)^-1 X^T y
            XtX = features.T @ features
            Xty = features.T @ target_flat
            
            # Guard against singular matrix (zero variance in predicted depth) [G]
            if np.linalg.det(XtX) < 1e-12:
                continue
                
            h_opt = np.linalg.solve(XtX, Xty)
            w, q = h_opt
            
            # Compute aligned prediction and residual
            aligned_pred = w * pred_flat + q
            residual = aligned_pred - target_flat
            
            # Accumulate loss using squared error per patch, consistent with least-squares optimization [S1, unofficial]
            total_loss += np.sum(residual ** 2)
            
    return total_loss
```

**Edge Cases and Pitfalls:**
*   **Singular Matrices:** If the predicted depth within a patch is constant (zero variance), the matrix $\sum \vec{D}_i(p) \vec{D}_i(p)^T$ becomes singular, making the least-squares solution undefined [G]. A guard should check for variance or use a pseudo-inverse [G].
*   **Boundary Conditions:** Patches at the image boundaries may be smaller than $80 \times 80$ if the image dimensions are not multiples of the patch size [G]. The loop bounds naturally handle these partial patches without modifying the summation logic [G].

## Subtopics

### [Patch-based Depth Correlation Loss](17430-patch-based-depth-correlation-loss.md)
A regularization loss that encourages rendered depth maps to align with monocular depth priors by maximizing the Pearson Correlation Coefficient (PCC) between corresponding image patches, thereby enforcing local structural consistency without requiring global scale/shift alignment. It differs from [Patch-level Scale-Shift Alignment](12336-patch-level-scale-shift-alignment.md) by avoiding explicit parameter estimation for scale and shift, which can introduce unwanted distortion if the transformation is not constant across pixels, and instead relies on rank-order similarity within local neighborhoods.

## Operating characteristics
*   **Time Complexity:** The complexity is linear with respect to the number of pixels in the depth map, $O(H \times W)$, as each pixel is processed exactly once within its respective patch [G]. The per-patch least-squares solution involves a fixed-size $2 \times 2$ matrix inversion, which is $O(1)$ per patch [G].
*   **Memory Complexity:** $O(H \times W)$ to store the depth maps [G]. The additional memory for patch processing is minimal, requiring storage for the $2 \times 2$ matrix and vectors of size $N$ (patch pixel count) during the solve step [G].
*   **Strengths:** Significantly reduces misalignment errors in rendered depth maps compared to image-level fitting, especially in scenes with depth inconsistencies among different objects [S1, unofficial]. It adapts locally to the depth structure [S1, unofficial].
*   **Limitations:** Computationally more expensive than global fitting due to the repeated matrix operations [G]. It may overfit to noise in the monocular depth prior if the patches are too small or the prior is unreliable [G].
*   **When to use:** Use when monocular depth priors exhibit local scale/shift variations that a global fit cannot correct, such as in sparse-view NeRF training where MDE outputs may have inconsistent absolute scales across different regions [S1, unofficial].
*   **When not to use:** Avoid if computational resources are extremely limited and global alignment is sufficient, or if the depth prior is known to be globally consistent [G].

## Background
Patch-level Scale-Shift Alignment was introduced in the context of boosting radiance fields from sparse inputs using monocular depth adaptation [S1, unofficial]. It is a core component of the DaRF (Depth-aware Radiance Fields) method [S1, unofficial]. The technique builds upon the concept of scale-shift invariant loss [39] and least-square alignment [53], adapting them to a patch-wise granularity to handle the limitations of global fitting in complex scenes [S1, unofficial]. It is applied in DaRF to refine MDE depth maps during sparse-view NeRF training [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)

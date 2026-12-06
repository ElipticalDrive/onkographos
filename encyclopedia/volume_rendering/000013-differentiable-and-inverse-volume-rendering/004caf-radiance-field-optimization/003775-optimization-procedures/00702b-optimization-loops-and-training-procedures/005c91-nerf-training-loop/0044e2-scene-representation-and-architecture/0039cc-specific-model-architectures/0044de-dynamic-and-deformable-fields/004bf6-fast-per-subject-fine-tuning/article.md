# Fast Per-subject Fine-tuning


## Overview
Fast Per-subject Fine-tuning is a compensation strategy applied after initial generalizable training to address artifacts and imperfections for unseen persons in dynamic radiance fields [S1]. It solves the problem of limited training data and identity diversity by treating the network optimized on a performer as an initialization state, then optimizing specific parameters for a new subject [S1]. It sets itself apart from sibling methods like Neural Deformable Voxel Grid (NDVG) and Dynamic Neural Radiance Fields (TöRF) by focusing on rapid parameter adaptation for specific identities rather than learning a unified deformation field for all subjects [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained generalizable model (trained on various subjects/performers) and a new unseen subject with sparse input views [S1].
*   **Output:** A refined radiance field specific to the unseen subject with reduced artifacts [S1].

**Data Structures:**
*   `MLP_B`: Feature blending network (frozen during fine-tuning) [S1].
*   `MLP_d`: Deformation field network (optimized during fine-tuning) [S1].
*   `Phi`: Generalizable neural radiance field (optimized during fine-tuning) [S1].

**Steps:**
1.  **Initialization:** The network is pre-trained on a dataset of various subjects/performers. During this phase, the feature blending network `MLP_B` is trained and then frozen [S1].
2.  **Subject Adaptation:** When a new, unseen subject is provided, the parameters of the deformation field `MLP_d` and the generalizable neural radiance field `Phi` are set to be optimized, while `MLP_B` remains frozen [S1].
3.  **Optimization:** The model is fine-tuned on the unseen subject's data by optimizing `MLP_d` and `Phi` to compensate for artifacts and imperfections [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pre-training phase (completed before fine-tuning)
# 1. Train MLP_B, MLP_d, and Phi on various subjects
# 2. Freeze MLP_B
mlp_b.requires_grad = False

# Fine-tuning phase for a new unseen subject
def fast_per_subject_fine_tuning(unseen_subject_data, mlp_b, mlp_d, phi, learning_rate=1e-4):
    # 1. Initialize optimization for specific parameters
    mlp_d.train()
    phi.train()
    optimizer = Optimizer(parameters=[mlp_d.parameters(), phi.parameters()], lr=learning_rate)
    
    # 2. Optimize parameters on the unseen subject's data
    for batch in unseen_subject_data:
        # Forward pass: render image using warped points from canonical space
        # Deformation field MLP_d maps observed coordinates to canonical space
        # Generalizable field Phi maps canonical coordinates to density/color
        # Volume rendering is performed as defined in the parent article [G]
        rendered_image = volume_render(batch.rays, mlp_d, phi, mlp_b)
        
        # Compute loss (e.g., L1 or L2 between rendered and ground truth)
        loss = sum(abs(rendered_image - batch.gt_image)) / len(batch.gt_image)
        
        # Backpropagate and update only MLP_d and Phi
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
    return mlp_d, phi
```

**Edge Cases and Pitfalls:**
*   **Sparsity of Input Views:** Artifacts and lack of high-frequency details may persist if input views are too sparse, even after fine-tuning [S1].
*   **Identity Diversity:** Significant differences between the pre-training subjects and the unseen subject may still cause artifacts due to limited training data [S1].

## Subtopics

### [Meta-learning Pretraining for Portrait NeRF](13404-meta-learning-pretraining-for-portrait-nerf.md)
A meta-learning approach to pretrain a NeRF model parameter $\theta_p^*$ that can easily adapt to capturing an unseen subject’s appearance and geometry by learning common representations (head geometry, occlusion) from a dataset of subjects.

## Operating characteristics
*   **Time Complexity:** Fast, as it only optimizes a subset of parameters (`MLP_d` and `Phi`) for a single subject [S1].
*   **Memory Complexity:** Low, as `MLP_B` is frozen and does not require gradient storage [S1].
*   **Strengths:** Effective at reducing artifacts for unseen persons; leverages generalizable features from pre-training [S1].
*   **Limitations:** Dependent on the quality of the pre-trained model; may not fully recover high-frequency details from very sparse inputs [S1].
*   **When to Use:** When rendering unseen subjects with sparse input views after a generalizable model has been trained [S1].

## Background
Originated in the HumanNeRF paper (2022) as a compensation strategy for generalizable human radiance fields [S1].

## Sources
[S1] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26

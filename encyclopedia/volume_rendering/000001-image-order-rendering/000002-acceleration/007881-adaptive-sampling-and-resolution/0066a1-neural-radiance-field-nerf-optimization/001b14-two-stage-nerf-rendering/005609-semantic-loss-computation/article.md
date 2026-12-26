# Semantic Loss Computation

Also called: 2D semantic loss, Semantic Loss (L_2D_sem)

## Overview
Semantic Loss Computation is a multi-class cross-entropy training objective used to encourage rendered semantic labels to be consistent with provided ground-truth, noisy, or partial 2D labels [S1]. It aligns 3D semantic fields with weak supervision by minimizing the cross-entropy difference between ground-truth semantic probabilities and volume-rendered semantic predictions [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of camera rays $R$, ground-truth multi-class semantic probabilities $p_l(r)$ for each class $l$, and predicted semantic logits from the neural field [S1].
*   **Outputs:** A scalar loss value $L_{\text{sem}}$ (or $L_{2D}^{sem}$) used for backpropagation [S1].

**Data Structures:**
*   **Ray Set $R$:** A collection of camera rays processed during training [S1].
*   **Semantic Logits:** For each ray $r$, the neural field outputs a vector of logits $\mathbf{z}(r) \in \mathbb{R}^L$, where $L$ is the number of semantic classes [S1].
*   **Ground Truth:** A probability distribution $p_l(r)$ for each class $l$ at ray $r$ [S1].

**Steps:**
1.  **Ray Projection and Feature Fetching:** At training time, project each query ray $r$ from the target view to the source views and fetch the corresponding ray-based features to capture contextual information [S2].
2.  **Two-Stage Sampling:** Apply coarse and fine ray sampling to generate sample points along each ray within a training batch [S2].
3.  **Semantic Logits Aggregation:** Volume-render the semantic logits along the ray for both coarse and fine stages, weighting per-sample logits with transmittance and density weights [S2].
4.  **Softmax Normalization:** Convert the aggregated coarse logits $Z_{lc}(r)$ and fine logits $Z_{lf}(r)$ into predicted probabilities $\hat{p}_{lc}(r)$ and $\hat{p}_{lf}(r)$ using softmax normalization [S1].
5.  **Loss Calculation:** Compute the cross-entropy loss for both coarse and fine predictions against the ground truth $p_l(r)$ [S2].

**Formulas:**
The basic semantic loss for a single stage is defined as [S1]:
$$ L_{2D}^{sem} = - \frac{1}{|R|} \sum_{r \in R} \sum_{l=1}^{L} p_l(r) \log \hat{p}_l(r) $$
where:
*   $|R|$ is the number of rays [S1].
*   $r$ is a camera ray [S1].
*   $L$ is the number of classes ($1 \le l \le L$) [S1].
*   $p_l(r)$ is the ground truth multi-class semantic probability for class $l$ at ray $r$ [S1].
*   $\hat{p}_l(r)$ is the predicted probability after softmax normalization [S1].

In methods using two-stage sampling, the total semantic loss combines coarse and fine predictions [S2]:
$$ L_{\text{sem}} = -\sum_{r \in \mathcal{R}} \sum_{l=1}^{L} \left( p_l(r) \log \hat{p}_{lc}(r) + p_l(r) \log \hat{p}_{lf}(r) \right) $$
where $\mathcal{R}$ is the set of sample rays within a training batch, and $\hat{p}_{lc}(r)$ and $\hat{p}_{lf}(r)$ are the predicted probabilities for the coarse and fine stages, respectively [S2].

The total training loss combines semantic and photometric losses [S2]:
$$ L_{\text{total}} = \lambda_1 L_{\text{sem}} + \lambda_2 L_{\text{photometric}} $$
where $L_{\text{photometric}}$ is the color rendering loss from the geometry-aware network [S2].

**Parameters:**
*   $\lambda_1, \lambda_2$: Weighting factors for semantic and photometric losses. Typical values for main experiments are $\lambda_1 = 1, \lambda_2 = 1$ [S2]. For ablation studies, $\lambda_1 = 0, \lambda_2 = 1$ [S2].
*   $L$: Number of semantic classes [S1].

**Edge Cases and Pitfalls:**
*   **Noisy Labels:** The loss is sensitive to noisy or partial 2D labels [S1]. Methods like Manhattan World Assumption NeRF address this by jointly optimizing scene geometry and semantics to handle inaccurate segmentations [S1].
*   **Precision:** Logarithms of zero probabilities must be handled. Ensure $\hat{p}_l(r)$ is clamped or logits are numerically stable during softmax [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_semantic_loss(ground_truth_probs, coarse_logits, fine_logits):
    """
    Computes the two-stage semantic loss L_sem as a sum over rays and classes.
    
    Args:
        ground_truth_probs: 2D array of shape (num_rays, num_classes), p_l(r).
        coarse_logits: 2D array of shape (num_rays, num_classes), Z_lc(r).
        fine_logits: 2D array of shape (num_rays, num_classes), Z_lf(r).
        
    Returns:
        scalar loss value.
    """
    num_rays = len(ground_truth_probs)
    num_classes = len(ground_truth_probs[0])
    
    def log_softmax(logits):
        # Numerically stable log-softmax: log(exp(x)/sum(exp(x))) = x - log(sum(exp(x)))
        max_val = max(logits)
        exp_vals = [math.exp(v - max_val) for v in logits]
        sum_exp = sum(exp_vals)
        log_sum_exp = math.log(sum_exp) + max_val
        return [v - log_sum_exp for v in logits]

    total_loss = 0.0
    for r in range(num_rays):
        log_p_coarse = log_softmax(coarse_logits[r])
        log_p_fine = log_softmax(fine_logits[r])
        
        for l in range(num_classes):
            p_gt = ground_truth_probs[r][l]
            total_loss += -p_gt * log_p_coarse[l]
            total_loss += -p_gt * log_p_fine[l]
            
    return total_loss
```

## Subtopics

### [Semantic Radiance Field Rendering](18400-semantic-radiance-field-rendering.md)
Semantic Radiance Field Rendering generates point-wise semantic labels for simulated LiDAR points by volume-rendering semantic logits, using weak 2D image labels as supervision. It differs from standard NeRF rendering by outputting a semantic distribution (logits) rather than just RGB color, enabling the training of semantic fields through cross-entropy loss against ground-truth or weak labels.

### Manhattan World Assumption NeRF
This variant formulates geometric constraints of floors and walls within the normal loss function, assuming three mutually orthogonal surface orientations [S1]. Regions are obtained by 2D semantic segmentation networks [S1]. It encodes the semantics of 3D points with another MLP that jointly optimizes scene geometry and semantics to address inaccurate segmentations [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** On ScanNet generalization settings, varying the ratio $\lambda_1/\lambda_2$ affects PSNR and mIoU [S2]:
    *   (1/0): 17.49 PSNR / 55.10 mIoU
    *   (0.75/0.25): 25.26 PSNR / 56.51 mIoU
    *   (0.5/0.5): 25.35 PSNR / 57.15 mIoU
    *   (0.25/0.75): 26.24 PSNR / 58.12 mIoU
    *   (0/1): 26.57 PSNR / 3.62 mIoU
*   **Strengths:** Enables semantic understanding in 3D scenes using only 2D labels. Improves geometry in textureless regions when combined with geometric priors [S1].
*   **Limitations:** Sensitive to label noise [S1]. Performance degrades if $\lambda_1$ is too high relative to $\lambda_2$ in terms of photometric fidelity, though semantic metrics improve [S2].

## Background
Semantic Loss Computation originates from the integration of semantic segmentation into Neural Radiance Fields to allow NeRFs to learn semantic attributes alongside geometry and appearance [S1]. The method leverages the differentiability of volume rendering to backpropagate gradients from 2D semantic labels to the 3D field [S1]. It is applied in methods such as S-Ray [S2] and variants incorporating Manhattan World priors [S1].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S2] Semantic Ray: Learning a Generalizable Semantic Field with Cross-Reprojection Attention, https://doi.org/10.1109/cvpr52729.2023.01668, fetched 2026-10-29

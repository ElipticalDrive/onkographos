# Temporal Sensitivity Pruning

## Overview
Temporal Sensitivity Pruning (TSP) is a sparsification method for dynamic 3D Gaussian Splatting that removes low-impact Gaussians by calculating a sensitivity score approximating the second-order sensitivity to the $L_2$ loss across all training views and timesteps [S1, unofficial]. It sets itself apart from static pruning methods by aggregating gradients over time to capture deformation effects, and from first-order energy-based pruning by using a squared-gradient approximation of the loss curvature [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\{\mathcal{G}_i\}$ and a set of training poses and timesteps $\mathcal{P}_{gt}$ [S1, unofficial].
*   **Output:** A list of Gaussians to retain based on their computed sensitivity scores [S1, unofficial].

**Data Structures:**
*   **Gaussian $\mathcal{G}_i$:** Contains parameters $\mu$ (position), $r$ (rotation), $s$ (scale), and color/opacity attributes [G]. Each Gaussian has a projected value $g_i$ in image space [S1, unofficial].
*   **Training Set $\mathcal{P}_{gt}$:** A collection of tuples $(\phi, t)$, where $\phi$ is a camera pose and $t$ is a timestep [S1, unofficial].

**Steps:**
1.  **Iterate Gaussians:** For each Gaussian $\mathcal{G}_i$ in the scene:
2.  **Initialize Score:** Set cumulative sensitivity score $\tilde{U}_{\mathcal{G}_i} = 0$.
3.  **Aggregate Gradients:** For each training view $(\phi, t) \in \mathcal{P}_{gt}$:
    a. Compute the gradient of the rendered image $I_{\mathcal{G}_t}(\phi)$ with respect to the projected Gaussian value $g_i$: $\nabla_{g_i} I_{\mathcal{G}_t}(\phi)$ [S1, unofficial].
    b. Square this gradient: $\left( \nabla_{g_i} I_{\mathcal{G}_t}(\phi) \right)^2$ [S1, unofficial].
    c. Add the squared gradient to $\tilde{U}_{\mathcal{G}_i}$ [S1, unofficial].
4.  **Evaluate Pruning:** Periodically compare $\tilde{U}_{\mathcal{G}_i}$ against a threshold during training; mark Gaussians below the threshold for removal [S1, unofficial].
5.  **Execute Pruning:** Remove marked Gaussians from the scene representation [S1, unofficial].

**Formula:**
The TSP score $\tilde{U}_{\mathcal{G}_i}$ for Gaussian $\mathcal{G}_i$ is defined as:
$$
\tilde{U}_{\mathcal{G}_i} \approx \nabla_{g_i}^2 L_2 \approx \sum_{\phi, t \in \mathcal{P}_{gt}} \left( \nabla_{g_i} I_{\mathcal{G}_t}(\phi) \right)^2
$$
Where:
*   $\tilde{U}_{\mathcal{G}_i}$ is the temporal sensitivity score [S1, unofficial].
*   $g_i$ is the value of $\mathcal{G}_i$ projected onto image space [S1, unofficial].
*   $\mathcal{P}_{gt}$ is the set of training poses and timesteps [S1, unofficial].
*   $I_{\mathcal{G}_t}(\phi)$ is the rendered image at pose $\phi$ and timestep $t$ [S1, unofficial].

**Parameters:**
*   $\mathcal{P}_{gt}$: The set of training poses and timesteps used for sensitivity aggregation [S1, unofficial].
*   Threshold: The specific threshold value for $\tilde{U}_{\mathcal{G}_i}$ to trigger pruning is not given in the sources.

**Edge Cases and Pitfalls:**
*   **Static Floaters:** TSP relies on gradients from discrete training frames, which may overlook unstable Gaussians that appear static in observed views but drift at unseen timestamps [S1, unofficial]. (This limitation is addressed by the sibling method Temporal Sensitivity Sampling) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_tsp_scores(gaussians, training_data):
    scores = {}
    for g in gaussians:
        cumulative_score = 0.0
        for pose, timestep in training_data:
            # Compute gradient of the rendered image I_{G_t}(phi) w.r.t g_i
            grad = compute_render_gradient(g, pose, timestep)
            cumulative_score += grad ** 2
        scores[g.id] = cumulative_score
    return scores

def compute_render_gradient(gaussian, pose, timestep):
    # Compute d(I_{G_t}(phi)) / d(g_i) via backpropagation through the rasterizer
    rendered_image = rasterize(gaussian, pose, timestep)
    return gradient_wrt_projected_value(rendered_image, gaussian.projected_value)

def prune_gaussians(gaussians, scores, threshold):
    kept = []
    for g in gaussians:
        if scores[g.id] >= threshold:
            kept.append(g)
    return kept
```

## Subtopics

### [Sensitivity Calculation and Pruning](11423-sensitivity-calculation-and-pruning.md)
Uses a first-order gradient of total image energy rather than a second-order L2 loss approximation. Targets elimination of splats with zero sensitivity in color parameters to remove structural redundancy.

### [Gradient-based Pruning](17720-gradient-based-pruning.md)
Uses accumulated positional gradients or alpha blending coefficients to identify Gaussians that do not reduce reconstruction error.

## Operating characteristics
*   **Time Complexity:** The method requires iterating over all Gaussians and all training views/timesteps to compute gradients, making it computationally expensive [S1, unofficial].
*   **Performance:** Integrating TSP into DeformableGS accelerates rendering by 6.78× on average while maintaining neural-field fidelity and using 10× fewer primitives [S1, unofficial].
*   **Strengths:** Reduces neural inference load and boosts rendering speed by removing low-contributing Gaussians. Captures second-order effects of deformations on dynamic scene reconstruction [S1, unofficial].
*   **Limitations:** Computationally expensive to calculate. May overlook floaters that are stable in training views but unstable in unseen timestamps [S1, unofficial].

## Background
Temporal Sensitivity Pruning was introduced in the context of Speedy Deformable 3D Gaussian Splatting (SpeeDe3DGS), which builds on DeformableGS [S1, unofficial]. It was designed to bridge the efficiency–fidelity gap in dynamic 3D Gaussian Splatting by removing redundant primitives and stabilizing temporal pruning [S1, unofficial].

## Sources
[S1] SpeeDe3DGS: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping, https://speede3dgs.github.io/, fetched 2026-10-29 (unofficial)

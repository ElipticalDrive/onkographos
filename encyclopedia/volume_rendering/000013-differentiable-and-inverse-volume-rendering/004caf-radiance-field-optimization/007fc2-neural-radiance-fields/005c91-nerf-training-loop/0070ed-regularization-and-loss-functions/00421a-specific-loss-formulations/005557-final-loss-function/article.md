# Final Loss Function

Also called: EBAD-NeRF Loss, MSE Loss, NeRF Loss Function

## Overview
The Final Loss Function serves as the primary optimization objective in standard Neural Radiance Field (NeRF) training, minimizing the discrepancy between rendered pixel colors and ground-truth observations [S1]. It establishes the baseline for differentiable volume rendering by directly penalizing color reconstruction errors [S1]. Builds on the shared differentiable rendering principles where gradients flow from the loss back through the rendered color and depth to the network parameters [G].

## How it works
**Inputs and Outputs**
*   **Input:** A batch of rays $\mathscr{R}$, where each ray $\mathbf{r}$ has an associated ground-truth color $C(\mathbf{r})$ and a rendered color $\hat{C}(\mathbf{r})$ computed via differentiable volume rendering [G].
*   **Output:** A scalar loss value $\mathscr{L}$ used to update network parameters via gradient descent [S1].

**Data Structures**
*   **Rays ($\mathscr{R}$):** A collection of ray objects or tensors containing origin $o$, direction $d$, and ground-truth color $C(\mathbf{r})$ [G].
*   **Rendered Color ($\hat{C}(\mathbf{r})$):** A vector of size 3 (RGB) computed as $\hat{C}(\mathbf{r}) = \sum_{i=1}^N w_i \mathbf{c}_i$, where $w_i$ are the rendering weights derived from density $\sigma$ and transmittance $T$ [G].

**Formulas**
The loss is defined as the sum of squared Euclidean distances between the ground-truth color and the rendered color for all rays in the batch [S1]:

$$ \mathscr{L} = \sum_{\mathbf{r} \in \mathscr{R}} \| C(\mathbf{r}) - \hat{C}(\mathbf{r}) \|^2 $$

Where:
*   $\mathscr{R}$ is the set of rays in the current training batch [S1].
*   $C(\mathbf{r})$ is the ground-truth color vector for ray $\mathbf{r}$ [S1].
*   $\hat{C}(\mathbf{r})$ is the predicted color vector for ray $\mathbf{r}$ [S1].
*   $\| \cdot \|$ denotes the $L_2$ norm (Euclidean distance) [G].

**Parameters**
*   No explicit weighting hyperparameters are defined for the standard MSE formulation in the primary source [S1].

**Pitfalls and Edge Cases**
*   **Gradient Flow:** The loss relies on the differentiability of the volume rendering process [G]. If the density $\sigma$ is poorly initialized (e.g., too high), transmittance $T$ drops rapidly, causing vanishing gradients for points behind the first opaque surface [G].
*   **Background Handling:** Standard MSE assumes the rendered color matches the ground truth [G]. If the ground truth contains an alpha channel or background color not modeled by the scene, the loss may penalize the background incorrectly unless the rendering equation explicitly includes a background term $\mathbf{c}_b$ [G].
*   **Event-Based Variants:** In event-driven variants like EBAD-NeRF, this loss is combined with an event loss [S2]. The event loss is **not** calculated for the coarse network because it lacks sufficient texture details for precise event estimation; it is applied only to the fine network [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_final_loss(rendered_colors, ground_truth_colors):
    """
    Computes the sum of squared errors between rendered and ground truth colors.
    
    Args:
        rendered_colors (list of lists or array): Shape (B, 3), where B is the batch size.
        ground_truth_colors (list of lists or array): Shape (B, 3).
        
    Returns:
        float: Scalar loss value.
    """
    loss = 0.0
    for r, g in zip(rendered_colors, ground_truth_colors):
        for val_r, val_g in zip(r, g):
            loss += (val_r - val_g) ** 2
    return loss
```

## Subtopics

### A-NeRF Optimization Objective
A-NeRF modifies the final loss to jointly optimize camera poses $\theta_k$ and model parameters $\phi$ for articulated human bodies [S3, unofficial]. It replaces the standard color-only loss with a composite objective $L_{SV}(\theta, \phi)$ that balances data fidelity, pose regularization, and temporal smoothness [S3, unofficial].

**Formula:**
$$ L_{SV}(\theta, \phi) = \sum_k \| C_\phi(\theta_k) - I_k \|_1 + \lambda_\theta \sum_k d(\theta_k - \hat{\theta}_k) + \lambda_t \sum_k \left\| \frac{\partial^2 \theta_k}{\partial t^2} \right\|_2^2 $$

**Components:**
1.  **Data Term:** $\sum_k \| C_\phi(\theta_k) - I_k \|_1$ uses the $L_1$ distance between rendered image $C_\phi(\theta_k)$ and input image $I_k$ [S3, unofficial].
2.  **Pose Regularizer:** $\lambda_\theta \sum_k d(\theta_k - \hat{\theta}_k)$ encourages poses to stay close to an initial estimate $\hat{\theta}_k$ from an off-the-shelf predictor [S3, unofficial]. The distance function is $d(x) = \min(\|x\|_2 - \epsilon, 0)$ with tolerance $\epsilon = 0.01$ [S3, unofficial].
3.  **Smoothness Prior:** $\lambda_t \sum_k \| \frac{\partial^2 \theta_k}{\partial t^2} \|_2^2$ penalizes acceleration between consecutive frames to ensure temporal smoothness [S3, unofficial].

**Parameters:**
*   $\lambda_\theta$: Balances the pose regularizer term [S3, unofficial].
*   $\lambda_t$: Balances the smoothness prior term [S3, unofficial].
*   $\epsilon = 0.01$: Tolerance threshold for the pose regularizer [S3, unofficial].

### EBAD-NeRF Loss
EBAD-NeRF extends the final loss with an event-driven blur loss to handle motion blur in dynamic scenes [S2]. The total loss is defined as:

$$ L_{blur} = \lambda L_{event} + L_{blur}^f + L_{blur}^c $$

**Details:**
*   $\lambda = 0.005$: Weight parameter for the event loss [S2].
*   $L_{event}$: Event loss, calculated **only** for the fine network, not the coarse network, because the coarse network cannot render enough texture details for precise event estimation [S2].
*   $L_{blur}^f, L_{blur}^c$: Blur losses applied to fine and coarse networks respectively [S2].
*   Threshold $\Theta = 0.3$: Used for event generation, a typical value in event-based vision [S2].

## Operating characteristics
Not given in the sources.

## Background
The Mean Squared Error (MSE) loss serves as the primary optimization objective for color reconstruction in NeRF training [S1]. Variants like EBAD-NeRF [S2] and A-NeRF [S3, unofficial] extend this formulation to address specific challenges such as motion blur and articulated human modeling, respectively.

## Sources
[S1] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
[S2] Deblurring Neural Radiance Fields with Event-driven Bundle Adjustment, https://doi.org/10.1145/3664647.3680569, fetched 2026-10-27
[S3] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)

# Final Loss Function

Also called: EBAD-NeRF Loss, MSE Loss, NeRF Loss Function

## Overview
The Final Loss Function computes the sum of squared Euclidean distances between rendered pixel colors and ground-truth observations for optimization [S1]. It operates within the differentiable volume rendering framework where gradients flow from the loss back through the rendered color and depth to the network parameters [Parent](8586-regularization-and-loss-functions.md).

## How it works
**Inputs and Outputs**
*   **Input:** A batch of rays $\mathscr{R}$ [S1].
*   **Input:** Ground-truth color $C(\mathbf{r})$ for each ray $\mathbf{r} \in \mathscr{R}$ [S1].
*   **Input:** Rendered color $\hat{C}(\mathbf{r})$ computed via differentiable volume rendering [Parent](8586-regularization-and-loss-functions.md).
*   **Output:** Scalar loss value $\mathscr{L}$ for gradient backpropagation [S1].

**Data Structures**
*   $\mathscr{R}$: Set of rays in the current training batch [S1].
*   $C(\mathbf{r})$: Ground-truth RGB color vector for ray $\mathbf{r}$ [S1].
*   $\hat{C}(\mathbf{r})$: Predicted RGB color vector for ray $\mathbf{r}$ [S1].

**Formula**
The loss is defined as the sum of squared Euclidean distances between the predicted and ground-truth colors for all rays in the batch [S1]:

$$
\mathscr{L} = \sum_{\mathbf{r} \in \mathscr{R}} \| C(\mathbf{r}) - \hat{C}(\mathbf{r}) \|^2
$$

Where:
*   $\| \cdot \|$ denotes the $L_2$ norm [S1].
*   The summation iterates over all rays $\mathbf{r}$ in the batch $\mathscr{R}$ [S1].

**Parameters**
*   Not given in the sources.

**Pitfalls**
*   **Event Loss Application:** In variants incorporating event data (e.g., EBAD-NeRF), the event loss component is not calculated for the coarse network because it cannot render enough texture details for precise event estimation [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_final_loss(ground_truth_colors, rendered_colors):
    """
    Computes the sum of squared L2 distances between rendered and ground truth colors.
    
    Args:
        ground_truth_colors: Array of shape (N, 3) containing ground truth RGB values.
        rendered_colors: Array of shape (N, 3) containing predicted RGB values.
        
    Returns:
        Scalar loss value.
    """
    # Calculate element-wise squared difference and sum over all channels and rays
    loss = sum((gt - pred) ** 2 for gt, pred in zip(ground_truth_colors, rendered_colors))
    return loss
```

## Subtopics

### A-NeRF Optimization Objective
A-NeRF modifies the standard objective to handle articulated human models by optimizing poses $\theta_k$ and model parameters $\phi$ simultaneously using stochastic gradient descent [S3, unofficial]. It replaces the simple MSE with a composite objective $L_{SV}(\theta, \phi)$ that balances data fidelity, pose regularization, and smoothness [S3, unofficial].

**Formula**
$$
L_{SV}(\theta, \phi) = \sum_k \| C_\phi(\theta_k) - I_k \|_1 + \lambda_\theta \sum_k d(\theta_k - \hat{\theta}_k) + \lambda_t \sum_k \left\| \frac{\partial^2 \theta_k}{\partial t^2} \right\|_2^2
$$

Where:
*   The first term is the data term using $L_1$ distance between rendered image $C_\phi(\theta_k)$ and input image $I_k$ [S3, unofficial].
*   The second term is the pose regularizer, where $d(x) = \min(\|x\|_2 - \epsilon, 0)$ tolerates small shifts up to $\epsilon = 0.01$ from an initial pose estimate $\hat{\theta}_k$ [S3, unofficial].
*   The third term is a smoothness prior penalizing the acceleration $\frac{\partial^2 \theta_k}{\partial t^2}$ between consecutive frames [S3, unofficial].

**Parameters**
*   $\lambda_\theta$: Hyperparameter balancing the pose regularizer term [S3, unofficial].
*   $\lambda_t$: Hyperparameter balancing the smoothness prior term [S3, unofficial].
*   $\epsilon = 0.01$: Tolerance threshold for the pose regularizer distance function [S3, unofficial].

### EBAD-NeRF Loss
EBAD-NeRF extends the final loss with an event-driven blur loss to handle motion blur in event-based vision scenarios [S2].

**Formula**
$$
\mathcal{L}_{blur} = \lambda \mathcal{L}_{event} + \mathcal{L}_{blur}^f + \mathcal{L}_{blur}^c
$$

Where:
*   $\lambda$ is the weight parameter for the event loss [S2].
*   $\mathcal{L}_{blur}^f$ and $\mathcal{L}_{blur}^c$ are blur losses calculated for the fine and coarse networks, respectively [S2].

**Parameters**
*   $\lambda = 0.005$: Typical value for the event loss weight [S2].

**Pitfalls**
*   Event loss $\mathcal{L}_{event}$ is only calculated for the fine network, as the coarse network cannot render sufficient texture details for precise event estimation [S2].

## Operating characteristics

## Background

## Sources
[S1] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
[S2] Deblurring Neural Radiance Fields with Event-driven Bundle Adjustment, https://doi.org/10.1145/3664647.3680569, fetched 2026-10-27
[S3] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)

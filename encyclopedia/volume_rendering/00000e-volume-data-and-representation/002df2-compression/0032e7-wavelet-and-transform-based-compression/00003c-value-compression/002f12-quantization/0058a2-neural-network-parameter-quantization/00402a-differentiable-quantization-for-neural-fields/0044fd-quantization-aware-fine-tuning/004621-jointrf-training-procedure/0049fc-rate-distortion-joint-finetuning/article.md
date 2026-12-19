# Rate-Distortion Joint Finetuning

Also called: Joint Rate-Distortion Optimization for NeRF Compression, RD Joint Finetuning

## Overview
Rate-Distortion Joint Finetuning is a training approach that treats compression and 3D-scene representation as a single optimization problem, training the NeRF model for bitrate and distortion simultaneously [S1]. Unlike methods that treat compression and representation as independent optimization problems, this method integrates distortion loss and rate loss (estimated by an implicit entropy model) to optimize the NeRF representation for optimal rate-distortion performance [S1, S2]. It eliminates temporal redundancy and guides representation optimization by using a Lagrangian multiplier to balance the trade-off between bitrate and rendering quality [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-trained NeRF model (specifically grid-based representations like TensoRF-VM or feature planes), a set of training images, and a reference graph $G$ for predictive coding [S1].
*   **Outputs:** A quantized and compressed NeRF representation optimized for a specific rate-distortion trade-off [S1, S2].

**Data Structures:**
*   **Feature Grid:** A 3D grid of feature voxels $v$ [S1]. In the context of the two-step procedure, this includes a coarse feature grid reconstructed after quantization [S1].
*   **Reference Graph $G$:** A graph defining spatial dependencies between voxels for predictive coding [S1]. The edges $(v_i, v_j) \in G$ represent the prediction relationships, where $v_j$ is the reference for $v_i$ [S1].
*   **Critical Voxels Set $C$:** A subset of voxels identified as critical for rendering quality, used in the two-step finetuning procedure [S1].

**Numbered Steps:**

1.  **Quantization with Noise Injection:** During training, the feature vector $x$ is quantized using a uniform quantizer [S1]. To enable backpropagation through the non-differentiable quantization operation, the zero-gradient quantization error is substituted with uniform noise [S1]. The quantized feature $\tilde{x}$ is computed as:
    $$ \tilde{x} = \hat{x} + U\left(-\frac{1}{2Q_{step}}, \frac{1}{2Q_{step}}\right) $$
    where $\hat{x}$ is the quantized feature, $Q_{step}$ is the quantization step, and $U$ denotes the uniform distribution [S1].

2.  **Rate Estimation (Entropy Modeling):** The bitrate $R$ is estimated using an implicit entropy model based on the distribution of prediction residuals [S1]. The residuals $y$ are assumed to follow an exponential distribution $\text{EXP}(\epsilon)$ [S1]. The theoretical bitrate is:
    $$ R = E_{y \sim \text{EXP}(\epsilon)} [-\log(p(y))] = \kappa E(|y|) + \beta $$
    where $\kappa$ and $\beta$ are constant terms [S1]. Assuming the quantization error conforms to a uniform distribution, the expected absolute residual $E|y|$ is approximated by the expected absolute difference between the noisy quantized features and their references, normalized by the quantization step:
    $$ E|y| = E|\hat{x} - \hat{x}_{ref}| \approx E|\tilde{x} - \tilde{x}_{ref}| = \frac{E|x - x_{ref}|}{Q_{step}} $$
    Since constant terms in the loss function do not contribute to gradient updates and $1/Q_{step}$ can be absorbed into the hyperparameter $\lambda$, the practical rate loss term used for training is the Sum of Absolute Differences (SAD) over the reference graph $G$ [S1]:
    $$ R = \frac{1}{|G|} \sum_{(v_i, v_j) \in G} \|v_i - v_j\|_1 $$
    where $|G|$ is the number of edges in the reference graph $G$, and $v$ denotes the feature voxel [S1]. For critical voxels in the two-step procedure, the rate is modeled as:
    $$ R = \frac{1}{|C|} \sum_{v_i \in C} \|v_i - \hat{v}_i\|_1 $$
    where $C$ is the set of critical voxels and $\hat{v}_i$ is the feature voxel in the coarse grid [S1].

3.  **Loss Calculation:** The total loss function combines the distortion loss $D$ (from the original NeRF training method) and the estimated bitrate $R$, weighted by the Lagrangian multiplier $\lambda$ [S1]:
    $$ \text{Loss} = \lambda \times R + D $$
    where $D$ is the distortion loss (e.g., MSE between rendered and ground truth images) [S1, S2].

4.  **Optimization:** The model parameters are updated by minimizing the total loss [S2]. This joint optimization ensures that the representation adapts to the compression constraints, eliminating temporal redundancy and optimizing the rate-distortion performance [S2].

**Parameters:**
*   $\lambda$: Lagrangian multiplier balancing bitrate and distortion. Typical values are not explicitly given in the sources, but it is adjusted to obtain optimal RD curves [S1].
*   $Q_{step}$: Quantization step size for uniform scalar quantization. Values such as 0.5 are used in experiments [S1].
*   $\kappa, \beta$: Constant terms in the entropy model for exponential distribution [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def rate_distortion_joint_finetuning(nerf_model, training_data, reference_graph_G, lambda_param, q_step, learning_rate):
    """
    Performs rate-distortion joint finetuning for a NeRF model.
    
    Args:
        nerf_model: The NeRF model to be finetuned.
        training_data: Iterator yielding batches of training images and camera poses.
        reference_graph_G: Graph defining voxel reference relationships.
        lambda_param: Lagrangian multiplier for rate-distortion trade-off.
        q_step: Quantization step size.
        learning_rate: Step size for gradient descent.
        
    Returns:
        Finetuned NeRF model.
    """
    params = nerf_model.parameters()
    
    for batch in training_data:
        images, poses = batch
        
        # Forward pass to get feature voxels
        feature_voxels = nerf_model.get_feature_voxels(poses)
        
        # Step 1: Quantization with noise injection
        quantized_voxels = quantize_uniform(feature_voxels, q_step)
        noise = [random.uniform(-0.5 / q_step, 0.5 / q_step) for _ in quantized_voxels]
        noisy_quantized_voxels = [q + n for q, n in zip(quantized_voxels, noise)]
        
        # Step 2: Rate Estimation
        rate_loss = 0.0
        edge_count = 0
        for (v_i, v_j) in reference_graph_G.edges():
            diff = abs(noisy_quantized_voxels[v_i] - noisy_quantized_voxels[v_j])
            rate_loss += diff
            edge_count += 1
        rate_loss = rate_loss / edge_count
        
        # Step 3: Distortion Loss
        rendered_images = nerf_model.render(noisy_quantized_voxels, poses)
        distortion_loss = sum((r - t) ** 2 for r, t in zip(rendered_images, images)) / len(images)
        
        # Step 4: Total Loss
        total_loss = lambda_param * rate_loss + distortion_loss
        
        # Backpropagation and optimization
        grads = compute_gradients(nerf_model, total_loss)
        for p, g in zip(params, grads):
            p -= learning_rate * g
            
    return nerf_model

def quantize_uniform(x, q_step):
    """Uniform scalar quantization."""
    return [round(val / q_step) * q_step for val in x]

def compute_gradients(model, loss):
    """Standard automatic differentiation or manual gradient computation."""
    return [0.0 for _ in model.parameters()] # Placeholder for standard backprop
```

**Edge Cases and Pitfalls:**
*   **Gradient Vanishing:** Standard quantization has zero gradients almost everywhere [S1]. Using uniform noise substitution is critical for backpropagation [S1].
*   **Large Quantization Steps:** Large $Q_{step}$ values can lead to unacceptable performance loss [S1]. This is addressed by the two-step finetuning procedure, which performs precise quantization only for critical voxels [S1].
*   **Reference Selection:** The method uses preceding voxels as references [S1]. While more refined predictive coding might use interpolation, complete voxels are used for training convenience [S1].

## Subtopics

### Two-step Finetuning Procedure
A procedure to handle large quantization steps by performing precise quantization only for critical voxels, combining hierarchical quantization with finetuning to maximize bit saving without excessive rendering degradation [S1]. It addresses the issue that while noise compensation helps during training, large quantization steps still cause significant performance loss [S1].
*   **Definition:** A post-finetuning stage where a coarse feature grid is reconstructed after quantization and dequantization [S1]. All non-critical voxels in the feature grid are frozen, and only the remaining parameters (critical voxels) are finetuned [S1]. The non-pruned volume density and RGB networks are included to compensate for quantization loss [S1].
*   **Rate Formula:** The rate for critical voxels is modeled as:
    $$ R = \frac{1}{|C|} \sum_{v_i \in C} \|v_i - \hat{v}_i\|_1 $$
    where $C$ is the set of all critical voxels, and $\hat{v}_i$ denotes the feature voxel in the coarse grid [S1].
*   **When to Choose:** Use this variant when large quantization steps are necessary for high compression ratios, but standard joint finetuning leads to unacceptable rendering quality [S1].

### Rate-Distortion Optimization for NeRF Compression
A training framework that integrates distortion loss and rate loss (estimated by the implicit entropy model) to optimize the NeRF representation for optimal rate-distortion performance, eliminating temporal redundancy and guiding representation optimization [S2].
*   **Definition:** This approach extends the joint finetuning concept to dynamic scenes or volumetric video, using a spatial-temporal implicit entropy model to estimate the bitrate of the explicit representation $R_t$ during training, as entropy coding is non-differentiable [S2]. It leverages rate-distortion functions to optimize the representation of the radiance field, achieving optimal rate-distortion performance [S2].
*   **When to Choose:** Use this variant for dynamic scenes or volumetric video where temporal redundancy needs to be eliminated and rate-distortion optimization is required across time [S2].

## Operating characteristics
*   **Time Complexity:** The method requires additional computation during training to estimate the rate loss (SAD calculation over the reference graph) and to handle the noise injection [S1]. The complexity is proportional to the number of voxels and edges in the reference graph [S1].
*   **Memory Complexity:** The memory footprint is determined by the NeRF model size and the reference graph [S1]. The two-step procedure may require storing a coarse feature grid and identifying critical voxels [S1].
*   **Measured Performance:** The method achieves optimal rate-distortion curves by adjusting the trade-off factor $\lambda$ [S1]. It outperforms methods that treat compression and representation as independent problems [S1].
*   **Strengths:** Simultaneous optimization of bitrate and distortion leads to better compression performance [S1, S2]. The use of an implicit entropy model allows for differentiable rate estimation [S1, S2].
*   **Limitations:** Large quantization steps can still cause performance loss without the two-step procedure [S1]. The method relies on the assumption that quantization error follows a uniform distribution and residuals follow an exponential distribution [S1].
*   **When to Use:** When high compression ratios are needed for NeRF models, and the trade-off between bitrate and rendering quality needs to be explicitly controlled [S1, S2].
*   **When Not to Use:** When real-time training is not feasible due to the additional computational overhead of rate estimation [S1].

## Background
The method originates from the need to improve compression performance for NeRF-based 3D scenes, particularly for real-world applications like VR/AR where storage and transmission costs are critical [S1]. Previous techniques treated compression and 3D-scene representation as two independent optimization problems, which reduced compression performance and limited effectiveness across a wider bitrate range [S1]. The joint finetuning approach was proposed to address this by training the NeRF model for bitrate and distortion simultaneously [S1]. The concept of rate-distortion optimization in neural networks has been explored in image and video compression, inspiring this work for 3D content [S2]. The two-step finetuning procedure was introduced to handle the limitations of large quantization steps [S1].

## Sources
[S1] SPC-NeRF: Spatial Predictive Compression for Voxel-Based Radiance Field, https://doi.org/10.1145/3795528, fetched 2026-10-26
[S2] Rate-aware Compression for NeRF-based Volumetric Video, https://doi.org/10.1145/3664647.3680970, fetched 2026-10-27

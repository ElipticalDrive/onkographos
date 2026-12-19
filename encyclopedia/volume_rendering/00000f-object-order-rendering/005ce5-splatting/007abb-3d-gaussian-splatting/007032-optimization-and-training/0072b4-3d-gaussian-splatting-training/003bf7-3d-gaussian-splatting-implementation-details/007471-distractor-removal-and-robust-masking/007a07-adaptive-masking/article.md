# Adaptive Masking

Also called: Gradient thresholding, Learnable mask

## Overview
Adaptive masking reduces the parameter count of 3D Gaussian Splatting (3DGS) representations by selectively disabling attributes for splats that do not require high-fidelity representation [S1]. It addresses redundancy in Gaussian attributes, such as high-order spherical harmonic (SH) coefficients or static attributes in dynamic scenes, to enhance representation compactness [S1]. It sets itself apart from sibling methods like [SpotLessSplats (SLS)](18423-spotlesssplats-sls.md) by operating directly on the Gaussian attribute optimization loop rather than relying on external semantic features or photometric residuals to identify distractors [S1].

## How it works
Adaptive masking identifies which Gaussian attributes are necessary for reconstruction and suppresses those that are not [S1]. The method is implemented via two primary strategies: a point-wise learnable mask and gradient-based adaptive masking [S1].

### Inputs and Outputs
*   **Inputs:** 3D Gaussian attributes $A_{i, attr}$ for each Gaussian $i$ and attribute type $attr$ (e.g., SH coefficients, opacity, scale); target mask ratio $\rho_{target}$; gradient threshold $\tau$ [S1].
*   **Outputs:** Compressed Gaussian representation with reduced active parameters; continuous or binary mask values $m_{i, attr}$ [S1].

### Data Structures
*   **Learnable Mask:** A tensor $M \in [0, 1]^{N \times K}$, where $N$ is the number of Gaussians and $K$ is the number of attributes per Gaussian [S1]. Each element $m_{i, attr}$ is a learnable parameter [S1].
*   **Gradient Thresholding:** No additional storage structure; relies on the gradient tensor $\nabla_{attr}$ computed during backpropagation [S1].

### Steps

#### 1. Point-wise Learnable Mask
This strategy introduces a continuous mask for each attribute, optimized during training and binarized at inference [S1].

1.  **Initialization:** Initialize the mask $m_{i, attr}$ for each Gaussian $i$ and attribute $attr$ with continuous values in the range $[0, 1]$ [S1].
2.  **Attribute Modification:** During rendering, modify the attribute $A_{i, attr}$ using the mask:
    $$ A'_{i, attr} = A_{i, attr} \times m_{i, attr} $$
    This effectively scales the contribution of the attribute based on the mask value [S1].
3.  **Loss Computation:** Compute the standard rendering loss $L_{render}$ between the rendered image and the ground truth [S1]. Additionally, compute two regularization losses:
    *   **Sparsity Loss ($L_{sparse}$):** Encourages the mask values to be close to 0 or 1, promoting binary behavior [S1].
    *   **KL Loss ($L_{KL}$):** Aligns the proportion of active points with a target mask ratio $\rho_{target}$ [S1].
4.  **Optimization:** Update the Gaussian attributes $A$ and the mask parameters $M$ jointly using gradient descent, minimizing the total loss:
    $$ L_{total} = L_{render} + \lambda_{sparse} L_{sparse} + \lambda_{KL} L_{KL} $$
    where $\lambda_{sparse}$ and $\lambda_{KL}$ are weighting hyperparameters [S1].
5.  **Inference:** At test time, binarize the mask $M$ using a threshold (e.g., 0.5) to obtain a binary mask $M_{binary}$, and set $A'_{i, attr} = A_{i, attr}$ if $m_{i, attr} > 0.5$, else $0$ [S1].

#### 2. Gradient-based Adaptive Masking
This strategy derives the mask from the gradients during backpropagation, identifying points that require specific attribute values [S1].

1.  **Initialization:** Initialize the attributes to be masked (e.g., high-order SH coefficients) with zeros [S1].
2.  **Forward Pass:** Render the image using the current Gaussian attributes [S1].
3.  **Backward Pass:** Compute the gradients $\nabla_{attr}$ of the loss with respect to the attributes $A_{attr}$ [S1].
4.  **Gradient Thresholding:** Apply a hard threshold to the gradients:
    $$ \nabla'_{attr} = \begin{cases} \nabla_{attr} & \text{if } |\nabla_{attr}| > \tau \\ 0 & \text{otherwise} \end{cases} $$
    where $\tau$ is a predefined gradient threshold [S1].
5.  **Update:** Update the attributes using the modified gradients $\nabla'_{attr}$ [S1]. Attributes with gradients below $\tau$ are not updated, effectively keeping them at their initialized zero value or suppressing their evolution [S1].

### Parameters
*   **Target Mask Ratio ($\rho_{target}$):** Controls the proportion of active points [S1]. It is a key hyperparameter that adapts based on content [S1].
*   **Gradient Threshold ($\tau$):** The threshold for gradient magnitude [S1]. Requires careful selection to effectively identify points needing attribute values without removing too much information [S1].
*   **Loss Weights ($\lambda_{sparse}, \lambda_{KL}$):** Weights for the sparsity and KL losses in the learnable mask strategy [S1].

### Edge Cases and Pitfalls
*   **Gradient Threshold Selection:** In gradient-based masking, an inappropriate $\tau$ can lead to suboptimal results by either retaining too much noise or removing essential information [S1].
*   **Hard Decisions:** Gradient thresholding makes hard decisions during training, which can lead to suboptimal convergence compared to the continuous optimization of the learnable mask [S1].
*   **Mask Ratio Saturation:** When the mask ratio is reached, no further splats are included, which often leads to suboptimal results [S1].

## Subtopics

### Point-wise Learnable Mask
A strategy to reduce parameters by training a learnable, point-wise mask for each attribute, which is multiplied with the attribute during rendering and converted to binary at test time [S1]. It offers superior rate-distortion outcomes due to continuous optimization and content-adaptive flexibility [S1].

### Gradient-based Adaptive Masking
A strategy to derive an adaptive mask based on gradients during backpropagation, identifying points that require specific attribute values [S1]. It is simpler to implement but makes hard decisions, often leading to suboptimal results compared to the learnable mask [S1].

## Operating characteristics
*   **Time Complexity:** The learnable mask strategy adds overhead due to the optimization of additional mask parameters and the computation of KL loss [S1]. Gradient-based masking adds minimal overhead, primarily the thresholding operation [S1].
*   **Memory Complexity:** Reduces the number of active parameters, leading to lower memory usage during inference and storage [S1].
*   **Performance:** Experiments demonstrate that the learnable mask slightly outperforms gradient thresholding in terms of PSNR, SSIM, and LPIPS on datasets like Tanks&Temples [S1]. The method reduces the number of points and memory usage significantly (e.g., from 1M points/14MB to 0.7M points/7MB in some configurations) while maintaining reconstruction quality [S1].
*   **Strengths:** Content-adaptive flexibility, significant compression, improved representation compactness [S1].
*   **Limitations:** Requires careful tuning of hyperparameters (mask ratio, threshold); gradient thresholding may lead to suboptimal results [S1].

## Background
Adaptive masking was introduced as part of the GSCodec Studio framework for Gaussian Splatting compression [S1]. It addresses the redundancy in Gaussian attributes, particularly high-order SH coefficients and static attributes in dynamic scenes, to enhance representation compactness [S1]. The method is compared against other compression techniques such as pruning, quantization, and entropy coding [S1].

## Sources
[S1] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29

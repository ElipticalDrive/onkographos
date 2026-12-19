# LiveScene Loss Function

Also called: LiveScene Loss

## Overview
The LiveScene Loss Function is a composite objective used to train interactive radiance fields that support dynamic scene deformation and language-guided control [S1, unofficial]. It builds on [Specific Loss Formulations](10636-specific-loss-formulations.md) by extending the standard differentiable volume rendering framework with terms that enforce separation between interactive object features, align predicted language embeddings with ground truth, and smooth the deformable field [S1, unofficial]. It is distinguished from static NeRF losses by its explicit handling of multi-object repulsion and language embedding alignment, and from other dynamic methods by its constant parameter count regardless of the number of interactive objects [S1, unofficial].

## How it works
The total loss $\mathcal{L}_{total}$ is a weighted sum of five components: rendering loss ($\mathcal{L}_{MSE}$), focal loss ($\mathcal{L}_{focus}$), repulsion loss ($\mathcal{L}_{repuls}$), interaction variable MSE ($\mathcal{L}_{var}$), language embedding loss ($\mathcal{L}_{lang}$), and smoothness loss ($\mathcal{L}_{smooth}$) [S1, unofficial]:

$$ \mathcal{L}_{total} = \mathcal{L}_{MSE} + \lambda_1 \mathcal{L}_{focus} + \lambda_2 \mathcal{L}_{repuls} + \lambda_3 \mathcal{L}_{var} + \lambda_4 \mathcal{L}_{lang} + \lambda_5 \mathcal{L}_{smooth} $$

### Inputs and Outputs
**Inputs:**
*   Rendered color $\hat{\mathbf{C}}_i$ and depth $\hat{D}_i$ for pixel $i$ [S1, unofficial].
*   Ground truth color $\mathbf{C}_i$ and depth $D_i$ for pixel $i$ [S1, unofficial].
*   Ground truth interactive mask $M_i \in \{0, 1\}$ for pixel $i$ [S1, unofficial].
*   Predicted interaction probability $\hat{P}_i$ for pixel $i$ [S1, unofficial].
*   Last-layer features $F_i, F_j$ from the interaction probability decoder for ray pairs $(i, j)$ [S1, unofficial].
*   Interaction variables $\kappa_i$ and ground truth $\tilde{\kappa}_i$ [S1, unofficial].
*   Predicted language embedding $\phi(p)$ and ground truth language embedding $\tilde{\phi}(p)$ at point $p$ [S1, unofficial].
*   Feature plane values $p_{l,i,k}$ for smoothing [S1, unofficial].

**Outputs:**
*   Scalar loss value $\mathcal{L}_{total}$ and its gradients for backpropagation [S1, unofficial].

### Data Structures
*   **Feature Planes:** Multi-scale feature planes with resolutions $512 \times 256 \times 128$ and feature dimension 32 [S1, unofficial].
*   **Learnable Variables:** For the InterReal dataset, a plane with resolution typically half the frame number and feature dimension 4 [S1, unofficial].
*   **Masks:** Binary ground truth masks $M$ indicating interactive regions [S1, unofficial].

### Parameters
*   $\lambda_1 = 10^{-3}$ (focus weight) [S1, unofficial]
*   $\lambda_2 = 10^{-2}$ (repulsion weight) [S1, unofficial]
*   $\lambda_3 = 10^{-3}$ (variable weight) [S1, unofficial]
*   $\lambda_4 = 1.0$ (language weight) [S1, unofficial]
*   $\lambda_5 = 10^{-3}$ (smoothness weight) [S1, unofficial]
*   $\alpha = 0.5$ (focal loss balancing factor) [S1, unofficial]
*   $\gamma = 1.5$ (focal loss focusing parameter) [S1, unofficial]
*   $\delta = 1.0$ (Huber loss threshold for language loss) [S1, unofficial]
*   $K$ (repulsion loss constant hyperparameter, value not specified) [S1, unofficial]

### Numbered Steps

1.  **Compute Rendering Loss ($\mathcal{L}_{MSE}$):**
    Calculate the mean squared error between rendered and ground truth color and depth across $N$ pixels:
    $$ \mathcal{L}_{MSE} = \frac{1}{N} \sum_{i=1}^N \left( \|\mathbf{C}_i - \hat{\mathbf{C}}_i\|^2 + (D_i - \hat{D}_i)^2 \right) $$
    where $\mathbf{C}_i, \hat{\mathbf{C}}_i$ are RGB values and $D_i, \hat{D}_i$ are depths [S1, unofficial].

2.  **Compute Focal Loss ($\mathcal{L}_{focus}$):**
    Apply focal loss to the interaction probability map to handle background predominance:
    $$ \mathcal{L}_{focus} = -\frac{1}{N} \sum_{i=1}^N M_i \cdot \alpha \cdot (1 - \hat{P}_i)^\gamma \cdot \log(\hat{P}_i) $$
    where $M_i$ is the ground truth mask, $\hat{P}_i$ is the predicted probability, $\alpha=0.5$, and $\gamma=1.5$ [S1, unofficial].

3.  **Compute Repulsion Loss ($\mathcal{L}_{repuls}$):**
    Randomly select pairs of rays $(i, j)$ and compute:
    $$ \mathcal{L}_{repuls} = \text{ELU}(K - \|(M_i \odot M_j)(F_i - F_j)\|) $$
    where $M_i, M_j$ are ground truth masks, $F_i, F_j$ are last-layer features, $\odot$ denotes element-wise multiplication, and ELU is the Exponential Linear Unit activation function [S1, unofficial]. Note: The source formula uses $\|(M_i \odot M_j)(F_i - F_j)\|$, implying the norm is taken after masking the feature difference [S1, unofficial].

4.  **Compute Interaction Variable MSE ($\mathcal{L}_{var}$):**
    Calculate the mean squared error between predicted and ground truth interaction variables:
    $$ \mathcal{L}_{var} = \frac{1}{N} \sum_{i=1}^N \|\kappa_i - \tilde{\kappa}_i\|^2 $$
    where $\kappa_i$ is the predicted variable and $\tilde{\kappa}_i$ is the ground truth [S1, unofficial].

5.  **Compute Language Embedding Loss ($\mathcal{L}_{lang}$):**
    Apply Huber loss between predicted $\phi(p)$ and ground truth $\tilde{\phi}(p)$ embeddings:
    $$ \mathcal{L}_{lang}(\phi(p), \tilde{\phi}(p)) = \begin{cases} \frac{1}{2}(\phi(p) - \tilde{\phi}(p))^2 & \text{if } |\phi(p) - \tilde{\phi}(p)| \le \delta \\ \delta(|\phi(p) - \tilde{\phi}(p)| - \frac{1}{2}\delta) & \text{otherwise} \end{cases} $$
    where $\delta = 1.0$ [S1, unofficial].

6.  **Compute Smoothness Loss ($\mathcal{L}_{smooth}$):**
    Apply a 1D Laplacian filter to the feature planes to reduce noise:
    $$ \mathcal{L}_{smooth}(p) = \frac{1}{2|L|n} \sum_{l} \sum_{i,k} (p_{l,i,k-1} + p_{l,i,k+1} - 2p_{l,i,k})^2 $$
    where $l$ indexes the feature planes, $i,k$ are indices on the plane resolution $n$, and $|L|$ is the number of planes [S1, unofficial].

7.  **Aggregate Loss:**
    Combine all terms using the specified weights $\lambda_1$ to $\lambda_5$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def livescene_loss(rendered_color, rendered_depth, gt_color, gt_depth, 
                   gt_mask, pred_prob, features, pred_var, gt_var, 
                   pred_lang, gt_lang, feature_planes, lambda1, lambda2, 
                   lambda3, lambda4, lambda5, K, alpha, gamma, delta):
    """
    Compute the total LiveScene loss.
    
    Args:
        rendered_color: List of RGB vectors (N, 3)
        rendered_depth: List of floats (N,)
        gt_color: List of RGB vectors (N, 3)
        gt_depth: List of floats (N,)
        gt_mask: List of binary masks (N,)
        pred_prob: List of probabilities (N,)
        features: List of feature vectors (N, D)
        pred_var: List of variable vectors (N, V)
        gt_var: List of variable vectors (N, V)
        pred_lang: List of language embeddings (N, L)
        gt_lang: List of language embeddings (N, L)
        feature_planes: List of planes (|L|, n, n, F)
        lambda1..lambda5: Loss weights
        K: Repulsion constant
        alpha, gamma: Focal loss parameters
        delta: Huber loss threshold
        
    Returns:
        total_loss: Scalar float
    """
    N = len(rendered_color)
    
    # 1. Rendering Loss (MSE)
    color_mse = sum((c - gc)**2 for c, gc in zip(rendered_color, gt_color)) / N
    depth_mse = sum((d - gd)**2 for d, gd in zip(rendered_depth, gt_depth)) / N
    loss_mse = color_mse + depth_mse
    
    # 2. Focal Loss
    # Masked focal loss for interactive regions. Add small epsilon for numerical stability [G].
    focal_term = [-gt_mask[i] * alpha * ((1 - pred_prob[i]) ** gamma) * math.log(pred_prob[i] + 1e-8) for i in range(N)]
    loss_focus = sum(focal_term) / N
    
    # 3. Repulsion Loss
    # Randomly select ray pairs (i, j). Here we pair adjacent rays for demonstration.
    indices_i = list(range(0, N, 2))
    indices_j = list(range(1, N, 2))
    
    F_i = [features[i] for i in indices_i]
    F_j = [features[j] for j in indices_j]
    M_i = [gt_mask[i] for i in indices_i]
    M_j = [gt_mask[j] for j in indices_j]
    
    # Element-wise multiplication of masks and feature difference
    masked_diff = [(M_i[k] * M_j[k]) * (F_i[k] - F_j[k]) for k in range(len(indices_i))]
    norm_diff = [math.sqrt(sum(x**2 for x in diff)) for diff in masked_diff]
    repulsion_input = [K - n for n in norm_diff]
    # ELU activation: max(0, x) + min(0, exp(x) - 1)
    elu_repulsion = [max(0, x) + min(0, math.exp(x) - 1) for x in repulsion_input]
    loss_repuls = sum(elu_repulsion) / len(elu_repulsion)
    
    # 4. Interaction Variable MSE
    loss_var = sum(sum((pv - gv)**2 for pv, gv in zip(pv_row, gv_row)) for pv_row, gv_row in zip(pred_var, gt_var)) / N
    
    # 5. Language Embedding Loss (Huber)
    lang_diff = [p - g for p, g in zip(pred_lang, gt_lang)]
    abs_diff = [abs(d) for d in lang_diff]
    huber_loss = []
    for d, a in zip(lang_diff, abs_diff):
        if a <= delta:
            huber_loss.append(0.5 * d**2)
        else:
            huber_loss.append(delta * (a - 0.5 * delta))
    loss_lang = sum(huber_loss) / len(huber_loss)
    
    # 6. Smoothness Loss
    # 1D Laplacian on feature planes along the second spatial dimension (k)
    # Indices i, k on plane resolution n. Boundaries are excluded from the sum [S1, unofficial].
    L_count = len(feature_planes)
    n = len(feature_planes[0])
    F_dim = len(feature_planes[0][0])
    
    smooth_sum = 0.0
    count = 0
    for l in range(L_count):
        plane = feature_planes[l]
        for i in range(n):
            for k in range(1, n - 1): # Exclude boundaries
                p_k = plane[i][k]
                p_k_minus_1 = plane[i][k-1]
                p_k_plus_1 = plane[i][k+1]
                laplacian_val = [p_k_minus_1[d] + p_k_plus_1[d] - 2 * p_k[d] for d in range(F_dim)]
                smooth_sum += sum(v**2 for v in laplacian_val)
                count += 1
    
    loss_smooth = smooth_sum / (2 * L_count * n)
    
    # 7. Total Loss
    total_loss = loss_mse + lambda1 * loss_focus + lambda2 * loss_repuls + lambda3 * loss_var + lambda4 * loss_lang + lambda5 * loss_smooth
    
    return total_loss
```

### Edge Cases and Pitfalls
*   **Repulsion Loss Pairing:** The source specifies "randomly select ray pairs," which requires careful implementation to ensure efficient sampling and gradient flow [S1, unofficial].
*   **Smoothness Loss Boundaries:** The Laplacian filter requires handling boundary conditions; the source summation excludes boundary indices, so implementations must either crop the planes or skip boundary elements during the Laplacian computation [S1, unofficial].
*   **Language Loss Threshold:** The Huber loss threshold is fixed at $\delta=1.0$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 4 hours on an NVIDIA A100 GPU for 80k-100k steps [S1, unofficial].
*   **Memory Complexity:** Requires approximately 40GB of GPU memory [S1, unofficial].
*   **Scalability:** The number of parameters remains constant regardless of the number of interactive objects, unlike CoGS (linear increase) and MK-Planes (quadratic increase) [S1, unofficial].
*   **Strengths:** Efficient parameter usage for multi-object scenes, robust handling of language guidance, and reduced feature oscillation via repulsion and smoothness losses [S1, unofficial].
*   **Limitations:** Requires careful tuning of hyperparameters ($\lambda$ weights, $K$, $\delta$) and relies on ground truth masks and language embeddings for supervision [S1, unofficial].

## Background
The LiveScene Loss Function was introduced in the paper "LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control" [S1, unofficial]. It is designed for training interactive radiance fields that support dynamic scene deformation and language-guided control. The method builds on the differentiable volume rendering framework and incorporates ideas from K-Planes for smoothness and repulsive forces for feature separation [S1, unofficial].

## Sources
[S1] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)

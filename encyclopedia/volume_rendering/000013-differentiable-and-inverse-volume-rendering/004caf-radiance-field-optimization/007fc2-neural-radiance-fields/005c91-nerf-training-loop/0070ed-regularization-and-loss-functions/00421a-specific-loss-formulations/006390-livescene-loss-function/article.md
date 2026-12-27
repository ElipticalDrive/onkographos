# LiveScene Loss Function

Also called: LiveScene Loss

## Overview
The LiveScene Loss Function is a composite objective used to train interactive radiance fields that support dynamic scene deformation and language-guided control [S1, unofficial]. It extends the standard differentiable volume rendering framework with terms for interactive feature separation, language embedding alignment, and field smoothing, distinguishing it from static NeRF losses and other dynamic methods by maintaining a constant parameter count regardless of the number of interactive objects [S1, unofficial].

## How it works
The total loss $\mathcal{L}_{total}$ is a weighted sum of six components: rendering loss ($\mathcal{L}_{MSE}$), focal loss ($\mathcal{L}_{focus}$), repulsion loss ($\mathcal{L}_{repuls}$), interaction variable MSE ($\mathcal{L}_{var}$), language embedding loss ($\mathcal{L}_{lang}$), and smoothness loss ($\mathcal{L}_{smooth}$) [S1, unofficial]:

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
    where $\hat{\mathbf{C}}_i$ and $\mathbf{C}_i$ denote the rendered and ground truth RGB values, respectively, and the depth terms follow the same rendered-to-ground-truth convention [S1, unofficial].

2.  **Compute Focal Loss ($\mathcal{L}_{focus}$):**
    Apply focal loss to the interaction probability map to handle background predominance:
    $$ \mathcal{L}_{focus} = -\frac{1}{N} \sum_{i=1}^N \alpha M_i (1 - \hat{P}_i)^\gamma \log(\hat{P}_i) $$
    where $M_i$ is the ground truth mask, $\hat{P}_i$ is the predicted probability, $\alpha=0.5$, and $\gamma=1.5$ [S1, unofficial].

3.  **Compute Repulsion Loss ($\mathcal{L}_{repuls}$):**
    Randomly select pairs of rays $(i, j)$ and compute:
    $$ \mathcal{L}_{repuls} = \text{ELU}(K - \|(M_i \odot M_j)(F_i - F_j)\|) $$
    where $M_i, M_j$ are ground truth masks, $F_i, F_j$ are last-layer features, $\odot$ denotes element-wise multiplication, and ELU is the Exponential Linear Unit activation function [S1, unofficial].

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
    loss_focus = -sum(gt_mask[i] * alpha * ((1 - pred_prob[i]) ** gamma) * math.log(pred_prob[i] + 1e-8) for i in range(N)) / N
    
    # 3. Repulsion Loss
    # Source specifies randomly selecting ray pairs; here we use a fixed pairing for determinism.
    indices_i = list(range(0, N, 2))
    indices_j = list(range(1, N, 2))
    
    repulsion_terms = []
    for idx_i, idx_j in zip(indices_i, indices_j):
        m_i = gt_mask[idx_i]
        m_j = gt_mask[idx_j]
        f_i = features[idx_i]
        f_j = features[idx_j]
        # Element-wise mask multiplication and feature difference
        masked_diff = [m_i * m_j * (fi - fj) for fi, fj in zip(f_i, f_j)]
        norm = math.sqrt(sum(x**2 for x in masked_diff))
        # ELU activation: max(0, x) + min(0, exp(x) - 1)
        elu_val = max(0, K - norm) + min(0, math.exp(K - norm) - 1)
        repulsion_terms.append(elu_val)
    loss_repuls = sum(repulsion_terms) / len(repulsion_terms)
    
    # 4. Interaction Variable MSE
    loss_var = sum(sum((pv - gv)**2 for pv, gv in zip(pv_row, gv_row)) for pv_row, gv_row in zip(pred_var, gt_var)) / N
    
    # 5. Language Embedding Loss (Huber)
    huber_terms = []
    for emb_pred, emb_gt in zip(pred_lang, gt_lang):
        for dp, dg in zip(emb_pred, emb_gt):
            diff = dp - dg
            abs_diff = abs(diff)
            if abs_diff <= delta:
                huber_terms.append(0.5 * diff**2)
            else:
                huber_terms.append(delta * (abs_diff - 0.5 * delta))
    loss_lang = sum(huber_terms) / len(huber_terms)
    
    # 6. Smoothness Loss
    L_count = len(feature_planes)
    n = len(feature_planes[0])
    F_dim = len(feature_planes[0][0])
    
    smooth_sum = 0.0
    for l in range(L_count):
        plane = feature_planes[l]
        for i in range(n):
            for k in range(1, n - 1):
                p_k = plane[i][k]
                p_k_minus_1 = plane[i][k-1]
                p_k_plus_1 = plane[i][k+1]
                laplacian_val = [p_k_minus_1[d] + p_k_plus_1[d] - 2 * p_k[d] for d in range(F_dim)]
                smooth_sum += sum(v**2 for v in laplacian_val)
    loss_smooth = smooth_sum / (2 * L_count * n)
    
    # 7. Total Loss
    total_loss = loss_mse + lambda1 * loss_focus + lambda2 * loss_repuls + lambda3 * loss_var + lambda4 * loss_lang + lambda5 * loss_smooth
    
    return total_loss
```

### Edge Cases and Pitfalls
*   **Repulsion Loss Pairing:** The source specifies randomly selecting ray pairs, requiring efficient sampling implementation to ensure gradient flow [S1, unofficial].
*   **Language Loss Threshold:** The Huber loss threshold is fixed at $\delta=1.0$ [S1, unofficial].
*   **Probability Rejection:** The method includes a probability rejection operation to truncate low-probability samples below a threshold $s$, selecting background features otherwise [S1, unofficial].
*   **Boundary Conditions:** The 1D Laplacian smoothness loss requires valid neighbors, so the summation over $k$ must exclude the first and last indices of the plane resolution $n$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 4 hours on an NVIDIA A100 GPU for 80k steps on the OmniSim dataset and 100k steps on the InterReal dataset [S1, unofficial].
*   **Memory Complexity:** Requires approximately 40GB of GPU memory [S1, unofficial].
*   **Scalability:** The number of parameters remains constant regardless of the number of interactive objects, unlike CoGS which exhibits a linear increase and MK-Planes which exhibits a quadratic increase [S1, unofficial].
*   **Strengths:** Efficient parameter usage for multi-object scenes, robust handling of language guidance, and reduced feature oscillation via repulsion and smoothness losses [S1, unofficial].
*   **Limitations:** Requires careful tuning of hyperparameters ($\lambda$ weights, $K$, $\delta$) and relies on ground truth masks and language embeddings for supervision [S1, unofficial].

## Background
The LiveScene Loss Function was introduced in the paper "LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control" [S1, unofficial]. It is designed for training interactive radiance fields that support dynamic scene deformation and language-guided control [S1, unofficial]. The method builds on the differentiable volume rendering framework and incorporates ideas from K-Planes for smoothness and repulsive forces for feature separation [S1, unofficial].

## Sources
[S1] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)

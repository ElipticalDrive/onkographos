# CLA-NeRF

Also called: Category-Level Articulated Neural Radiance Field

## Overview
CLA-NeRF is a differentiable volumetric representation for articulated objects that explicitly models part and joint attributes, disentangling camera pose, part pose, part segmentation, and joint attributes to allow independent control during rendering [S1]. It solves the problem of rendering deformable articulated objects at unseen poses and estimating their articulated pose from RGB images, without requiring CAD models or depth data [S1]. Unlike standard NeRF formulations which model camera poses but ignore object articulation, CLA-NeRF predicts a part segmentation field alongside density and color, enabling the inference of joint attributes via line-fitting on the segmentation field [S1]. It differs from sibling methods like NARF by focusing on general articulated objects without assuming known joint attributes (e.g., bone length) at test time, and by using part segmentation labels rather than joint attributes for supervision [S1].

## How it works

### Inputs and Outputs
**Inputs:**
- A set of RGB images with ground truth camera poses and part segmentation labels for training [S1].
- At inference: A few RGB views (few-shot) of an unseen 3D object instance within the known category, and an articulated pose input [S1].

**Outputs:**
- Rendered RGB images at any camera pose given an articulated pose [S1].
- Part segmentation maps [S1].
- Inferred joint attributes (e.g., joint axis) and articulated pose [S1].

### Data Structures
The core data structure is the neural network parameters $\Theta$ of the MLP backbone [S1].
- **MLP Backbone:** Takes positional encoded 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input [S1].
- **Output Layer:** An additional linear layer on top of the MLP backbone predicts a tuple $(\sigma, \mathbf{c}, \mathbf{s})$ [S1].
  - $\sigma$: Volumetric density (scalar).
  - $\mathbf{c}$: RGB color (3-dimensional vector).
  - $\mathbf{s}$: Part segmentation logits (vector of dimension $P + 1$, where $P$ is the number of parts and 1 is the background) [S1].

### Parameters
- $P$: The number of parts in the articulated object [S1].
- $K$: The number of sample points along a camera ray [S1].
- $\gamma(\cdot)$: High-frequency positional encoding function [S1].

### Formulas
The network prediction function is defined as [S1]:
$$ (\sigma, \mathbf{c}, \mathbf{s}) = F_\Theta(\gamma(\mathbf{x}), \mathbf{d}) $$
where $\mathbf{s}$ is the segmentation logits with $P + 1$ dimension [S1].

The rendered part segmentation $\hat{S}(\mathbf{r})$ for a ray $\mathbf{r}$ is computed via volume rendering [S1]:
$$ \hat{S}(\mathbf{r}) = \sum_{k=1}^{K} \hat{T}_k (1 - \exp(-\sigma_k(t_{k+1} - t_k))) \mathbf{s}_k $$
where $\mathbf{s}_k$ is the predicted part segmentation of the sampled point $\mathbf{r}(t_k)$, and the transmittance $\hat{T}_k$ is [S1]:
$$ \hat{T}_k = \exp\left(-\sum_{k' < k} \sigma_{k'}(t_{k'+1} - t_{k'})\right) $$

The color loss $\mathcal{L}_{color}$ and segmentation loss $\mathcal{L}_{seg}$ are defined as [S1]:
$$ \mathcal{L}_{color} = \sum_{\mathbf{r} \in \mathbf{R}} \left( \|\hat{\mathbf{c}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|_2^2 + \|\hat{\mathbf{c}}_f(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|_2^2 \right) $$
$$ \mathcal{L}_{seg} = -\sum_{\mathbf{r} \in \mathbf{R}} \sum_{i=1}^{P+1} \left( p_i(\mathbf{r}) \log \hat{p}_i(\mathbf{r}) + p_i(\mathbf{r}) \log \hat{p}_i^f(\mathbf{r}) \right) $$
where $p_i(\mathbf{r})$ is the ground truth part label, $\hat{p}_i(\mathbf{r}) = \frac{\exp(\hat{S}_i(\mathbf{r}))}{\sum_j \exp(\hat{S}_j(\mathbf{r}))}$ is the predicted probability, and the subscript $f$ denotes foreground components [S1].

### Steps
1. **Feature Retrieval and Conditioning:** Retrieve features from input RGB images to condition the NeRF model [S1].
2. **Deformation Matrix Calculation:** Calculate a deformation matrix based on the input articulated pose [S1].
3. **Ray Deformation:** Deform the sampled rays along the camera ray using the calculated deformation matrix [S1].
4. **Network Prediction:** For each deformed sample point $\mathbf{x}$ and viewing direction $\mathbf{d}$, predict volumetric density $\sigma$, RGB color $\mathbf{c}$, and part segmentation logits $\mathbf{s}$ using the MLP backbone [S1].
5. **Volume Rendering:** Render the deformed visual image and part segmentation map using the learned framework via volume rendering equations [S1].
6. **Joint Attribute Inference:** Infer joint attributes by performing line-fitting on the predicted part segmentation field [S1].
7. **Inverse Rendering (Pose Estimation):** Estimate articulated pose via inverse rendering by minimizing the residual between rendered and observed pixels (specifically $\mathcal{L}_{color}$) [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_freq_bands=10):
    """Standard high-frequency positional encoding [G]."""
    scales = np.array([2**i for i in range(num_freq_bands)])
    xb = np.reshape((x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8) * np.pi, (x.shape[0], -1))
    freq_bands = np.tile(xb, (1, num_freq_bands * 2))
    freq_bands[:, 0::2] = np.sin(freq_bands[:, 0::2] * scales)
    freq_bands[:, 1::2] = np.cos(freq_bands[:, 1::2] * scales)
    return freq_bands

def mlp_backbone(x_enc, d, theta):
    """Simple MLP forward pass matching the CLA-NeRF backbone description [G]."""
    # theta[0]: W1, b1; theta[1]: W2, b2; etc.
    h = np.maximum(0, x_enc @ theta[0] + theta[1])
    h = h @ theta[2] + theta[3]
    h = np.maximum(0, h)
    return np.concatenate([h, d], axis=-1)

def linear_layer(features, theta):
    """Additional linear layer predicting (sigma, c, s) [G]."""
    out = features @ theta[0] + theta[1]
    sigma = out[:, 0]
    c = out[:, 1:4]
    s = out[:, 4:]
    return sigma, c, s

def compute_deformation_matrix(articulated_pose):
    """Compute deformation matrix from articulated pose [G]."""
    # Implementation depends on specific joint kinematics; returns a 4x4 matrix.
    return np.eye(4)

def cla_nerf_forward(x, d, theta, deformation_matrix):
    """Forward pass of CLA-NeRF for a batch of points."""
    x_deformed = (deformation_matrix[:3, :3] @ x.T).T + deformation_matrix[:3, 3]
    x_encoded = positional_encoding(x_deformed)
    features = mlp_backbone(x_encoded, d, theta)
    sigma, c, s = linear_layer(features, theta)
    return sigma, c, s

def volume_render_segmentation(rays, theta, deformation_matrix, P):
    """Render part segmentation for a batch of rays."""
    N = rays.shape[0]
    K = 128
    S_hat = np.zeros((N, P + 1))
    T_hat = np.ones(N)
    
    for i in range(N):
        o, d = rays[i]
        t_vals = np.linspace(0.2, 1.0, K)
        x_k = o + t_vals[:, None] * d[None, :]
        
        sigma_k, c_k, s_k = [], [], []
        for j in range(K):
            sigma, c, s = cla_nerf_forward(x_k[j], d, theta, deformation_matrix)
            sigma_k.append(sigma)
            c_k.append(c)
            s_k.append(s)
            
        sigma_k = np.array(sigma_k)
        s_k = np.array(s_k)
        
        deltas = t_vals[1:] - t_vals[:-1]
        alpha = 1.0 - np.exp(-sigma_k * deltas[:, None])
        T_k = np.cumprod(np.concatenate([np.ones(1), 1.0 - alpha[:-1]]), axis=0)
        
        weights = T_k[:, None] * alpha
        S_hat[i] = np.sum(weights * s_k, axis=0)
        T_hat[i] = T_k[-1]
        
    return S_hat, T_hat

def compute_losses(rendered_c, rendered_c_f, rendered_s, ground_truth_c, ground_truth_s, P):
    """Compute color and segmentation losses matching the source formulas [S1]."""
    # Color loss: sum of squared errors for full and foreground color
    L_color = np.mean(np.sum((rendered_c - ground_truth_c)**2, axis=1) + 
                      np.sum((rendered_c_f - ground_truth_c)**2, axis=1))
    
    # Segmentation loss
    gt_one_hot = np.zeros((ground_truth_s.shape[0], P + 1))
    gt_one_hot[np.arange(ground_truth_s.shape[0]), ground_truth_s] = 1.0
    
    exp_s = np.exp(rendered_s)
    probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    
    L_seg = -np.mean(np.sum(gt_one_hot * np.log(probs + 1e-8), axis=1))
    
    return L_color, L_seg
```

### Edge Cases and Pitfalls
- Standard NeRF formulations explicitly model camera poses but do not consider object articulation, making them unable to render deformable articulated objects at different poses [S1].
- The method assumes revolute joints causing 1D rotational motion (e.g., eyeglasses) in the experiments [S1].
- Joint attributes are inferred from the segmentation field, which may be sensitive to segmentation accuracy [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources [G].
- **Memory Complexity**: Not given in the sources [G].
- **Measured Performance**: Evaluated across five categories on both synthetic and real-world data, showing realistic deformation results and accurate articulated pose estimation [S1].
- **Scaling**: Not given in the sources [G].
- **Strengths**: Category-level generalization, few-shot inference, no CAD models or depth required, explicit modeling of part and joint attributes [S1].
- **Limitations**: Limited to revolute joints in experiments, relies on part segmentation labels for training [S1].
- **When to use**: When rendering and estimating pose of articulated objects in a category without CAD models [S1].
- **When not to use**: When non-revolute joints are present or when CAD models are available and preferred [S1].

## Background
CLA-NeRF was proposed by Wei-Cheng Tseng, Hung-Ju Liao, Lin Yen-Chen, and Min Sun in 2022 [S1]. It is the first work to model general articulated objects with neural radiance fields, addressing the limitations of existing NeRF formulations that do not consider object articulation [S1]. The method builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by extending the NeRF MLP to predict segmentation logits [S1].

## Sources
[S1] CLA-NeRF: Category-Level Articulated Neural Radiance Field, https://doi.org/10.1109/icra46639.2022.9812272, fetched 2026-10-29

# LPIPS Computation

Also called: LPIPS Comparison, Learned Perceptual Image Patch Similarity, LPIPS Loss, Learning Perceptual Image Patch Similarity (LPIPS)

## Overview
LPIPS (Learned Perceptual Image Patch Similarity) is a full-reference quality assessment metric that estimates perceptual similarity between two images by comparing deep features extracted from pre-trained convolutional neural networks [S2][S3, unofficial][S4]. Unlike pixel-wise metrics such as PSNR or SSIM, which penalize phase shifts and exact pixel alignment, LPIPS measures distance in the intermediate feature space of networks like VGG or AlexNet, calibrated with human perceptual judgments (2AFC) [S12]. It is used to evaluate reconstruction quality in radiance fields, particularly where MipNeRF performs better, and to judge perceptual similarity between rendered views and ground truth [S1, unofficial][S8]. Lower LPIPS scores indicate greater perceptual similarity [S5][S8]. Builds on [LPIPS Evaluation Protocol](4376-lpips-evaluation-protocol.md).

## How it works
**Inputs:**
- Reference image $x$ (ground truth) [S2][S6].
- Assessed image $y$ (rendered or reconstructed) [S2][S6].
- Backbone network $f$ (pre-trained, e.g., VGG16, AlexNet, SqueezeNet) [S2][S9, unofficial].
- Learned weights $w_l$ for each layer $l$ [S2][S3, unofficial].

**Outputs:**
- Scalar LPIPS score $LPIPS(x, y) \ge 0$ [S7].

**Data Structures:**
- Feature maps: For each layer $l$, the network outputs a tensor $F^l \in \mathbb{R}^{H_l \times W_l \times C_l}$, where $H_l, W_l$ are spatial dimensions and $C_l$ is the number of channels [S2][S7].
- Weights: A vector $w_l \in \mathbb{R}^{C_l}$ containing learned importance weights for each channel at layer $l$ [S2][S7].

**Steps:**
1. **Preprocessing:** Scale input images from $[0, 1]$ to $[-1, 1]$ using the transformation $I' = 2.0 \cdot I - 1.0$ [S9, unofficial]. Add a batch dimension if necessary [S9, unofficial].
2. **Feature Extraction:** Pass both images through the pre-trained backbone network $f$. Extract feature maps from multiple intermediate layers $l \in \{1, \dots, L\}$ [S2][S10]. Let $f_l(x)$ and $f_l(y)$ denote the feature maps for $x$ and $y$ at layer $l$ [S3, unofficial].
3. **Normalization:** Normalize the feature units in the channel dimension for each layer [S7]. The normalized features are denoted as $\hat{x}^l$ and $\hat{y}^l$ [S7].
4. **Weighted Distance Calculation:** For each layer $l$, compute the weighted squared L2 distance between the normalized feature maps of $x$ and $y$ [S2][S7].
   $$ d_l = \frac{1}{H_l W_l} \sum_{h=1}^{H_l} \sum_{w=1}^{W_l} || w_l \odot (\hat{x}^l_{hw} - \hat{y}^l_{hw}) ||_2^2 $$
   where $\odot$ denotes element-wise multiplication, and $||\cdot||_2^2$ is the squared Euclidean norm of the channel vector at pixel $(h,w)$ [S2][S7].
5. **Aggregation:** Sum the weighted distances across all layers to obtain the final LPIPS score [S2][S3, unofficial]:
   $$ LPIPS(x, y) = \sum_{l} d_l $$

**Parameters:**
- **Backbone:** VGG16, AlexNet, or SqueezeNet [S2][S9, unofficial]. VGG is commonly used [S9, unofficial].
- **Weights $w_l$:** Learned via regression against human 2AFC (Two-Alternative Forced Choice) judgments [S12]. Not given in the sources for specific values, but they are fixed after training the LPIPS metric itself [S12].
- **Layers:** Typically includes layers from early to deep stages of the network (e.g., conv1_1, relu1_1, ..., conv5_5 for VGG) [S2][S10].

**Edge Cases and Pitfalls:**
- **Input Range:** Inputs must be scaled to $[-1, 1]$ before passing to the network if the network expects this range (common for networks pre-trained on ImageNet with normalization) [S9, unofficial].
- **Batch Dimension:** Ensure the input tensor has a batch dimension (e.g., shape $(1, C, H, W)$) if the network expects batched input [S9, unofficial].
- **Interpretation:** Smaller values indicate higher perceptual similarity [S5][S8]. A score of 0 implies identical features.
- **First Run:** The first execution may download pretrained weights to a cache directory (e.g., `TORCH_HOME`), requiring internet access or pre-cached weights [S9, unofficial].
- **Colorimetric Limitation:** LPIPS is defined on RGB (deep feature) space and measures holistic perceptual similarity, not colorimetric difference [S12]. It is not suitable for strict color fidelity evaluation [S12].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torchvision.models as models

def compute_lpips(image_x: torch.Tensor, image_y: torch.Tensor, net_type: str = 'vgg') -> float:
    """
    Compute LPIPS between two images.
    
    Args:
        image_x: Reference image tensor of shape (C, H, W) or (1, C, H, W), values in [0, 1].
        image_y: Assessed image tensor of same shape, values in [0, 1].
        net_type: Backbone architecture ('vgg' or 'alexnet').
        
    Returns:
        LPIPS score as a float.
    """
    # 1. Preprocessing: Scale to [-1, 1]
    x = 2.0 * image_x - 1.0
    y = 2.0 * image_y - 1.0
    
    # Add batch dimension if not present
    if x.dim() == 3:
        x = x.unsqueeze(0)
        y = y.unsqueeze(0)
        
    # 2. Load Pre-trained Network
    if net_type == 'vgg':
        model = models.vgg16(pretrained=True).features
    elif net_type == 'alexnet':
        model = models.alexnet(pretrained=True).features
    else:
        raise ValueError("Unsupported net_type")
        
    model.eval()
    
    # 3. Feature Extraction & Normalization & Aggregation
    score = 0.0
    features_x = []
    features_y = []
    
    for name, layer in model.named_children():
        x = layer(x)
        y = layer(y)
        # LPIPS typically uses activations after specific conv/relu layers.
        # We store features after each layer for demonstration.
        features_x.append(x)
        features_y.append(y)
        
    # 4. Compute weighted distance per layer
    for l in range(len(features_x)):
        # Normalize features in channel dimension
        # [G] LPIPS normalization subtracts mean and divides by std computed over the training set.
        mean = torch.mean(features_x[l], dim=(0, 2, 3), keepdim=True)
        std = torch.std(features_x[l], dim=(0, 2, 3), keepdim=True)
        std = torch.where(std > 0, std, torch.ones_like(std))
        feat_x_norm = (features_x[l] - mean) / std
        feat_y_norm = (features_y[l] - mean) / std
        
        # Get learned weights for this layer
        # [G] The sources do not provide the specific learned weight values.
        # In practice, these are pre-computed constants from Zhang et al. 2018.
        # We return a tensor of ones for shape compatibility.
        w_l = torch.ones(1, features_x[l].shape[1], 1, 1)
        
        # Compute weighted squared L2 distance
        diff = feat_x_norm - feat_y_norm
        weighted_diff = diff * w_l
        sq_dist = torch.sum(weighted_diff ** 2, dim=1) # Sum over channels
        mean_dist = torch.mean(sq_dist) # Average over spatial dimensions H, W
        
        score += mean_dist.item()
        
    return score
```

## Subtopics

### Reference-based LPIPS
Reference-based LPIPS is a variant used to evaluate reference-based perceptual similarity for stylized radiance fields, measuring how well novel views preserve the style of a given reference image [S13]. It computes LPIPS between rendered views and a style reference, often using the closest 10 frames to represent frame-wise consistency [S13]. Scene-wise LPIPS scores can vary significantly due to camera pose differences between the reference and test views [S13].

### DISTS Evaluation Metric
DISTS (Distance Image Statistics) assesses image quality by calculating distances through feature mapping learning based on differentiable image saliency transforms [S10]. It calculates significance scores for pixels using a pre-trained deep learning model (e.g., VGG), sorts pixels by saliency, constructs a new image representation, and computes the distance between original and processed images [S10]. It provides more accurate and efficient evaluation results compared to traditional methods by leveraging deep learning [S10].

## Operating characteristics
- **Measured Performance:** On NeRF scenes, LPIPS scores for MipNeRF vs. explicit models (ours) on the Synthetic NeRF dataset [Mildenhall et al. 2020] are: Chair (0.013 vs 0.036), Drums (0.064 vs 0.072), Ficus (0.021 vs 0.045), Hot dog (0.020 vs 0.061), Bulldozer (0.015 vs 0.043), Materials (0.027 vs 0.078), Mic (0.006 vs 0.027), Ship (0.128 vs 0.183). Average: MipNeRF 0.0367, Ours 0.0679 [S1, unofficial].
- **Strengths:** Better alignment with human perception than PSNR/SSIM [S4][S12]. Captures perceived quality by accounting for deep semantic information [S10]. Effective in identifying subtle geometric and textural differences [S8].
- **Limitations:** Not a colorimetric measure [S12]. Requires pre-trained weights.
- **When to Use:** Useful for evaluating generative models and image synthesis tasks [S8][S10].
- **When Not to Use:** When strict color fidelity or pixel-level signal fidelity is required [S12].

## Background
LPIPS was proposed by Zhang et al. [2018] (cited as [73] in [S4], [67] in [S2], [280] in [S8], [11] in [S12]). It is a full-reference quality assessment metric that uses learned convolutional features [S2]. The metric was calibrated with human perceptual judgments (2AFC) [S12]. It is widely used in NeRF and 3D Gaussian Splatting evaluation [S1, unofficial][S12]. The original paper used SqueezeNet, VGG, and AlexNet as backbones [S2].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S4] Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, https://arxiv.org/abs/2306.12760v2, fetched 2026-10-26
[S5] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
[S6] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S7] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S8] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S9] 3DAgentWorld/Advanced3DGS, https://github.com/3DAgentWorld/Advanced3DGS, fetched 2026-10-27 (unofficial)
[S10] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S11] Feature-Guided Diffusion for Non-Differentiable Inverse Rendering, https://doi.org/10.48550/arXiv.2607.17411, fetched 2026-10-29 (unofficial)
[S12] A CIEDE2000-Based Framework for Evaluating Color Fidelity of 3D Gaussian Splatting in Immersive Media, https://doi.org/10.5909/jbe.2026.31.4.542, fetched 2026-10-29
[S13] Ref-NPR: Reference-Based Non-Photorealistic Radiance Fields for Controllable Scene Stylization, https://doi.org/10.1109/cvpr52729.2023.00413, fetched 2026-10-26

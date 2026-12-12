# Appearance Regularization

Also called: CNN/GAN Regularization, InfoNeRF Entropy, RegNeRF Colour

## Overview
Appearance regularization is a technique in radiance-field optimization that encourages rendered images to appear perceptually correct, thereby reducing unstructured artifacts caused by sparse input data or overfitting [S1]. Unlike photometric losses that measure pixel-wise intensity differences, it leverages learned perceptual metrics from trained convolutional neural networks (CNNs) or generative adversarial networks (GANs) to guide optimization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A rendered image $I_{\text{render}}$ generated from the current radiance field parameters, and a corresponding ground-truth image $I_{\text{gt}}$ [G].
*   **Output:** A scalar regularization loss value $\mathcal{L}_{\text{app}}$ added to the total objective [G].

**Data Structures:**
*   **Perceptual Network:** A pre-trained CNN or a GAN discriminator used to extract high-level features [G].
*   **Feature Maps:** Intermediate activations $F_l(I)$ extracted from selected layers $l$ of the network [G].

**Steps:**
1.  Pass both $I_{\text{render}}$ and $I_{\text{gt}}$ through the pre-trained perceptual network $F(\cdot)$ [G].
2.  Extract feature maps $F_l(I)$ for each layer $l$ in the selected set $\mathcal{L}$ [G].
3.  Compute the distance between the feature representations of the rendered and ground-truth images [G].
4.  Aggregate the distances across selected layers, weighted by layer-specific coefficients $\alpha_l$ [G].
5.  Add the resulting term to the total optimization objective [G].

**Formulas:**
The appearance regularization loss $\mathcal{L}_{\text{app}}$ is typically defined as:
$$ \mathcal{L}_{\text{app}} = \sum_{l \in \mathcal{L}} \alpha_l \| F_l(I_{\text{render}}) - F_l(I_{\text{gt}}) \|_2^2 $$
Where:
*   $F_l(\cdot)$ is the feature extractor for layer $l$.
*   $\mathcal{L}$ is the set of selected layers.
*   $\alpha_l$ is the weight for layer $l$.
*   $\| \cdot \|_2^2$ denotes the squared $L_2$ norm.

Alternatively, if using a GAN-based approach, the loss involves the discriminator's output $D(I)$:
$$ \mathcal{L}_{\text{app}} = \mathbb{E}[\log(1 - D(I_{\text{render}}))] + \mathbb{E}[\log(D(I_{\text{gt}}))] $$

**Parameters:**
*   **Network Architecture:** Standard architectures like VGG19 are commonly used for feature extraction [G].
*   **Layer Selection:** Layers corresponding to different abstraction levels (e.g., conv1_2 through conv5_3) are typically selected [G].
*   **Weight $\lambda_{\text{app}}$:** The scaling factor for the appearance loss in the total objective, typically small (e.g., $10^{-3}$ to $10^{-2}$) to prevent overpowering the photometric loss [G].

**Edge Cases and Pitfalls:**
*   **Precision:** The perceptual network weights must be frozen during radiance field optimization to preserve learned features and avoid instability [G].
*   **Boundaries:** Rendered images must be normalized to match the input distribution expected by the perceptual network (e.g., $[-1, 1]$ or $[0, 1]$) [G].
*   **Degenerate Input:** The loss cannot be computed if ground-truth images are missing or severely corrupted [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_appearance_loss(rendered_image, ground_truth_image, feature_extractor, layer_indices, layer_weights):
    features_rendered = feature_extractor(rendered_image, layer_indices)
    features_gt = feature_extractor(ground_truth_image, layer_indices)
    total_loss = 0.0
    for feat_r, feat_g, weight in zip(features_rendered, features_gt, layer_weights):
        diff = feat_r - feat_g
        layer_loss = sum(d * d for d in diff.flatten()) / len(diff.flatten())
        total_loss += weight * layer_loss
    return total_loss
```

## Subtopics

### CNN-based Perceptual Loss
Uses feature distances from a pre-trained CNN to measure perceptual similarity [G]. It is chosen when a stable, gradient-based perceptual metric is needed [G]. RegNeRF implements this as "Colour" regularization [S1].

### GAN-based Adversarial Loss
Uses a discriminator network to distinguish between real and generated images, encouraging the renderer to produce realistic textures [G]. It is chosen when high-frequency texture realism is critical [G]. InfoNeRF implements this as "Entropy" regularization [S1].

## Operating characteristics
*   **Time Complexity:** Adds the cost of a forward pass through the perceptual network for each training step [G].
*   **Memory Complexity:** Requires storing intermediate feature maps, increasing memory usage proportional to the number of layers and batch size [G].
*   **Strengths:** Enhances perceptual quality and reduces unstructured artifacts in sparse regions [S1].
*   **Limitations:** Introduces training overhead and requires careful input normalization [G].
*   **When to Use:** When photometric loss alone yields blurry or artifact-ridden results and perceptual quality is prioritized [G].
*   **When Not to Use:** When computational resources are extremely limited or ground-truth data is unreliable [G].

## Background
Appearance regularization was introduced to improve the perceptual quality of radiance field reconstructions by leveraging learned perceptual metrics [S1]. It is commonly applied in frameworks such as RegNeRF and InfoNeRF [S1].

## Sources
[S1] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26

# Nearest Neighbor Feature Matching Loss

Also called: NNFM Loss

## Overview
Nearest Neighbor Feature Matching (NNFM) is a style loss function that minimizes the distance between local feature vectors of a rendered image and the nearest neighbor feature vectors in a style image's feature map [S1]. It solves the problem of capturing distinctive local details, such as brushstrokes, which global statistics (e.g., Gram matrices) fail to preserve faithfully [S1]. Unlike prior VGG-based style losses that rely on global statistics, NNFM focuses on local image descriptions to enable high-frequency detail transfer while maintaining multi-view consistency in 3D radiance fields [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $I_{render}$: The image rendered from the radiance field at a specific viewpoint [S1].
    *   $I_{style}$: The 2D style image [S1].
    *   $I_{content}$: The original content image used for the content-preserving term [S1].
    *   $\lambda$: Weight for the content-preserving loss [S1].
*   **Outputs:**
    *   Scalar loss value $\ell$ to be minimized during optimization [S1].

**Data Structures:**
Feature maps $F_{render}$, $F_{style}$, and $F_{content}$ are extracted using the `conv3` block of a pretrained VGG-16 network [S1].
*   **VGG-16 Structure:** Consists of 5 layer blocks (conv1 to conv5) [S1]. Each block begins with a max-pooling layer that downsamples the feature map by a factor of 2 [S1]. Inside each block, feature maps share the same spatial resolution [S1].
*   **Feature Map Layout:** $F_{render}$ is a tensor of shape $(H, W, C)$, where $H$ and $W$ are the height and width of the rendered image, and $C$ is the number of channels in the `conv3` block [S1]. The same dimensions apply to $F_{style}$ and $F_{content}$ [S1].
*   **Feature Vector:** $F(i, j)$ denotes the feature vector at pixel location $(i, j)$, with shape $(C,)$ [S1].

**Numbered Steps:**
1.  **Feature Extraction:** Extract feature maps $F_{render}$, $F_{style}$, and $F_{content}$ from their respective input images using the `conv3` block of a pretrained VGG-16 network [S1].
2.  **Nearest Neighbor Search:** For each pixel location $(i, j)$ in $F_{render}$, find the pixel location $(i', j')$ in $F_{style}$ that minimizes the cosine distance between their feature vectors [S1].
3.  **Distance Calculation:** Compute the cosine distance $D$ between the rendered feature vector $\boldsymbol{F}_{render}(i, j)$ and its nearest neighbor $\boldsymbol{F}_{style}(i', j')$ [S1].
4.  **Aggregation:** Average the minimum distances over all pixels $N$ in $F_{render}$ to compute the NNFM loss $\ell_{\textrm{nnfm}}$ [S1].
5.  **Content Preservation:** Compute the L2 difference between $F_{render}$ and $F_{content}$ [S1].
6.  **Final Loss:** Combine the NNFM loss and the content loss using the weight $\lambda$ [S1].

**Formulas:**
The NNFM loss is defined as [S1]:
$$
\ell _{\textrm {nnfm}}({\boldsymbol {F}_{\textrm {render}}}, \boldsymbol {F}_{\textrm {style}})=\frac {1}{N}\sum _{i, j} \min _{i', j'} D\big ({\boldsymbol {F}_{\textrm {render}}}(i, j),\boldsymbol {F}_{\textrm {style}}(i',j')\big )
$$
where $N$ is the number of pixels in $F_{render}$ [S1].

The cosine distance $D$ between two feature vectors $\boldsymbol{v}_1$ and $\boldsymbol{v}_2$ is [S1]:
$$
D(\boldsymbol {v}_1, \boldsymbol {v}_2)=1-\frac{\boldsymbol {v}_1^T\boldsymbol {v}_2}{\sqrt {\boldsymbol {v}_1^T\boldsymbol {v}_1 \boldsymbol {v}_2^T\boldsymbol {v}_2}}
$$

The final loss combines the NNFM loss with a content-preserving L2 loss [S1]:
$$
\ell =\ell _{\textrm {nnfm}}({\boldsymbol {F}_{\textrm {render}}}, \boldsymbol {F}_{\textrm {style}})+\lambda \cdot \ell _2({\boldsymbol {F}_{\textrm {render}}}, \boldsymbol {F}_{\textrm {content}})
$$
where $\ell _2({\boldsymbol {F}_{\textrm {render}}}, \boldsymbol {F}_{\textrm {content}})$ is the L2 difference between the feature maps [S1].

**Parameters:**
*   $\lambda$: Controls stylization strength [S1]. A larger $\lambda$ preserves more content, while a smaller $\lambda$ leads to stronger stylization [S1].
    *   Typical value: $\lambda = 0.001$ for forward-facing captures [S1].
    *   Typical value: $\lambda = 0.005$ for 360° captures [S1].
*   **Scale:** Stylization is applied only at the final scale (full resolution), not using a coarse-to-fine approach [S1].
*   **Augmentations:** Style image augmentations (rotation and/or scaling) are skipped [S1].

**Edge Cases and Pitfalls:**
*   **Over-stylization:** Using the NNFM loss alone can lead to overly strong stylization, making the content harder to recognize [S1]. The content-preserving loss term is necessary to balance this [S1].
*   **Memory Constraints:** Volumetric radiance field rendering consumes significant memory [S1]. Computing style losses on full-resolution rendered images is memory-intensive [S1]. A deferred back-propagation method is required: disable auto-differentiation to render the full-resolution image, compute the loss, and then back-propagate [S1].
*   **View-Dependence:** To ensure consistent stylization, view-dependent appearance modeling should be discarded (e.g., by zeroing out view directions in MLPs or keeping only the first spherical harmonic component) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def cosine_distance(v1, v2):
    """Computes cosine distance between two tensors of feature vectors."""
    # v1: (N, C), v2: (M, C)
    # Normalize vectors to unit length
    v1_norm = v1 / torch.sqrt(torch.sum(v1**2, dim=-1, keepdim=True) + 1e-8)
    v2_norm = v2 / torch.sqrt(torch.sum(v2**2, dim=-1, keepdim=True) + 1e-8)
    # Compute dot products via broadcasting: (N, 1, C) * (1, M, C) -> (N, M)
    return 1.0 - torch.sum(v1_norm.unsqueeze(1) * v2_norm.unsqueeze(0), dim=-1)

def nnfm_loss(F_render, F_style, F_content, lambda_weight):
    """
    Computes the Nearest Neighbor Feature Matching Loss.
    Args:
        F_render: Tensor of shape (H, W, C) containing rendered features.
        F_style: Tensor of shape (H_s, W_s, C) containing style features.
        F_content: Tensor of shape (H, W, C) containing content features.
        lambda_weight: Float, weight for the content loss.
    Returns:
        Scalar loss value.
    """
    # Flatten spatial dimensions: (H, W, C) -> (N, C)
    F_render_flat = F_render.view(-1, F_render.shape[-1])
    F_content_flat = F_content.view(-1, F_content.shape[-1])
    F_style_flat = F_style.view(-1, F_style.shape[-1])

    # Compute pairwise cosine distances: (N, N_s)
    dist = cosine_distance(F_render_flat, F_style_flat)

    # Find minimum distance for each rendered feature vector
    min_dists, _ = torch.min(dist, dim=1)

    # Average over all pixels to get NNFM loss
    nnfm_loss_val = torch.mean(min_dists)

    # Compute L2 content loss (mean squared difference)
    content_loss_val = torch.mean((F_render_flat - F_content_flat) ** 2)

    # Combine losses
    total_loss = nnfm_loss_val + lambda_weight * content_loss_val
    return total_loss
```

## Subtopics

### Deferred Back-Propagation
A technique to handle memory-intensive style losses on full-resolution rendered images by disabling auto-differentiation during rendering and enabling it only for loss computation and back-propagation [S1].

### VGG-16 conv3 Block
The specific feature extractor used for NNFM, chosen empirically for capturing style details better than other blocks [S1].

## Operating characteristics
*   **Time Complexity:** The nearest neighbor search requires computing distances between all rendered feature vectors and all style feature vectors, resulting in $O(N \cdot N_s)$ complexity per iteration, where $N$ is the number of pixels in the rendered image and $N_s$ is the number of pixels in the style image [S1].
*   **Memory Complexity:** Requires storing full-resolution feature maps for the rendered image, style image, and content image simultaneously during the loss computation phase [S1]. The deferred back-propagation method is necessary to avoid out-of-memory errors during the rendering phase [S1].
*   **Strengths:** Captures high-frequency visual details and local structures (e.g., brushstrokes) more effectively than global statistics-based losses like Gram matrices [S1]. Maintains multi-view consistency when applied to radiance fields [S1].
*   **Limitations:** Memory-intensive for full-resolution rendering, requiring deferred back-propagation [S1]. Can lead to overly strong stylization if not balanced with a content loss [S1].
*   **Efficiency Note:** Applying stylization only at the final scale and skipping style image augmentations makes the method more efficient than prior coarse-to-fine approaches [S1].
*   **When to use:** When high-fidelity transfer of local stylistic details is required and computational resources allow for full-resolution feature matching [S1].

## Background
The Nearest Neighbor Feature Matching (NNFM) loss was introduced in the "ARF: Artistic Radiance Fields" paper by K. Zhang et al. [S1]. It was proposed to address the limitations of previous VGG-based style losses (which relied on Gram matrices) that produced blurry results and failed to capture faithful brushstrokes in 3D stylization [S1]. The method was adapted from 2D style transfer techniques [S1] but optimized for 3D radiance fields by applying stylization only at the final scale and skipping style image augmentations [S1].

## Sources
[S1] ARF: Artistic Radiance Fields, https://core.ac.uk/works/391332776, fetched 2026-10-30

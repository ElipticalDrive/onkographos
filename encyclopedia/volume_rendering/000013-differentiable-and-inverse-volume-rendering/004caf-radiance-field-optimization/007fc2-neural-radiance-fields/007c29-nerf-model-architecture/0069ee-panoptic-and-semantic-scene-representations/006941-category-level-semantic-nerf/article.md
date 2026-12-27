# Category-Level Semantic NeRF

Also called: CLA-NeRF, Category-Level Articulated Neural Radiance Field

## Overview
Category-Level Semantic NeRF (CLA-NeRF) extends the standard NeRF architecture to predict part segmentation logits in addition to density and color, enabling category-level generalization for articulated objects [S1]. It differs from sibling methods like Panoptic Radiance Field by conditioning the radiance field on image features extracted from input views, allowing the model to generalize to unseen objects within the same category using only relative camera poses and part segmentation labels [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view images $I$ of articulated objects from the same category, their relative camera poses, and part segmentation labels [S1]. For category-level inference, a single input image $I$ is used to extract features [S1].
*   **Outputs:** Density $\sigma$, color $c$, and semantic segmentation logits $s$ for any 3D point $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1].

**Data Structures:**
*   **NeRF Backbone $F_\Theta$:** An MLP that takes encoded position $\gamma(\mathbf{x})$, viewing direction $\mathbf{d}$, and optional image features $W(\pi(\mathbf{x}))$ as input [S1].
*   **Image Encoder $E$:** A convolutional network that extracts a feature map $W = E(I)$ from an input image $I$ [S1].
*   **Projection Function $\pi(\mathbf{x})$:** Maps a 3D point $\mathbf{x}$ to its corresponding 2D coordinate on the input image plane [S1].

**Numbered Steps:**
1.  **Feature Extraction:** For a given input image $I$, compute the feature map $W = E(I)$ [S1].
2.  **Point Projection:** For each sampled 3D point $\mathbf{x}$ along a ray, compute its projected coordinate $\pi(\mathbf{x})$ on the input image plane [S1].
3.  **Feature Retrieval:** Retrieve the feature vector $W(\pi(\mathbf{x}))$ from the feature map $W$ at the projected coordinate [S1].
4.  **NeRF Forward Pass:** Input the concatenated vector $[\gamma(\mathbf{x}), \mathbf{d}, W(\pi(\mathbf{x}))]$ into the NeRF backbone $F_\Theta$ to predict density $\sigma$, color $c$, and segmentation logits $s$ [S1]. The logits $s$ have dimension $P+1$, where $P$ is the number of parts and 1 is the background [S1].
5.  **Volume Rendering of Segmentation:** Render the semantic label $\hat{S}(r)$ for a ray $r$ by volume rendering the logits $s_k$ weighted by transmittance and density, similar to RGB rendering [S1]:
    $$
    \hat{S}(r) = \sum_{k=1}^K \hat{T}_k (1 - \exp(-\sigma_k (t_{k+1} - t_k))) s_k
    $$
    where $s_k$ is the segmentation logits for the $k$-th sample, and $\hat{T}_k$ is the transmittance [S1].
6.  **Probability Conversion:** Convert logits $\hat{S}_i(r)$ to probabilities $\hat{p}_i(r)$ using the softmax function:
    $$
    \hat{p}_i(r) = \frac{\exp(\hat{S}_i(r))}{\sum_{j=1}^{P+1} \exp(\hat{S}_j(r))}
    $$
    [S1].

**Formulas:**
*   **Color Loss ($\mathcal{L}_{color}$):** L2 loss between ground truth color $C(r)$ and predictions from coarse ($\hat{C}_c(r)$) and fine ($\hat{C}_f(r)$) networks [S1]:
    $$
    \mathcal{L}_{color} = \sum_{r \in R} \frac{||\hat{C}_c(r) - C(r)||^2 + ||\hat{C}_f(r) - C(r)||^2}{2}
    $$
*   **Segmentation Loss ($\mathcal{L}_{seg}$):** Multi-class cross-entropy between ground truth part probabilities $p_i(r)$ and predicted probabilities from coarse ($\hat{p}_i^c(r)$) and fine ($\hat{p}_i^f(r)$) networks [S1]:
    $$
    \mathcal{L}_{seg} = - \sum_{r \in R} \sum_{i=1}^{P+1} (p_i(r) \log \hat{p}_i^c(r) + p_i(r) \log \hat{p}_i^f(r))
    $$
*   **Total Loss:**
    $$
    \mathcal{L}_{total} = \mathcal{L}_{color} + \lambda \cdot \mathcal{L}_{seg}
    $$
    where $\lambda$ is a weighting coefficient [S1].

**Parameters:**
*   $\lambda$: Coefficient modulating the segmentation loss during training [S1]. Typical value: Not given in the sources.
*   $P$: Number of semantic parts [S1].

**Edge Cases and Pitfalls:**
*   **Category Generalization:** The method requires joint training on a collection of articulated objects belonging to the same category to share knowledge [S1].
*   **Pose Requirement:** Relative camera poses between multi-view images are required for supervision [S1].
*   **Single-Instance Optimization:** Training a single object without category-level joint training requires lengthy optimization per object [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def positional_encoding(v, num_freqs=10):
    # Standard NeRF positional encoding [G]
    encoded = []
    for i in range(num_freqs):
        scale = 2**i
        encoded.append(math.sin(v * scale))
        encoded.append(math.cos(v * scale))
    return encoded

def bilinear_sample(feature_map, coords):
    # Bilinear interpolation of feature map at 2D coordinates [G]
    return feature_map[coords]

def cla_nerf_forward(x, d, image, encoder, nerf_backbone, projection_func):
    # 1. Extract image features
    W = encoder(image)
    # 2. Project 3D points to image plane
    pi_x = projection_func(x)
    # 3. Retrieve image features at projected coordinates
    image_features = bilinear_sample(W, pi_x)
    # 4. Encode position and direction
    x_enc = positional_encoding(x)
    d_enc = positional_encoding(d)
    # 5. Concatenate inputs
    input_vec = concatenate([x_enc, d_enc, image_features])
    # 6. Pass through NeRF backbone
    sigma, c, s = nerf_backbone(input_vec)
    return sigma, c, s

def render_semantic(rays, sigma, c, s, t_near, t_far, num_samples):
    # Sample points along rays
    t_vals = t_near + (t_far - t_near) * linspace(0, 1, num_samples)
    deltas = t_vals[1:] - t_vals[:-1]
    # Compute transmittance T_hat_k = exp(-sum_{k'<k} sigma_{k'} * delta_{k'})
    T_hat = exp(-cumsum(sigma * deltas, axis=-2))
    # Volume rendering weights
    weights = T_hat * (1 - exp(-sigma * deltas))
    # Render color and semantic logits
    C_hat = sum(weights * c, axis=-2)
    S_hat = sum(weights * s, axis=-2)
    return C_hat, S_hat

def compute_loss(C_hat, S_hat, C_gt, p_gt, lambda_seg):
    # Color loss
    L_color = mean((C_hat - C_gt)**2)
    # Convert logits to probabilities via softmax
    p_hat = softmax(S_hat, axis=-1)
    # Segmentation loss
    L_seg = -mean(p_gt * log(p_hat))
    # Total loss
    total_loss = L_color + lambda_seg * L_seg
    return total_loss
```

## Operating characteristics
*   **Time Complexity:** Training requires joint optimization over a collection of objects, which may be lengthy [S1]. Inference involves an additional image encoder and feature projection step compared to standard NeRF [S1].
*   **Memory Complexity:** Requires storing the image feature map $W$ and the NeRF backbone parameters [S1].
*   **Strengths:** Enables category-level generalization for articulated objects; provides part segmentation alongside density and color [S1].
*   **Limitations:** Requires part segmentation labels for supervision; may require lengthy optimization for each object if not trained jointly [S1].
*   **When to use:** When segmenting articulated objects within a specific category and generalizing to unseen instances is required [S1].

## Background
Category-Level Semantic NeRF (CLA-NeRF) was introduced in 2022 by the authors of "CLA-NeRF: Category-Level Articulated Neural Radiance Field" [S1]. It builds upon the dual-branch MLP architecture of NeRF and extends it with semantic branches and image feature conditioning to handle articulated objects [S1]. The method is designed to infer joint attributes and part segmentation for articulated objects at unseen poses [S1].

## Sources
[S1] CLA-NeRF: Category-Level Articulated Neural Radiance Field, https://doi.org/10.1109/icra46639.2022.9812272, fetched 2026-10-29

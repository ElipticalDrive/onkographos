# RLSplat

Also called: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting

## Overview
RLSplat is a resource-linear, budget-controllable feed-forward 3D Gaussian Splatting (FF3DGS) framework that generates exactly $B$ Gaussians for a given target budget, ensuring that inference latency and peak memory scale linearly with $B$ [S1, unofficial]. Unlike prior budget-controllable methods that predict a dense set of candidates and prune them (resulting in constant inference cost regardless of budget), RLSplat uses a learned allocation policy to distribute $B$ Gaussians across local scene regions and a resource-linear decoder that refines them via local cross-attention [S1, unofficial]. It builds on [Feed-forward Generalizable Reconstruction](24416-feed-forward-generalizable-reconstruction.md) by introducing explicit control over the computational footprint of the generation process itself [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $V$ uncalibrated context images $\{I_i\}_{i=1}^V$ and an integer target Gaussian budget $B$ [S1, unofficial].
*   **Outputs:** A set of $B$ 3D Gaussians $\mathcal{G} = \{g_b\}_{b=1}^B$ and the context camera parameters $\{P_i\}_{i=1}^V$ [S1, unofficial]. Each Gaussian $g_b$ consists of a 3D center, opacity, scale, rotation, and color coefficients [S1, unofficial].

**Data Structures:**
1.  **Anchor Tokens:** The geometry backbone encodes input images into $N$ anchor tokens $\{a_n\}_{n=1}^N$, each representing a local 3D region [S1, unofficial].
2.  **Allocation Vector:** A discrete vector $\mathbf{k} \in \mathbb{Z}_{\ge 0}^N$ where $k_n$ is the number of Gaussians assigned to anchor $n$, such that $\sum_{n=1}^N k_n = B$ [S1, unofficial].
3.  **Gaussian Tokens:** Each anchor $n$ spawns $k_n$ Gaussian tokens [S1, unofficial].
4.  **Hierarchical Neighbor Search:** Used to find the $K_{gs}$ nearest Gaussian neighbors for each token efficiently [S1, unofficial].

**Algorithm:**

1.  **Feature Extraction and Camera Prediction:**
    The geometry backbone encodes the input images $\{I_i\}$ into $N$ anchor tokens $\{a_n\}$ and predicts the camera parameters $\{P_i\}$ for the context views [S1, unofficial].

2.  **Gaussian Allocation Policy:**
    A policy network $\pi_\psi$ assesses the local significance of each anchor (based on image features like texture complexity) and predicts a discrete allocation $\mathbf{k}$ [S1, unofficial]. The policy is trained using Group Sequence Policy Optimization (GSPO) [S1, unofficial]. During training, $C$ rollouts (candidate allocations) are drawn from the policy: $\mathbf{k}^{(c)} \sim \pi_{\text{old}} = \text{Mult}(B, \text{sg}(\mathbf{p}))$, where $\mathbf{p}$ are the predicted probabilities and $\text{sg}(\cdot)$ stops gradients [S1, unofficial]. The allocation strictly satisfies $\sum k_n = B$ [S1, unofficial].

3.  **Token Spawning:**
    For each anchor $n$, $k_n$ Gaussian tokens are spawned [S1, unofficial].

4.  **Resource-Linear Decoding and Refinement:**
    The $B$ Gaussian tokens are decoded into initial Gaussian parameters [S1, unofficial]. They are then refined through a local cross-attention mechanism [S1, unofficial]. The hierarchical neighbor search uses $K_{anc}$ anchor neighbors and $K_{gs}$ Gaussian neighbors to locate local context [S1, unofficial]. Each Gaussian token attends only to its $K_{gs}$ nearest neighbors [S1, unofficial]. This reduces the decoding complexity from $O(B^2)$ (global self-attention) to $O(B \cdot K_{gs})$ [S1, unofficial]. Training involves a reconstruction loss $\mathcal{L}_{\text{recon}}$ between rendered images and ground truth, a projection loss $\mathcal{L}_{\text{proj}}$ to tie anchors to image regions, an offset loss $\mathcal{L}_{\text{offset}}$, and a Voronoi loss $\mathcal{L}_{\text{vor}}$ to maintain neighborhood consistency [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def rl_splat_forward(context_images, budget_B):
    """
    Forward pass of RLSplat.
    
    Args:
        context_images: List of V input images.
        budget_B: Integer, total number of Gaussians to generate.
        
    Returns:
        gaussians: List of B 3D Gaussians.
        cameras: List of V camera parameters.
    """
    # 1. Geometry Backbone
    anchor_tokens, cameras = geometry_backbone(context_images)
    N = len(anchor_tokens)
    
    # 2. Gaussian Allocation Policy
    allocation_probs = allocation_policy(anchor_tokens)
    k = sample_multinomial_constrained(allocation_probs, budget_B)
    
    # 3. Spawn Gaussian Tokens
    gaussian_tokens = []
    for n in range(N):
        tokens_for_anchor = spawn_tokens(anchor_tokens[n], k[n])
        gaussian_tokens.extend(tokens_for_anchor)
        
    # 4. Resource-Linear Decoding
    Kgs = 16
    Kanc = 16
    neighbor_indices = hierarchical_neighbor_search(gaussian_tokens, Kgs=Kgs, Kanc=Kanc)
    refined_tokens = local_cross_attention(gaussian_tokens, neighbor_indices)
    gaussians = decode_gaussians(refined_tokens)
    
    return gaussians, cameras

def geometry_backbone(images):
    """Encodes input images into anchor tokens and predicts camera parameters."""
    # Standard CNN/ViT backbone encoding
    anchor_tokens = [encode_image(img) for img in images]
    cameras = predict_cameras(anchor_tokens)
    return anchor_tokens, cameras

def allocation_policy(anchor_tokens):
    """Predicts allocation proportions p for each anchor."""
    # MLP/Transformer head over anchor features
    probs = softmax(predict_allocation_logits(anchor_tokens))
    return probs

def sample_multinomial_constrained(probs, budget_B):
    """Samples a discrete allocation vector k from probabilities probs such that sum(k) == budget_B."""
    # Standard multinomial draw: k ~ Mult(B, p)
    k = np.random.multinomial(budget_B, probs)
    return k

def spawn_tokens(anchor_token, count):
    """Creates count Gaussian tokens initialized from the anchor token."""
    return [np.copy(anchor_token) for _ in range(count)]

def hierarchical_neighbor_search(tokens, Kgs, Kanc):
    """Finds Kgs nearest Gaussian neighbors using a hierarchical search over Kanc anchor neighbors."""
    # Hierarchical neighbor search over anchor grid, then local Gaussian refinement.
    # Sources do not specify the exact spatial indexing algorithm.
    return [[i] * Kgs for i in range(len(tokens))]

def local_cross_attention(tokens, neighbor_indices):
    """Applies cross-attention from each token to its Kgs nearest neighbors."""
    # Standard cross-attention mechanism over neighbor tokens
    return [tokens[i] for i in range(len(tokens))]

def decode_gaussians(tokens):
    """Predicts final 3D Gaussian parameters (center, scale, rotation, opacity, color) from tokens."""
    # MLP head predicting Gaussian attributes
    return [predict_gaussian_params(token) for token in tokens]
```

**Parameters:**
*   $B$: Target Gaussian budget. Typical values: 2K (2,048), 8K (8,192), 64K [S1, unofficial].
*   $K_{gs}$: Number of nearest Gaussian neighbors for cross-attention. Variable parameter; default ablation uses 16. Can be changed at inference without retraining [S1, unofficial].
*   $K_{anc}$: Number of anchor neighbors in hierarchical search. Fixed value in ablations: 16 [S1, unofficial].
*   $C$: Number of rollouts drawn per training step for GSPO [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Training Failure:** Removing the projection loss $\mathcal{L}_{\text{proj}}$ causes training to fail entirely, as it ties anchors to their corresponding image regions [S1, unofficial].
*   **Performance Drop:** Removing the Voronoi loss $\mathcal{L}_{\text{vor}}$ causes a significant PSNR drop (2.51 dB) because Gaussians leave their anchor's cell, and the hierarchical search no longer retrieves true neighbors [S1, unofficial].
*   **Precision:** The allocation policy produces discrete integers; gradients are stopped during sampling (`sg(p)`) during training [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The decoding cost is $O(B \cdot K_{gs})$, scaling linearly with the Gaussian budget $B$, compared to $O(B^2)$ for global self-attention [S1, unofficial].
*   **Memory Complexity:** Peak memory scales linearly with $B$ [S1, unofficial].
*   **Performance:**
    *   At 2K Gaussians, RLSplat uses 9.6× less peak memory and runs 4.1× faster than F4 Splat while achieving higher PSNR [S1, unofficial].
    *   On ACID (B=8,192): PSNR 22.84 dB, SSIM 0.643, LPIPS 0.353 [S1, unofficial].
    *   On RE10K (8K Gaussians): Full-view PSNR 26.51 dB, compared to 23.42 dB for F4 Splat and 21.82 dB for EcoSplat [S1, unofficial].
*   **Strengths:** Inference cost (latency and memory) decreases linearly as $B$ is reduced. Allocates more Gaussians to high-frequency structures (e.g., thin stair balusters) and fewer to smooth areas, improving local and full-view PSNR [S1, unofficial].
*   **Limitations:** Requires reinforcement learning (GSPO) for training the allocation policy, which may be more complex to train than supervised methods [S1, unofficial].
*   **Usage:** Suitable for AR/VR, robotics, and digital content creation where resource budgets are limited [S1, unofficial].

## Background
RLSplat was proposed by Bae, Park, and Kim from KAIST [S1, unofficial]. It addresses the limitation of prior budget-controllable FF3DGS methods (EcoSplat, F4 Splat) which only control the output size but not the inference cost, as they predict dense candidates and prune them [S1, unofficial]. The method uses Group Sequence Policy Optimization (GSPO) for policy training [S1, unofficial].

## Sources
[S1] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting, https://arxiv.org/abs/2610.27712, fetched 2026-10-26 (unofficial)

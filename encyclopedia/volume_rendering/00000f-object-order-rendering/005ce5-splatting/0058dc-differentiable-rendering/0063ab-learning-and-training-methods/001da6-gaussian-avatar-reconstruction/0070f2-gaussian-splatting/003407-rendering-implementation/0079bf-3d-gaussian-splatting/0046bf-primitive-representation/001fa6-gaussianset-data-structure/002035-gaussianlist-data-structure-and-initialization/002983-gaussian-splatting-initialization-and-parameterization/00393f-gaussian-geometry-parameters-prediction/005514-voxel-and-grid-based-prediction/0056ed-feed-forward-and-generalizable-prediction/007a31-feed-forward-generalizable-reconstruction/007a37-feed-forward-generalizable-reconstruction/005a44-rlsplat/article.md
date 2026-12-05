# RLSplat

Also called: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting

## Overview
RLSplat is a resource-linear, budget-controllable feed-forward 3D Gaussian Splatting (FF3DGS) framework that ensures inference latency, peak memory, and representation size all decrease linearly as the target Gaussian budget $B$ is reduced [S1, unofficial]. Unlike prior budget-controllable methods (e.g., EcoSplat, F4 Splat) that predict a dense set of candidates and prune them—resulting in nearly constant inference costs regardless of the budget—RLSplat learns a Gaussian allocation policy to distribute exactly $B$ Gaussians across local scene regions from the start, followed by a resource-linear decoder that refines them via local cross-attention [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $V$ uncalibrated context images $\{I_i\}_{i=1}^V$ and a target integer Gaussian budget $B$ [S1, unofficial].
*   **Outputs:** A set of $B$ 3D Gaussians $\mathcal{G} = \{g_b\}_{b=1}^B$ and the context camera parameters $\{P_i\}_{i=1}^V$ [S1, unofficial]. Each Gaussian $g_b$ consists of a 3D center, opacity, scale, rotation, and color coefficients [S1, unofficial].

**Data Structures:**
1.  **Anchor Tokens:** The geometry backbone encodes the input images into $N$ anchor tokens $\{a_n\}_{n=1}^N$, each representing a local 3D region of the scene [S1, unofficial].
2.  **Allocation Vector:** A discrete allocation vector $\mathbf{k} \in \mathbb{Z}_{\ge 0}^N$ where $k_n$ is the number of Gaussians assigned to anchor $n$, such that $\sum_{n=1}^N k_n = B$ [S1, unofficial].
3.  **Gaussian Tokens:** Each anchor $n$ spawns $k_n$ Gaussian tokens [S1, unofficial]. The total number of Gaussian tokens is exactly $B$ [S1, unofficial].

**Parameters:**
*   $B$: Target Gaussian budget. Typical evaluation values are 2,048 (2K) and 64,000 (64K) [S1, unofficial]. On the ACID dataset (8 views), $B=8,192$ (1,024 per view) is used [S1, unofficial].
*   $K_{gs}$: Number of nearest Gaussian neighbors each token attends to during refinement. Default ablation value is 16. This can be changed at inference without retraining [S1, unofficial].
*   $K_{anc}$: Number of anchor neighbors used in the hierarchical neighbor search. Fixed value in ablations is 16 [S1, unofficial].
*   $C$: Number of rollouts (candidate allocations) drawn per training step for the Group Sequence Policy Optimization (GSPO) [S1, unofficial].

**Algorithm Steps:**

1.  **Geometry Encoding:** Given $\{I_i\}$ and $B$, a geometry backbone encodes the images into $N$ anchor tokens $\{a_n\}_{n=1}^N$ and predicts camera parameters $\{P_i\}_{i=1}^V$ [S1, unofficial].
2.  **Gaussian Allocation:** A policy $\pi_\psi$ assesses the local significance of each anchor (based on image features like texture complexity) to predict a discrete allocation $\mathbf{k}$ such that $\sum k_n = B$ [S1, unofficial]. This policy is trained using Group Sequence Policy Optimization (GSPO) [S1, unofficial].
    *   During training, $C$ candidate allocations $\mathbf{k}^{(c)} \sim \pi_{\text{old}} = \text{Mult}(B, \text{sg}(\mathbf{p}))$ are drawn, where $\text{sg}(\cdot)$ stops gradients [S1, unofficial].
    *   For each rollout, the representation $\mathcal{G}^{(c)}$ is generated, an image $\hat{I}^{(c)}$ is rendered at novel target views, and a reconstruction loss $\mathcal{L}_{\text{recon}}$ against ground truth $I$ is computed [S1, unofficial]. This loss serves as the reward signal [S1, unofficial].
3.  **Token Spawning:** Each anchor $n$ spawns $k_n$ Gaussian tokens [S1, unofficial].
4.  **Resource-Linear Decoding:**
    *   The decoder instantiates initial Gaussians from the tokens [S1, unofficial].
    *   It refines them via local cross-attention [S1, unofficial]. For each Gaussian token, the $K_{gs}$ nearest Gaussian neighbors are found using a hierarchical neighbor search [S1, unofficial].
    *   The decoding cost is $O(B \cdot K_{gs})$, scaling linearly with $B$, compared to global self-attention which costs $O(B^2)$ [S1, unofficial].
    *   The refinement module uses local cross-attention over these $K_{gs}$ neighbors [S1, unofficial]. The hierarchical search uses $K_{anc}$ anchor neighbors [S1, unofficial].
    *   Training includes a projection loss to tie an anchor’s Gaussians to the image region it was encoded from, and a Voronoi loss to ensure Gaussians stay within their anchor’s cell for correct neighbor retrieval [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rlsplat_forward(context_images, budget_B):
    # 1. Geometry Backbone
    # Encodes V images into N anchor tokens and predicts camera parameters
    anchor_tokens, camera_params = encode_images_to_anchors(context_images)
    N = len(anchor_tokens)

    # 2. Gaussian Allocation Policy
    # Predicts allocation proportions p, then samples discrete allocation k
    allocation_probs = predict_allocation_proportions(anchor_tokens)
    # Sample k ~ Mult(budget_B, probs) ensuring sum(k) == budget_B
    k = sample_multinomial_allocation(allocation_probs, budget_B)

    # 3. Token Spawning
    # Each anchor n spawns k[n] Gaussian tokens
    gaussian_tokens = []
    for n in range(N):
        for _ in range(k[n]):
            gaussian_tokens.append(clone_token(anchor_tokens[n]))

    # 4. Resource-Linear Decoder
    # Initialize Gaussian states from tokens
    gaussians = predict_initial_gaussian_states(gaussian_tokens)

    # Hierarchical Neighbor Search
    # Find Kgs nearest Gaussian neighbors for each Gaussian
    # Uses Kanc anchor neighbors for hierarchy
    Kgs = 16
    Kanc = 16
    neighbor_indices = find_hierarchical_neighbors(gaussians, Kgs, Kanc)

    # Local Cross-Attention Refinement
    # Each Gaussian attends to its Kgs neighbors
    refined_gaussians = refine_via_cross_attention(gaussians, neighbor_indices)

    return refined_gaussians, camera_params

# Standard operations defined for completeness
def encode_images_to_anchors(images):
    # Standard vision backbone (e.g., ViT/CNN) encoding images to anchor tokens and predicting cameras
    return [], []

def predict_allocation_proportions(anchors):
    # MLP head predicting softmax probabilities over anchors
    return []

def sample_multinomial_allocation(probs, budget):
    # Samples integer counts k summing to budget from probs
    return []

def clone_token(anchor):
    # Returns a copy of the anchor token
    return anchor.copy()

def predict_initial_gaussian_states(tokens):
    # Predicts 3D center, opacity, scale, rotation, color coefficients from tokens
    return []

def find_hierarchical_neighbors(gaussians, Kgs, Kanc):
    # Hierarchical search over anchor grid to retrieve Kgs nearest Gaussian indices
    return []

def refine_via_cross_attention(gaussians, neighbor_indices):
    # Local cross-attention refinement over retrieved neighbors
    return []
```

**Edge Cases and Pitfalls:**
*   **Training Failure:** Removing the projection loss causes training to fail entirely, as nothing ties an anchor’s Gaussians to the image region it was encoded from [S1, unofficial].
*   **Neighbor Retrieval:** Removing the Voronoi loss causes a significant PSNR drop (2.51 dB) because Gaussians leave their anchor’s cell, and the hierarchical search no longer retrieves their true neighbors [S1, unofficial].
*   **Refinement Importance:** Removing the local refinement module lowers PSNR by 0.96 dB, as each Gaussian is predicted from its own token alone and cannot be made consistent with its neighbors [S1, unofficial].

## Subtopics

### Gaussian Allocation Policy
A learned policy that distributes the budget $B$ across anchors based on local significance (e.g., texture complexity), concentrating capacity where fine geometric details require it [S1, unofficial]. It is trained using Group Sequence Policy Optimization (GSPO) [S1, unofficial].

### Resource-Linear Decoder
A decoding module that refines Gaussians via local cross-attention over $K_{gs}$ nearest neighbors found via hierarchical neighbor search, ensuring $O(B \cdot K_{gs})$ complexity [S1, unofficial].

## Operating characteristics
*   **Complexity:** The decoding cost is $O(B \cdot K_{gs})$, scaling linearly with the Gaussian budget $B$, compared to global self-attention which costs $O(B^2)$ [S1, unofficial]. Inference cost (latency and peak memory) scales linearly with $B$ [S1, unofficial].
*   **Performance:**
    *   At a budget of 2K Gaussians, RLSplat achieves higher PSNR than F4 Splat while using 9.6× less peak memory and running 4.1× faster [S1, unofficial].
    *   On ACID (B=8,192), RLSplat achieves PSNR 22.84 dB, SSIM 0.643, LPIPS 0.353 [S1, unofficial].
    *   On RE10K (8K Gaussians), RLSplat achieves full-view PSNR 26.51 dB, compared to 23.42 dB for F4 Splat and 21.82 dB for EcoSplat [S1, unofficial].
*   **Strengths:** Linear scaling of inference cost and memory with budget; better allocation of Gaussians to high-frequency structures (e.g., thin balusters) compared to uniform or pruning-based methods [S1, unofficial].
*   **Limitations:** Requires training with GSPO; relies on hierarchical neighbor search which may have overhead for very small $B$ or specific scene structures [S1, unofficial].
*   **Usage:** Suitable for applications requiring limited resource budgets, such as AR/VR, robotics, and digital content creation [S1, unofficial].

## Background
RLSplat was proposed by Bae, Park, and Kim from KAIST [S1, unofficial]. It addresses the limitation of prior budget-controllable FF3DGS methods (EcoSplat, F4 Splat) which predict a dense set of Gaussians and then prune or select, resulting in nearly constant latency and peak memory regardless of the budget [S1, unofficial]. RLSplat introduces a resource-linear approach where the number of Gaussians, inference latency, and peak memory all decrease linearly as the budget $B$ is reduced [S1, unofficial].

## Sources
[S1] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting, https://arxiv.org/abs/2610.27712, fetched 2026-10-26 (unofficial)

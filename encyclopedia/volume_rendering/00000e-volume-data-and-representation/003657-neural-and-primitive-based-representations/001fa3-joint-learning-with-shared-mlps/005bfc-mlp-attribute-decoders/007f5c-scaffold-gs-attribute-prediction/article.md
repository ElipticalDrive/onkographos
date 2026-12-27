# Scaffold-GS Attribute Prediction

Also called: Attribute Prediction (Scaffold-GS variant)

## Overview
Predicts attribute offsets for Gaussians using MLPs conditioned on anchor features, built upon the Scaffold-GS architecture [S1, unofficial]. It differs from standard Gaussian Splatting by decoupling base anchor attributes from anchor-feature modulation, allowing a single anchor to generate multiple Gaussians through replication and scaling [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Anchor feature vector $\mathbf{f}_{\text{ah}} \in \mathbb{R}^{F_{\text{dim}}}$, base semantic logits $\mathbf{o}_{\text{ah}} \in \mathbb{R}^{C_o}$, base gradient factor $k_{\text{ah}} \in \mathbb{R}$, and replication factor $M$ [S1, unofficial].
*   **Output:** Visible semantic logits $\mathbf{O}_{\text{vis}} \in \mathbb{R}^{M \times C_o}$ and visible gradient factors $k_{\text{vis}} \in \mathbb{R}^M$ [S1, unofficial].

**Data Structures:**
*   $\mathbf{f}_{\text{ah}}$: Feature vector associated with the anchor point [S1, unofficial].
*   $\mathbf{o}_{\text{ah}}$: Base semantic logits stored at the anchor [S1, unofficial].
*   $k_{\text{ah}}$: Base gradient factor stored at the anchor [S1, unofficial].
*   $\mathbf{MLP}_{\mathbf{o}}$: MLP branch mapping $\mathbb{R}^{F_{\text{dim}}} \to \mathbb{R}^{C_o}$ [S1, unofficial].
*   $\mathbf{MLP}_{\mathbf{k}}$: MLP branch mapping $\mathbb{R}^{F_{\text{dim}}} \to \mathbb{R}$ [S1, unofficial].

**Steps:**
1.  Compute the modulation vector by passing $\mathbf{f}_{\text{ah}}$ through two separate MLP branches:
    $$ \mathbf{m}_{\mathbf{o}} = \mathbf{MLP}_{\mathbf{o}}(\mathbf{f}_{\text{ah}}) $$
    $$ m_{\mathbf{k}} = \mathbf{MLP}_{\mathbf{k}}(\mathbf{f}_{\text{ah}}) $$
2.  Apply the sigmoid activation function $\sigma$ to bound the modulation values in $(0, 1)$:
    $$ \mathbf{w}_{\mathbf{o}} = \sigma(\mathbf{m}_{\mathbf{o}}) $$
    $$ w_{\mathbf{k}} = \sigma(m_{\mathbf{k}}) $$
3.  Replicate the base anchor attributes $M$ times:
    $$ \mathbf{O}_{\text{rep}} = \text{Repeat}(\mathbf{o}_{\text{ah}}, M) \in \mathbb{R}^{M \times C_o} $$
    $$ k_{\text{rep}} = \text{Repeat}(k_{\text{ah}}, M) \in \mathbb{R}^M $$
4.  Modulate the replicated attributes element-wise to produce the final outputs:
    $$ \mathbf{O}_{\text{vis}} = \mathbf{O}_{\text{rep}} \otimes \mathbf{w}_{\mathbf{o}} $$
    $$ k_{\text{vis}} = k_{\text{rep}} \otimes w_{\mathbf{k}} $$
    This matches the combined formulation: $\begin{bmatrix} \mathbf{O}_{\text{vis}} \\ k_{\text{vis}} \end{bmatrix} = \mathbf{Repeat}\left(\begin{bmatrix} \mathbf{O}_{\text{ah}} \\ k_{\text{ah}} \end{bmatrix}, M\right) \otimes \sigma \begin{bmatrix} \mathbf{MLP}_{\mathbf{o}}(\mathbf{f}_{\text{ah}}) \\ \mathbf{MLP}_{\mathbf{k}}(\mathbf{f}_{\text{ah}}) \end{bmatrix}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def predict_attributes(f_ah, o_ah, k_ah, M, MLP_o, MLP_k):
    # f_ah: (F_dim,), o_ah: (C_o,), k_ah: scalar, M: int
    mod_o = MLP_o(f_ah)          # (C_o,)
    mod_k = MLP_k(f_ah)          # ()
    mod = torch.sigmoid(torch.cat([mod_o, mod_k])) # (C_o+1,)
    anchor_attrs = torch.cat([o_ah, torch.tensor(k_ah)]) # (C_o+1,)
    repeated_attrs = torch.repeat_interleave(anchor_attrs, M) # (M*(C_o+1),)
    repeated_attrs = repeated_attrs.view(M, C_o + 1)
    vis_attrs = repeated_attrs * mod # (M, C_o+1)
    O_vis = vis_attrs[:, :C_o] # (M, C_o)
    k_vis = vis_attrs[:, C_o]  # (M,)
    return O_vis, k_vis
```

**Parameters:**
*   $M$: Replication factor. Typical value not given in the sources.
*   $F_{\text{dim}}$: Feature dimension for anchor input $\mathbf{f}_{\text{ah}}$. Not given in the sources.
*   $C_o$: Number of semantic channels. Not given in the sources.
*   $\sigma$: Sigmoid activation function [S1, unofficial].
*   $\otimes$: Element-wise multiplication [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The gradient factor $k$ is driven toward $1$ during optimization, as this state corresponds to the optimal optimization effect [S1, unofficial].
*   The replication factor $M$ determines the number of Gaussians generated per anchor. If $M$ is too large, memory usage increases linearly [G].

## Subtopics

### [LearnedUpdate](25602-learnedupdate.md)
LearnedUpdate is a neural module that predicts attribute offsets ($\delta r_k$) for 3D Gaussians by processing normalized gradients, previous updates, and fused features through a convolutional encoder and a Convolutional Gated Recurrent Unit (ConvGRU) [G]. It distinguishes itself from standard gradient descent by maintaining a learned hidden state that captures temporal dynamics of the optimization process, allowing for adaptive step sizes and momentum-like behavior specific to the geometry of the Gaussian attributes [G]. Choose it when optimization stability and adaptive learning rates are prioritized over direct gradient descent.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of anchors and the replication factor $M$, due to the MLP evaluation and replication steps [G].
*   **Memory Complexity:** Linear with respect to $M$, as $M$ Gaussians are generated per anchor [G].
*   **Strengths:** Enables multimodal rendering by allowing a single anchor to represent multiple semantic or visual modes through anchor-feature modulation [S1, unofficial].
*   **Limitations:** Requires pruning with a fixed interval $K_p = 3000$ iterations and threshold $T_k$ to remove Gaussians with $\|k - 1\|_1 > T_k$, resetting $k$ to $0.9$ to maintain update sustainability [S1, unofficial].

## Background
Developed within the UniGS framework for unified geometry-aware Gaussian splatting [S1, unofficial]. The method builds upon the Scaffold-GS architecture to support multimodal rendering by predicting attribute offsets for Gaussians using MLPs based on anchor features [S1, unofficial].

## Sources
[S1] UniGS: Unified Geometry-Aware Gaussian Splatting for Multimodal Rendering, https://doi.org/10.48550/arxiv.2510.12174, fetched 2026-11-03 (unofficial)

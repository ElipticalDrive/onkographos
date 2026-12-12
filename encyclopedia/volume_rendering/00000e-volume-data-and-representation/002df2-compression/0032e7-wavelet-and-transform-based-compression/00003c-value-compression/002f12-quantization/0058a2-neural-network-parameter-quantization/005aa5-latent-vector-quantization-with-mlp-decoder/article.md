# Latent Vector Quantization with MLP Decoder

Also called: Quantized Latent Encoding

## Overview
Latent Vector Quantization with MLP Decoder is a compression technique that encodes per-point attributes into a quantized latent vector using a Multi-Layer Perceptron (MLP) decoder, enabling efficient storage and reconstruction of Gaussian attributes [S1]. It sets itself apart from siblings like [Differentiable Quantization for Neural Fields](10195-differentiable-quantization-for-neural-fields.md) and [Neural Implicit Network Compression](10414-neural-implicit-network-compression.md) by avoiding complex decoders, learnable probability models, or Gumbel annealing, thereby minimizing runtime GPU memory overhead and training speed penalties [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussian attributes $A = \{p, s, r, c, o\}$, representing position, scale, rotation, color, and opacity [S1].
*   **Output:** A compressed representation consisting of integer latent vectors $\hat{q}$ and the parameters of the MLP decoder $D$ [S1].

**Data Structures:**
*   **Latent Vector ($q$):** An integer vector $q \in \mathbb{Z}^l$ of dimension $l$ [S1].
*   **Continuous Approximation ($\hat{q}$):** A float vector maintained during training to allow gradient flow [S1].
*   **Decoder ($D$):** An MLP function $D: \mathbb{Z}^l \rightarrow \mathbb{R}^k$ that maps the latent vector to the attribute space [S1].

**Steps:**
1.  **Initialization:** Initialize the MLP decoder $D$ and the latent vectors $q$ for each Gaussian point [S1].
2.  **Training (Forward Pass):**
    *   For each attribute, maintain a continuous approximation $\hat{q}$ of the integer latent vector $q$ [S1].
    *   Apply the Straight-Through Estimator (STE) to $\hat{q}$ to obtain the nearest integer representation for the decoder input [S1].
    *   Compute the attribute $a$ using the decoder:
        $$ a = D(STE(\hat{q})) $$
        where $STE(\hat{q}) = \text{round}(\hat{q})$ [S1].
3.  **Training (Backward Pass):**
    *   Compute the loss based on the rendered output and the ground truth [S1].
    *   Backpropagate gradients through the MLP decoder $D$ [S1].
    *   Pass gradients directly to $\hat{q}$ via the STE, bypassing the non-differentiable rounding operation [S1].
4.  **Latent Update:** Update $\hat{q}$ using standard optimization (e.g., Adam) to minimize the loss [S1].
5.  **Post-Training Compression:**
    *   Round the trained continuous approximations $\hat{q}$ to the nearest integer to obtain the final quantized vectors $q$ [S1].
    *   Apply entropy coding to the integer vectors $q$ for efficient storage [S1].
    *   Store the entropy-coded latents along with the MLP decoder parameters $D$ [S1].

**Parameters and Constraints:**
*   **Attribute Selection:** The attribute set $A = \{p, s, r, c, o\}$ is considered for quantization [S1]. However, base band color SH coefficients, scaling coefficients, and position vectors are **not** quantized because they are sensitive to initialization and cause large performance drops when quantized [S1].
*   **Decoder Complexity:** The decoder is kept lightweight to avoid overhead in runtime GPU memory and training speed [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The STE rounds $\hat{q}$ to the nearest integer during the forward pass but passes gradients directly to $\hat{q}$ during backpropagation [S1].
*   **Initialization Sensitivity:** Position, scale, and rotation are excluded from quantization due to sensitivity to initialization [S1].

## Subtopics

### Opacity Quantization
Opacity quantization is a specific application of this method where opacity coefficients are quantized to reduce memory footprint and improve optimization by preventing opacity saturation [S1]. Quantization acts as a soft regularizer, requiring more gradient updates to increase the opacity value from one quantization bin to the next higher bin, thus preventing opacity saturation [S1]. Without quantization, most points converge to opacity values of 0 or 1 due to large magnitude gradients; large positive gradients saturate opacity to 1, leading to artifacts in rasterization that are not removed [S1].

## Operating characteristics
*   **Memory:** Reduces memory required for storing each attribute vector by encoding them into integer latent vectors [S1].
*   **Performance:** Avoids the large overhead in runtime GPU memory and training speed associated with complex decoders, learnable probability models, or Gumbel annealing [S1].
*   **Quality:** Maintains reconstruction quality while reducing memory footprint [S1].
*   **Optimization:** Improves the optimization process for opacity, resulting in fewer artifacts in rendered views [S1].

## Background
This method is proposed in the EAGLES paper as a lightweight encoding scheme for 3D Gaussians [S1]. It addresses the high memory requirements of storing per-point attributes in 3D Gaussian Splatting by introducing a quantized latent representation decoded by an MLP [S1].

## Sources
[S1] EAGLES: Efficient Accelerated 3D Gaussians with Lightweight EncodingS, https://doi.org/10.1007/978-3-031-73036-8_4, fetched 2026-10-27

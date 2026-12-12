# Quantization-Aware Fine-Tuning

Also called: Fine-tuning with Quantization Simulation, K-means Quantization, QAT, Quantization-Aware Training with Layer-wise Non-Uniform Quantization

## Overview
Quantization-Aware Fine-Tuning (QAT) is a post-clustering optimization step designed to recover visual quality lost during the initial compression of neural scene representations [S2]. It addresses the information loss inherent in vector quantization or clustering by re-optimizing scene parameters under the constraint of reduced bit-rates [S2]. Unlike post-training quantization, which applies fixed rounding after training, QAT simulates quantization noise during the optimization process, allowing gradients to flow through the quantization operation to minimize reconstruction error [S2]. It sets itself apart from its sibling [Learned Bitwidth Quantization (LBQ)](16775-learned-bitwidth-quantization-lbq.md) by using fixed precision schemes (e.g., 8-bit or 16-bit) with learned centroids or min-max ranges, rather than learning the bitwidth itself [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-compressed scene representation (e.g., clustered Gaussian parameters or neural network weights) and a set of training images [S2].
*   **Outputs:** Optimized scene parameters stored at reduced precision (e.g., 8-bit or 16-bit) and associated metadata (min/max values or codewords) for reconstruction [S1, S2].

**Data Structures:**
*   **Scene Parameters:** Stored in full precision (32-bit float) during optimization [S2].
*   **Quantization Metadata:**
    *   For Min-Max quantization: Two 32-bit floats per parameter group representing the moving average minimum and maximum values [S2].
    *   For K-means/Codebook quantization: A list of $n$ centroids, each encoded as 32-bit floats [S1].
*   **Codebook Entries:** Separate codebooks for color features and Gaussian shape/appearance parameters [S2].

**Method Steps:**
1.  **Initialization:** Start with the parameters obtained from the clustering phase (e.g., K-means centroids for neural weights or clustered Gaussian attributes) [S1, S2].
2.  **Forward Pass Simulation:** For each parameter $p$, simulate quantization using a rounding operation. The simulation depends on the chosen scheme:
    *   *Min-Max Quantization:* Map $p$ to $[0, 1]$ using the moving average min/max, round to the target integer representation, and map back to the original range [S2].
    *   *Codebook Quantization:* Replace $p$ with the nearest centroid $\gamma_i^*$ from the pre-learned codebook [S1].
3.  **Rendering/Reconstruction:** Compute the rendered image or output using the quantized parameters [S2].
4.  **Loss Calculation:** Compute the reconstruction loss between the rendered output and the ground truth training image [S2].
5.  **Backward Pass:** Calculate gradients with respect to the *full-precision* parameters $p$. The gradient through the quantization operation is approximated using the Straight-Through Estimator (STE): the gradient is passed unchanged, ignoring the non-differentiable rounding/lookup operation [S2].
6.  **Parameter Update:** Update the full-precision parameters using an optimizer [S2].
7.  **Codebook/Layer Update:** If using codebook-based quantization, accumulate incoming gradients for codebook entries and update them to minimize reconstruction error [S2]. For neural networks using layer-wise quantization, fix the current layer's parameters to their learned codewords $\gamma_i^*$ and continue fine-tuning all consecutive layers [S1].
8.  **Final Storage:** After optimization, store the parameters at the target low precision (e.g., 8-bit) using the final min/max values or codewords [S2].

**Formulas:**
*   **Min-Max Quantization (Forward):**
    Let $p$ be the parameter, $p_{\min}$ and $p_{\max}$ be the moving average minimum and maximum values. Let $b$ be the number of bits.
    $$ q(p) = \text{round}\left( \frac{p - p_{\min}}{p_{\max} - p_{\min}} \times (2^b - 1) \right) $$
    The dequantized value is:
    $$ \hat{p} = q(p) \times \frac{p_{\max} - p_{\min}}{2^b - 1} + p_{\min} $$
    [S2]

*   **Codebook Quantization (Forward):**
    Given centroids $\gamma_i$, find the index $i^*$ minimizing distance:
    $$ i^* = \arg \min_i \| p - \gamma_i \| $$
    The quantized value is $\hat{p} = \gamma_{i^*}$ [S1].

*   **Codebook Update (Gradient Accumulation):**
    Gradients for codebook entries are accumulated and used to update the centroids [S2].

**Parameters:**
*   **Bit-depth:** 8-bit for all parameters except position (16-bit float) [S2]. 16-bit uniform quantization is used for the last decoding layer and bases $B$ [S1].
*   **Optimization Steps:** 5000 steps for Gaussian Splatting [S2]. 12 epochs for neural light field compression [S1].
*   **Learning Rate:** 0.01 for neural networks [S1].
*   **Codebook Size ($n$):** Pre-defined for each layer (neural networks) or set to 4096 for Gaussian parameters [S1, S2].
*   **Transmission Cost:** Codewords are transmitted at a cost of $n \times 32$ bits, with each codeword encoded using 32 bits [S1].

**Edge Cases and Pitfalls:**
*   **Last Layer Quantization:** Non-uniformly quantizing the last decoding layer of a neural network with a small number of centroids $n$ causes significant quality degradation; uniform 16-bit quantization is used instead [S1].
*   **Position Precision:** Reducing position precision below 16-bit float considerably decreases reconstruction quality in Gaussian Splatting [S2].
*   **Error Accumulation:** Simultaneously quantizing all layers in a neural network leads to error accumulation; layer-wise quantization (fixing previous layers) is required [S1].
*   **Activation Functions:** Quantization must be applied at specific points relative to activations:
    *   Opacity: After sigmoid activation [S2].
    *   Scale Factor: Before exponential activation [S2].
    *   Scaling/Rotation: Before normalization [S2].
    [S2]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quantization_aware_fine_tuning(params, training_images, optimizer, num_steps, scheme="min_max", bits=8):
    """
    Fine-tunes scene parameters using quantization-aware training.
    
    Args:
        params: Full-precision parameters (e.g., Gaussian attributes or NN weights).
        training_images: Ground truth images for reconstruction loss.
        optimizer: Optimizer instance (e.g., Adam).
        num_steps: Number of optimization steps.
        scheme: "min_max" or "codebook".
        bits: Target bit-width for quantization.
        
    Returns:
        Optimized params (full-precision during training, quantized for inference).
    """
    # Initialize metadata
    if scheme == "min_max":
        p_min = min(params)
        p_max = max(params)
        moving_avg_min = p_min
        moving_avg_max = p_max
    elif scheme == "codebook":
        centroids = initialize_codebook(params, n=4096) # [G] Standard k-means initialization

    for step in range(num_steps):
        optimizer.zero_grad()
        
        # 1. Simulate Quantization in Forward Pass
        if scheme == "min_max":
            denom = max(p_max - p_min, 1e-8)
            normalized = (params - p_min) / denom
            normalized = clamp(normalized, 0.0, 1.0)
            quantized_int = round(normalized * (2**bits - 1))
            quantized_params = quantized_int / (2**bits - 1) * denom + p_min
        elif scheme == "codebook":
            distances = compute_distance_matrix(params, centroids)
            indices = argmin(distances, axis=1)
            quantized_params = centroids[indices]

        # 2. Render/Reconstruct (scene-specific)
        rendered_image = render_scene(quantized_params) # [G] Scene-specific forward pass (e.g., splatting or neural evaluation)

        # 3. Compute Loss (scene-specific)
        loss = compute_loss(rendered_image, training_images[step % len(training_images)]) # [G] Standard reconstruction loss (e.g., L1/L2)

        # 4. Backward Pass (STE: gradients pass through quantization unchanged)
        loss.backward()

        # 5. Update Parameters
        optimizer.step()

        # 6. Update Codebook/Layers
        if scheme == "codebook":
            # Accumulate incoming gradients for codebook entries and update codebook parameters [S2]
            update_codebook(centroids, params, optimizer) # [G] Standard centroid update (e.g., EMA or gradient step)
        elif scheme == "layer_wise":
            # After quantizing current layer, fix parameters with learned codewords and continue fine-tuning consecutive layers [S1]
            params = fix_to_centroids(params, centroids) # [G] Replace params with nearest centroid indices

        # 7. Update Min/Max Moving Average
        if scheme == "min_max":
            moving_avg_min = 0.99 * moving_avg_min + 0.01 * min(params)
            moving_avg_max = 0.99 * moving_avg_max + 0.01 * max(params)
            p_min = moving_avg_min
            p_max = moving_avg_max

    return params
```

## Subtopics

### [JointRF Training Procedure](11657-jointrf-training-procedure.md)
JointRF Training is a differentiable optimization method for dynamic neural radiance fields (NeRFs) that jointly optimizes scene representation and compression. It addresses high memory consumption in dynamic scenes by training a model to produce quantized feature grids with a minimal rate-distortion trade-off. It sets itself apart from methods that treat compression and representation as independent steps by integrating an entropy model into the forward pass, allowing end-to-end gradient propagation through quantization simulation.

### [Sparsity-promoting Fine-tuning](18685-sparsity-promoting-fine-tuning.md)
Sparsity-promoting fine-tuning is a post-training optimization stage applied to 3D Gaussian Splatting (3DGS) models before transform coding to improve energy compaction in the transform domain and enhance rate-distortion performance. It distinguishes itself from standard quantization-aware fine-tuning by explicitly penalizing large-magnitude transform coefficients, thereby guiding the model toward spatially coherent representations that compress more efficiently without sacrificing visual quality.

### [VC-INR Quantisation Training](19815-vc-inr-quantisation-training.md)
VC-INR Quantisation Training is the second stage of the VC-INR pipeline, designed to compress the latent modulation parameters of an Implicit Neural Representation (INR) by optimizing them for a target bit-rate. It differs from its sibling methods by explicitly modeling the quantization noise as a continuous uniform distribution during training, rather than using deterministic rounding, which allows for better exploration of the rate-distortion trade-off.

## Operating characteristics
*   **Time Complexity:** The fine-tuning step adds significant training time. For 3D Gaussian Splatting, it requires 5000 optimization steps [S2]. For neural networks, it involves multiple epochs (e.g., 12 epochs) with layer-wise quantization loops [S1].
*   **Memory Complexity:** Requires storing full-precision parameters during optimization and metadata (min/max or codebooks) for reconstruction. The codebook size $n$ adds $n \times 32$ bits per layer for neural networks [S1].
*   **Performance:** Recovers significant quality loss from clustering. For 3D Gaussian Splatting, it enables real-time rendering on low-end devices by reducing memory bandwidth requirements [S2].
*   **Strengths:** Simple to implement (STE); effective at recovering details lost in clustering; flexible bit-depths per parameter type [S2].
*   **Limitations:** Requires access to training images; sensitive to the choice of bit-depth and quantization scheme; layer-wise quantization in deep networks can be complex to manage [S1].
*   **When to Use:** When initial clustering/vector quantization causes visible artifacts and training data is available for re-optimization [S2].
*   **When Not to Use:** When training data is unavailable (use post-training quantization instead) or when computational resources for fine-tuning are limited [S2].

## Background
Quantization-Aware Fine-Tuning originated in the context of neural network compression, where it was used to mitigate the accuracy drop from post-training quantization [S2]. It has been adapted for neural field compression, including light field compression [S1] and 3D Gaussian Splatting [S2]. In 3D Gaussian Splatting, it was introduced as a key step in compressed rendering pipelines to allow real-time novel view synthesis on low-end devices by reducing memory bandwidth [S2].

## Sources
[S1] Learning Kernel-Modulated Neural Representation for Efficient Light Field Compression, https://hal.science/hal-04627349v1, fetched 2026-10-26
[S2] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26

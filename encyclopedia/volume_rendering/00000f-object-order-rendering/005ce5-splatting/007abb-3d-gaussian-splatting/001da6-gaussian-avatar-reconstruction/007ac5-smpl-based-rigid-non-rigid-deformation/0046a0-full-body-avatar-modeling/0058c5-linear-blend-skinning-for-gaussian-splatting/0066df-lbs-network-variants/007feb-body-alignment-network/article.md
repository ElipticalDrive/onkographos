# Body Alignment Network
## Overview
The Body Alignment Network (BAN) resolves the ill-posed mapping in head avatar animation where body regions are underspecified by expression codes, causing the animation network to average conflicting appearances and produce temporal jitter [S1, unofficial]. It composites supervision targets in a shared UV-aligned latent space, extracting facial expression from the target image and body appearance from a reference image, thereby providing a consistent training signal that prevents flicker and avoids the seam artifacts associated with spatial blending [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Reference image $I_{ref}$ and target image $I_{GT}$ captured at the same viewpoint [S1, unofficial].
*   **Outputs:** Aligned Gaussian UV map $A$ [S1, unofficial].

**Data Structures**
*   **Latent Space:** The encoder $H_E$ maps images to a latent space of resolution $32 \times 32$ with 512 channels per image [S1, unofficial].
*   **Network Input:** Concatenated latents $[Z_{ref}, Z_{GT}] \in \mathbb{R}^{32 \times 32 \times 1024}$, where $Z_{ref} = H_E(I_{ref})$ and $Z_{GT} = H_E(I_{GT})$ [S1, unofficial].
*   **Network Output:** A 1024-channel tensor split channel-wise into blending weights $m \in \mathbb{R}^{32 \times 32 \times 512}$ and correction term $\delta_a \in \mathbb{R}^{32 \times 32 \times 512}$ [S1, unofficial].
*   **Decoder:** A frozen decoder $H_D$ that maps the aligned latent back to the Gaussian UV map space [S1, unofficial].

**Algorithm Steps**
1.  **Encode:** Compute latents for the reference and target images: $Z_{ref} = H_E(I_{ref})$ and $Z_{GT} = H_E(I_{GT})$ [S1, unofficial].
2.  **Concatenate:** Form the input tensor for the blending network: $Z_{in} = [Z_{ref}, Z_{GT}]$ [S1, unofficial].
3.  **Predict Weights:** Pass $Z_{in}$ through a 6-layer convolutional network to predict $m$ and $\delta_a$ [S1, unofficial]. The final convolution layer is zero-initialized, ensuring the network starts at a 50/50 average of the inputs [S1, unofficial].
4.  **Compute Aligned Latent:** Calculate the aligned latent $A_\ell$ using the sigmoid of the blending weights and the correction term: $A_\ell = \sigma(m) \odot Z_{GT} + (1 - \sigma(m)) \odot Z_{ref} + \delta_a$, where $\sigma(\cdot)$ is the element-wise sigmoid function and $\odot$ denotes element-wise multiplication [S1, unofficial].
5.  **Decode:** Generate the aligned Gaussian UV map $A$ using the frozen decoder: $A = H_D(A_\ell)$ [S1, unofficial].
6.  **Supervision during Animation Training:** During the training of the subsequent animation network, the raw target image $I_{GT}$ is replaced by the rendering of the aligned map $A$ at the same viewpoint [S1, unofficial]. This provides a consistent supervision signal that aligns the body with the reference while preserving the target's facial expression [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def body_alignment_network(I_ref, I_GT, encoder, blending_net, decoder):
    """
    Computes the aligned Gaussian UV map A by aligning body appearance 
    from I_ref with facial expression from I_GT in latent space.
    
    Args:
        I_ref: Reference image tensor.
        I_GT: Target image tensor.
        encoder: Function H_E mapping image to 512-channel latent.
        blending_net: 6-layer conv net predicting m and delta_a.
        decoder: Frozen function H_D mapping latent to Gaussian UV map.
        
    Returns:
        A: Aligned Gaussian UV map.
    """
    # 1. Encode images to 512-channel latents
    Z_ref = encoder(I_ref)  # Shape: [32, 32, 512]
    Z_GT = encoder(I_GT)    # Shape: [32, 32, 512]
    
    # 2. Concatenate along channel dimension to form 1024-channel input
    Z_in = concatenate([Z_ref, Z_GT], axis=-1)  # Shape: [32, 32, 1024]
    
    # 3. Predict blending weights and correction term
    # Output shape: [32, 32, 1024], split into m (512) and delta_a (512)
    output = blending_net(Z_in)
    
    m = output[:, :, :512]
    delta_a = output[:, :, 512:]
    
    # 4. Compute aligned latent
    # sigma(m) is element-wise sigmoid, shape: [32, 32, 512]
    sigma_m = sigmoid(m)
    
    # Element-wise blending and correction
    A_l = sigma_m * Z_GT + (1 - sigma_m) * Z_ref + delta_a
    
    # 5. Decode to aligned Gaussian UV map
    A = decoder(A_l)
    
    return A
```

**Parameters**
*   **Loss Weights:** L1 = 1.0, LPIPS = 10.0, Adversarial = 0.25 [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
*   **Learning Rate:** $5 \times 10^{-5}$ [S1, unofficial].
*   **Batch Size:** 16 [S1, unofficial].
*   **Iterations:** 20,000 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Seams and Lighting Mismatches:** Image-space compositing introduces visible seams and lighting inconsistencies [S1, unofficial]. BAN operates in latent space, keeping the aligned latent on the decoder's data manifold, which ensures that any blended latent decodes to a plausible Gaussian head [S1, unofficial].
*   **Chin Distortion:** Frozen-body blending methods suffer from trade-offs: narrow blending ramps cause seams at the neck, while wide ramps distort the chin shape and reduce expression fidelity [S1, unofficial]. BAN avoids this by predicting a single consistent Gaussian UV map without blending boundaries [S1, unofficial].
*   **Temporal Jitter:** Without BAN, the animation network averages over conflicting body appearances from different target frames, leading to temporal flicker [S1, unofficial]. BAN removes this ambiguity by aligning the body to the reference image [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The BAN is a 6-layer convolutional network operating at $32 \times 32$ resolution [S1, unofficial]. It is trained separately and frozen when producing supervision targets, adding negligible overhead to the inference pipeline of the animation network [S1, unofficial].
*   **Performance:** The method achieves state-of-the-art quality on the Ava-256 benchmark and runs up to 13× faster on an A100 GPU with 8× fewer Gaussians compared to prior methods [S1, unofficial].
*   **Strengths:** Eliminates temporal jitter in body regions, avoids seam artifacts and chin distortion associated with spatial blending, and maintains expression fidelity [S1, unofficial].
*   **Limitations:** Requires a reference image with consistent body appearance and relies on a frozen decoder, so alignment quality is bounded by the decoder's capacity [S1, unofficial].

## Background
The Body Alignment Network was introduced in the GHARP (Gaussian Head Animation from Large-scale Reconstruction Prior) framework [S1, unofficial]. It addresses the specific challenge of animating head avatars where body regions are not explained by the facial expression code, leading to ill-posed mappings and temporal instability [S1, unofficial]. The method was developed to enable real-time, animation-focused head avatars with decoupled identity and animation networks [S1, unofficial].

## Sources
[S1] GHARP: Real-time Gaussian Head Animation from Large-scale Reconstruction Prior, https://arxiv.org/abs/2610.10945, fetched 2026-11-04 (unofficial)

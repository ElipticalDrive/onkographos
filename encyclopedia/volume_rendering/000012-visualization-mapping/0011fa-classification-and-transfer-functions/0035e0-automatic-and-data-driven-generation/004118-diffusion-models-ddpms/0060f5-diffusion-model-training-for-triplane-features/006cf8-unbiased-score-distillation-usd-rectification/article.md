# Unbiased Score Distillation (USD) Rectification

Also called: CF Rectification, CRF Rectification, Zero-1-to-3 Rectification

## Overview
Unbiased Score Distillation (USD) Rectification corrects unconditional noise bias in diffusion models for novel view synthesis by combining unconditional noise prediction from a base model with conditional noise prediction from a fine-tuned model [S1]. This approach generates novel views more consistent with the input while preserving original style and geometric details, outperforming Zero-1-to-3 on in-the-wild inputs [S1].

## How it works
**Inputs and Outputs:**
*   $\mathbf{z}_t$: Latent representation at timestep $t$ [S1].
*   $c_I$: Image condition (e.g., input view) [S1].
*   $cP$: Prompt condition (text prompt) [S1].
*   $c$: Combined condition (image and/or prompt) [S1].
*   $\mathcal{O}$: Object/unconditional state (empty conditions) [S1].
*   $\epsilon_{\phi}$: Noise predictor of the fine-tuned model [S1].
*   $\epsilon_{\psi}$: Noise predictor of the base model [S1].
*   $\omega$: Weight parameter for balancing predictions [S1].
*   Outputs: $\epsilon^{\text{CF}}$ (CF rectified noise) and $\epsilon^{\text{CRF}}$ (CRF rectified noise) [S1].

**Data Structures:**
*   Latent $\mathbf{z}_t$: Tensor of shape determined by the diffusion model's latent space (e.g., $4 \times H/8 \times W/8$ for SD) [G].
*   Conditions $c_I, cP$: Encoded embeddings (e.g., CLIP text embeddings, image embeddings) [G].
*   Noise predictions $\epsilon$: Tensors of the same shape as $\mathbf{z}_t$ [G].

**Numbered Steps:**
1. Compute the conditional noise prediction from the fine-tuned model using the provided conditions [S1].
2. Compute the unconditional noise prediction from the appropriate model using empty/unconditional conditions [S1].
3. Calculate the difference between the conditional and unconditional predictions [S1].
4. Multiply the difference by the weight parameter $\omega$ [S1].
5. Add the weighted difference back to the unconditional prediction to obtain the final rectified noise [S1].

**Formulas:**
*   **CF Rectification:**
    $$ \epsilon_{\phi}^{\text{CF}}(\mathbf{z}_{t}, c_I, cP) = \omega[\epsilon_{\phi}(\mathbf{z}_{t}, c_I, cP) - \epsilon_{\phi}(\mathbf{z}_{t}, \emptyset, \emptyset)] + \epsilon_{\phi}(\mathbf{z}_{t}, \emptyset, \emptyset) $$
    where $\epsilon_{\phi}$ is the noise predictor, $\mathbf{z}_{t}$ is the latent at timestep $t$, $c_I$ is the image condition, $cP$ is the prompt condition, $\emptyset$ denotes empty/unconditional conditions, and $\omega$ is a weight [S1].
*   **CRF Rectification:**
    $$ \epsilon_{\phi, \psi}^{\text{CRF}}(\mathbf{z}_t, c) = \omega \left[ \epsilon_{\phi}(\mathbf{z}_t, c) - \epsilon_{\psi}(\mathbf{z}_t, \mathcal{O}) \right] + \epsilon_{\psi}(\mathbf{z}_t, \mathcal{O}) $$
    where $\epsilon_{\phi}$ is the fine-tuned model, $\epsilon_{\psi}$ is the base model, $c$ is the condition, and $\mathcal{O}$ represents the object/unconditional state [S1].

**Parameters:**
*   $\omega$: Weight parameter used to balance the conditional and unconditional noise predictions. Typical value not explicitly stated in the sources [S1].

**Edge Cases and Pitfalls:**
*   Precision: Large $\omega$ values can amplify numerical noise in the difference term; standard FP16/BF16 training requires gradient clipping or mixed-precision safeguards [G].
*   Boundaries: Empty conditions must strictly match the model's expected input format (e.g., null text tokens, masked image channels) to avoid latent space misalignment [G].
*   Degenerate input: If $c_I$ or $cP$ are missing, the method defaults to unconditional prediction, yielding no rectification benefit [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cf_rectification(z_t, c_I, cP, c_uncond, epsilon_phi, omega):
    """
    Computes CF Rectified noise prediction.
    
    Args:
        z_t: Latent at timestep t.
        c_I: Image condition.
        cP: Prompt condition.
        c_uncond: Empty/unconditional condition tensor corresponding to \emptyset.
        epsilon_phi: Function representing the fine-tuned model's noise predictor.
        omega: Weight parameter.
        
    Returns:
        Rectified noise prediction.
    """
    # Step 1: Conditional prediction from fine-tuned model
    epsilon_cond = epsilon_phi(z_t, c_I, cP)
    
    # Step 2: Unconditional prediction from fine-tuned model
    epsilon_uncond = epsilon_phi(z_t, c_uncond, c_uncond)
    
    # Steps 3-5: Apply formula
    rectified_noise = omega * (epsilon_cond - epsilon_uncond) + epsilon_uncond
    
    return rectified_noise

def crf_rectification(z_t, c, c_uncond, epsilon_phi, epsilon_psi, omega):
    """
    Computes CRF Rectified noise prediction.
    
    Args:
        z_t: Latent at timestep t.
        c: Combined condition.
        c_uncond: Empty/unconditional condition tensor corresponding to \mathcal{O}.
        epsilon_phi: Function representing the fine-tuned model's noise predictor.
        epsilon_psi: Function representing the base model's noise predictor.
        omega: Weight parameter.
        
    Returns:
        Rectified noise prediction.
    """
    # Step 1: Conditional prediction from fine-tuned model
    epsilon_cond = epsilon_phi(z_t, c)
    
    # Step 2: Unconditional prediction from base model
    epsilon_uncond = epsilon_psi(z_t, c_uncond)
    
    # Steps 3-5: Apply formula
    rectified_noise = omega * (epsilon_cond - epsilon_uncond) + epsilon_uncond
    
    return rectified_noise
```

## Operating characteristics
*   **Time Complexity:** Requires two noise predictions per step for CF (conditional and unconditional from the same model) or one from each model for CRF [G].
*   **Memory Complexity:** Requires access to the fine-tuned model $\epsilon_{\phi}$ and, for CRF, the base model $\epsilon_{\psi}$ [G].
*   **Performance:** Generates novel views more consistent with the input view while preserving original style and geometric details, outperforming Zero-1-to-3 on in-the-wild inputs [S1].
*   **Strengths:** Improves view consistency and geometric detail preservation in novel view synthesis [S1].
*   **Limitations:** Increased computational cost due to multiple model evaluations; CRF requires access to both fine-tuned and base models [G].
*   **When to use:** High-quality novel view synthesis from in-the-wild images where input consistency and style/geometric preservation are critical [S1].
*   **When not to use:** Computational resources are limited and standard guidance suffices [G].

## Background
Proposed in "Optimized View and Geometry Distillation from Multi-view Diffuser" to address unconditional noise bias in models like Zero-1-to-3 for novel view synthesis [S1]. Evaluated against One-2-3-45++, Wonder3D, and SyncDreamer [S1].

## Sources
[S1] Optimized View and Geometry Distillation from Multi-view Diffuser, https://arxiv.org/abs/2312.06198v4, fetched 2026-10-27

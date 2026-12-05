# Appearance Regularization

Also called: CNN/GAN Regularization, InfoNeRF Entropy, RegNeRF Colour

## Overview
Appearance regularization is a technique that encourages rendered images to appear correct by augmenting the primary photometric loss with a learned appearance prior [S1]. It addresses unstructured artifacts that persist despite low photometric error [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A batch of rendered images $\mathbf{I}_{\text{render}}$ and a pre-trained discriminator network $D$ (typically a CNN or GAN discriminator) [G].
*   **Output:** A scalar regularization loss $\mathcal{L}_{\text{app}}$ added to the total training loss [G].

**Data Structures:**
*   **Discriminator $D$:** A convolutional neural network trained to classify images as real or synthetic [G].

**Method Steps:**
1.  **Render:** Generate images $\mathbf{I}_{\text{render}}$ from the current radiance field using current camera poses and view directions [G].
2.  **Discriminate:** Pass $\mathbf{I}_{\text{render}}$ through the pre-trained discriminator $D$ [G].
3.  **Compute Loss:** Calculate the adversarial loss to encourage the discriminator to classify the rendered images as real [G].

**Formulas:**
The total loss is augmented as:
$$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{photo}} + \lambda_{\text{app}} \mathcal{L}_{\text{app}} $$
where $\mathcal{L}_{\text{app}}$ is the appearance regularization term [S1].

The appearance loss is computed by passing the rendered images through the discriminator and applying a standard adversarial loss function:
$$ \mathcal{L}_{\text{app}} = \ell(D(\mathbf{I}_{\text{render}}), 1) $$
where $\ell$ is a loss function such as binary cross-entropy or least-squares, and $1$ denotes the target label for real images [G].

**Parameters:**
*   $\lambda_{\text{app}}$: Weight for the appearance loss. Not given in the sources.

**Edge Cases and Pitfalls:**
*   Specific implementation details, training dynamics, and numerical stability considerations are not given in the sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_appearance_loss(rendered_images, discriminator):
    # Pass rendered images through the pre-trained discriminator
    discriminator_output = discriminator.forward(rendered_images)
    # Compute adversarial loss
    # The sources do not specify the exact loss formulation or training dynamics [G].
    # Standard practice minimizes the distance between discriminator output and 1.0
    target_label = 1.0
    squared_diff = [(out - target_label) ** 2 for out in discriminator_output]
    loss = sum(squared_diff) / len(squared_diff)
    return loss
```

## Subtopics

### RegNeRF Colour
Uses a trained CNN or GAN discriminator to enforce appearance correctness [S1]. It is chosen when perceptual realism is prioritized over strict photometric error [G].

### InfoNeRF Entropy
Uses an entropy-based measure to encourage appearance consistency [S1]. It is chosen when information-theoretic constraints are preferred over adversarial training [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
This technique originates from applying generative adversarial networks to inverse graphics and was adapted for radiance field optimization [S1]. It is prominently featured in RegNeRF (as "Colour") and discussed in the context of InfoNeRF (as "Entropy") [S1].

## Sources
[S1] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26

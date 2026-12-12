# Concatenation Conditioning

Also called: Latent Code Concatenation

## Overview
Concatenation Conditioning is a method for injecting instance-specific latent codes into a Neural Field decoder by appending the code to the input features (e.g., spatial coordinates or a transfer function descriptor) before the first network layer [S1][S2, unofficial]. It solves the problem of how to condition a shared neural field on a specific data instance without altering the decoder's core parameters [S2, unofficial]. It differs from [HyperNetwork Conditioning](12585-hypernetwork-conditioning.md) by keeping the decoder weights static and from [Global Conditioning](12589-global-conditioning.md) by relying on the network's internal feature propagation rather than explicit modulation layers [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A spatial coordinate $x \in \mathbb{R}^3$ (and optionally a viewing direction $d \in \mathbb{R}^3$); a latent code $z_i \in \mathbb{R}^D$ associated with instance $i$ [S1][S2, unofficial].
*   **Output:** Volumetric illumination or ambient occlusion predicted by the decoder $f_\theta$ [S1].

**Data Structures:**
*   **Latent Code ($z_i$):** A fixed-size vector. In the primary implementation, $D=512$ [S1].
*   **Input Tensor:** The concatenation of the coordinate/feature vector and the latent code [S2, unofficial].

**Steps:**
1.  **Encode:** Process the input volume (or instance data) through an encoder network to extract the latent vector $z_i$ [S1].
2.  **Concatenate:** Append $z_i$ to the input feature vector (e.g., coordinates $x$, direction $d$, or a transfer function descriptor) to form the concatenated input tensor $x_{cat}$ [S1][S2, unofficial].
    $$ x_{cat} = [x; z_i] \quad \text{or} \quad x_{cat} = [x; d; z_i] \quad \text{or} \quad x_{cat} = [\text{TF}; z_i] $$
3.  **Decode:** Feed $x_{cat}$ into the shared neural field decoder $f_\theta$ [S1][S2, unofficial].
4.  **Propagate:** The decoder processes $x_{cat}$ through subsequent layers [S2, unofficial]. Note that only the first layer directly receives $z_i$; subsequent layers operate on internal feature representations derived from $x_{cat}$ [S2, unofficial].

**Pitfalls:**
*   **Information Bottleneck:** Since only the first layer directly incorporates the condition, the network must distinguish between samples based on the input alone. The remaining layers rely on internal feature representations, which may require a larger network capacity to propagate the condition effectively [S2, unofficial].
*   **Re-execution Cost:** When the conditioning signal changes (e.g., a Transfer Function update), the TF extractor and the decoder must be re-executed. However, the compressed volume representation from the encoder remains constant, offering an inference advantage over methods that re-encode the volume [S1].

## Subtopics

### [Layered Latent Motion Conditioning](20989-layered-latent-motion-conditioning.md)
Embeds explicit motion representations into the latent space of a style-based generative model to control dynamic synthesis while maintaining 3D-awareness and identity consistency. It differs from simple concatenation by injecting motion features into every layer via summation with style vectors, which accelerates convergence of motion reconstruction losses.

## Operating characteristics
*   **Complexity:** Time complexity is dominated by the forward pass of the decoder, which is linear in the number of layers and neurons. Memory complexity is low as no additional weights are stored per instance (unlike HyperNetworks) [S2, unofficial].
*   **Performance:** Proven useful in conditional generative modeling for volumetric illumination [S1].
*   **Strengths:** Simple to implement; efficient inference when the latent code is pre-computed [S1][S2, unofficial].
*   **Limitations:** May struggle to propagate complex conditions through deep networks compared to modulation-based methods [S2, unofficial].

## Background
Originated in the context of conditional generative modeling for volumetric data, specifically for predicting volumetric ambient occlusion conditioned on transfer functions [S1]. The approach leverages the standard practice of concatenating conditioning vectors in generative networks [S1].

## Sources
[S1] Deep Volumetric Ambient Occlusion, https://arxiv.org/abs/2008.08345v2, fetched 2026-10-26
[S2] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)

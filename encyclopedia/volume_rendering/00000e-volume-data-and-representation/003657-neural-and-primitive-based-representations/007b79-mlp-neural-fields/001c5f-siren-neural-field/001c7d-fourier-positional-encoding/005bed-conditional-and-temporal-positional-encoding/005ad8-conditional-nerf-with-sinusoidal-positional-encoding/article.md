# Conditional NeRF with Sinusoidal Positional Encoding


## Overview
Conditional NeRF is a neural radiance field formulation that maps spatial position, view direction, and latent codes representing shape or appearance to volumetric density and view-dependent color [S1]. It solves the problem of generating or manipulating 3D scenes conditioned on external inputs, such as text prompts, by using a multi-layer perceptron (MLP) to predict radiance fields [S1]. What sets it apart from standard NeRF is the explicit conditioning on latent codes $z_s$ (shape) and $z_a$ (appearance) concatenated with sinusoidally encoded inputs, enabling text-driven manipulation of both geometry and material properties [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Spatial position $x = (x, y, z)$, view direction $v = (\phi, \theta)$, initial shape code $z_{s0}$, initial appearance code $z_{a0}$, and a text prompt $t$ [S1].
*   **Outputs:** Volumetric density $\sigma$ and view-dependent radiance $c = (r, g, b)$ [S1].

**Data Structures:**
*   **Latent Codes:** $z_s$ and $z_a$ are vectors updated by mappers based on text embeddings [S1].
*   **Positional Encoding:** $\Gamma(p)$ projects each coordinate $p$ of vector $p$ to a high-dimensional space $\mathbb{R}^{2m}$ [S1].

**Positional Encoding Function:**
The sinusoidal positional encoding function $\gamma(\cdot): \mathbb{R} \rightarrow \mathbb{R}^{2m}$ is defined per dimension $k$ as [S1]:
$$
\gamma(p)_k = \begin{cases} 
\sin(2^k \pi p), & \text{if } k \text{ is even} \\
\cos(2^k \pi p), & \text{if } k \text{ is odd}
\end{cases}
$$
The full encoding for a vector $p$ is $\Gamma(p) = [\gamma(p) \mid p \in p]$ [S1].

**Deformation Network:**
To enable text-driven manipulation, a deformation network updates the positional encoding [S1]. The deformed positional encoding $\gamma^*$ combines the original encoding $\gamma(p)$ with a displacement $\Delta p$ [S1]:
$$
\gamma^*(p, \Delta p)_k = \gamma(p)_k + \tanh(\Delta p_k)
$$
where $p$ and $\Delta p$ belong to the same axis [S1]. The hyperbolic tangent function $\tanh(\cdot)$ constrains displacements $\Delta p$ to the range $[-1, 1]$ to avoid poor local minima caused by large motions and increase training robustness [S1].

**Conditional Mapping:**
The core conditional NeRF formulation $F_{\theta_0}(\cdot)$ maps the encoded inputs and latent codes to color and density [S1]:
$$
F_{\theta_0}(x, v, z_s, z_a) : \Gamma(x) \oplus z_s, \Gamma(v) \oplus z_a \rightarrow (c, \sigma)
$$
where $\oplus$ is the concatenation operator [S1].

**Text-Driven Update:**
To avoid optimizing latent codes per sample, a feed-forward approach updates codes from a text prompt $t$ using a shape encoder $E_t$ and mappers $M_s, M_a$ [S1]:
$$
z_s = M_s(E_t(t)) + z_{s0}
$$
$$
z_a = M_a(E_t(t)) + z_{a0}
$$
[S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sinusoidal_encoding(p, m):
    """Computes gamma(p) of size 2m for a scalar coordinate p."""
    encoded = []
    for k in range(2 * m):
        freq = 2 ** k
        angle = freq * math.pi * p
        if k % 2 == 0:
            encoded.append(math.sin(angle))
        else:
            encoded.append(math.cos(angle))
    return encoded

def encode_position(coords, m):
    """Computes Gamma(p) by applying sinusoidal_encoding to each coordinate."""
    full_encoding = []
    for coord in coords:
        full_encoding.extend(sinusoidal_encoding(coord, m))
    return full_encoding

def deform_encoding(coords, delta_p, m):
    """Computes gamma*(p, delta_p) = gamma(p) + tanh(delta_p)."""
    base = encode_position(coords, m)
    deformed = []
    for k in range(2 * len(coords) * m):
        deformed.append(base[k] + math.tanh(delta_p[k]))
    return deformed

def conditional_nerf_forward(x, v, z_s0, z_a0, text_prompt,
                             text_encoder, shape_mapper, appearance_mapper,
                             deformation_network, nerf_mlp, m):
    """Forward pass for Conditional NeRF with text-driven manipulation."""
    # 1. Update latent codes from text prompt
    text_emb = text_encoder(text_prompt)
    z_s = shape_mapper(text_emb) + z_s0
    z_a = appearance_mapper(text_emb) + z_a0

    # 2. Compute deformed positional encoding for position
    # Deformation network uses the shape code to deform the global volume field
    delta_p = deformation_network(z_s)
    enc_x = deform_encoding(x, delta_p, m)

    # 3. Compute standard positional encoding for view direction
    enc_v = encode_position(v, m)

    # 4. Concatenate with latent codes
    input_pos = enc_x + z_s
    input_view = enc_v + z_a

    # 5. Predict density and color
    # The MLP processes the concatenated feature vectors
    combined = input_pos + input_view
    output = nerf_mlp(combined)
    sigma = output[0]
    c = output[1:]
    return sigma, c
```

**Edge Cases and Pitfalls:**
*   **Large Motions:** Large displacements in the deformation network can cause poor local minima [S1]. The $\tanh$ constraint on $\Delta p$ is critical to keep displacements in $[-1, 1]$ [S1].
*   **Optimization Cost:** Optimizing latent codes for each target sample is time-consuming and versatile [S1]. The feed-forward text-mapper approach avoids this [S1].

## Subtopics

### Face Prior Model (Conditional NeRF)
A conditional neural radiance field $F_\theta$ trained as an auto-decoder, predicting color $\hat{c} = F_\theta(r, w)$ given a ray $r$ and a latent identity code $w$ [S2]. It uses integrated positional encodings $\tilde{\gamma}_x$ for the point input and standard positional encoding $\gamma_v$ for the view direction (without integration) [S2]. The architecture is based on MipNeRF360 with two MLPs: a proposal network (predicts density only) and a NeRF MLP (predicts density and color) [S2]. Both MLPs take the encoded point $\tilde{\gamma}_x(x)$ and latent code $w$ as input, with the latent code concatenated at each layer [S2]. The NeRF MLP additionally takes the positionally encoded view direction $\gamma_v(d)$ as input [S2]. Unlike other generative models, it conditions on view direction $d$ in addition to the latent code, enabling view-dependent effects [S2].

## Operating characteristics
*   **Time Complexity:** Training involves optimizing network parameters $\theta$ and potentially latent codes if not using the feed-forward mapper [S1, S2]. The feed-forward approach reduces per-sample optimization time [S1].
*   **Memory Complexity:** Requires storing latent codes $z_s, z_a$ (or $w$) and the MLP parameters [S1, S2].
*   **Strengths:** Enables text-driven manipulation of shape and appearance [S1]. The deformation network allows global volume field deformation for various object instances [S1]. Conditioning on view direction enables view-dependent effects [S2].
*   **Limitations:** Requires a text encoder and mappers for text-driven variants [S1]. The deformation network design differs from Nerfies by using a shape code for global deformation rather than a latent code for local deformation [S1].

## Background
Conditional NeRF was introduced in the context of text-and-image driven manipulation of neural radiance fields [S1]. The deformation network is inspired by Nerfies [S1], but adapts the approach for global deformation of various object instances using a shape code, whereas Nerfies uses a latent deformation code for a single fixed object [S1]. The Face Prior Model variant builds on MipNeRF360 [S2] and integrates ideas from importance sampling [S2].

## Sources
[S1] CLIP-NeRF: Text-and-Image Driven Manipulation of Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00381, fetched 2026-10-29
[S2] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27

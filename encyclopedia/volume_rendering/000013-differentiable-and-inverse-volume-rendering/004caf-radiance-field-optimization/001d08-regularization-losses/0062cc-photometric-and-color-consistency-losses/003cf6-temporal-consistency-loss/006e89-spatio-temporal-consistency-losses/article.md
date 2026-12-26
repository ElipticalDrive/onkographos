# Spatio-Temporal Consistency Losses

Also called: Consistency Learning, Lbg, Lconsist, Lid, Spatio-Temporal Consistency Constraints

## Overview
Spatio-temporal consistency losses are a set of regularization terms ($L_{consist}$, $L_{id}$, $L_{bg}$) used in differentiable radiance field optimization to ensure spatio-temporal consistency of synthetic faces over dynamic changes, preserving attributes, identity, and background [S1]. The method generates two images using the same identity representation but different motion representations, then constrains their derived attributes to be identical [S1].

## How it works
The method operates within a generative radiance field framework where a generator $G$ renders images from 3D features [S1]. To ensure that changes in motion do not alter the identity or background, the method generates two images using the same identity representation but different motion representations, then constrains their derived attributes to be identical [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Identity latent code $z$ (noise vector) [S1].
    *   Two distinct motion representations $m_1$ and $m_2$ [S1].
    *   Camera parameters (origin $o$, ray direction $d$) [S1].
*   **Outputs:**
    *   Two synthetic images $I_0^1$ and $I_0^2$ [S1].
    *   Loss values $L_{consist}$, $L_{id}$, and $L_{bg}$ [S1].

### Data Structures
The method relies on pre-trained external networks to extract features [S1]. The internal data structures are standard image tensors and latent vectors [G].
*   **Images:** $I \in \mathbb{R}^{H \times W \times 3}$ (RGB) [S1].
*   **Latents:** $z \in \mathbb{R}^D$ (identity noise), $m \in \mathbb{R}^K$ (motion) [S1].
*   **Attributes:** Vectors $l, a, t, s$ representing lighting, albedo, texture, and shape, respectively, extracted by a head regressor $R$ [S1].
*   **Identity Embeddings:** Vectors $e \in \mathbb{R}^E$ extracted by an identity encoder $E$ [S1].
*   **Masks:** Binary masks $s_1, s_2 \in \{0, 1\}^{H \times W}$ indicating background regions (1) vs. face regions (0), extracted by a face parsing net [S1].

### Steps
1.  **Generate Paired Images:** Render two images $I_0^1$ and $I_0^2$ using the generator $G$ [S1]. Both images use the same identity noise $z$ but different motion inputs $m_1$ and $m_2$ [S1]. The generator integrates 3D features along rays using the rendering equation [S1]:
    $$ F_r = \int_{t_n}^{t_f} T(t) \sigma(\mathbf{r}(t)) \mathbf{F}(\mathbf{r}(t), d, m, z) dt $$
    where $T(t) = \exp\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s), m, z) ds\right)$ [S1].
2.  **Extract Attributes:** Apply a pre-trained head regressor $R$ to both $I_0^1$ and $I_0^2$ to decompose them into attribute parameters: lighting ($l$), albedo ($a$), texture ($t$), and shape ($s$) [S1]. Let $R(I_0^1) = \{l_1, a_1, t_1, s_{1,attr}\}$ and $R(I_0^2) = \{l_2, a_2, t_2, s_{2,attr}\}$ to distinguish shape attributes from background masks [S1].
3.  **Compute Attribute Consistency Loss ($L_{consist}$):** Compare the extracted attributes [S1]. The set of attribute pairs is $A = \{(l_1, l_2), (a_1, a_2), (t_1, t_2), (s_{1,attr}, s_{2,attr})\}$ [S1].
    $$ L_{consist} = \mathbb{E}_{I_0 \sim p_{syn}} \sum_{(x_1, x_2) \in A} \beta_x \|x_1 - x_2\|_2^2 $$
    where $\beta_x$ is a loss weight for attribute $x$ [S1].
4.  **Extract Identity Embeddings:** Apply a pre-trained identity encoder $E$ to both images to get embeddings $e_1 = E(I_0^1)$ and $e_2 = E(I_0^2)$ [S1].
5.  **Compute Identity Loss ($L_{id}$):** Minimize the distance between embeddings, defined as negative cosine similarity [S1].
    $$ L_{id} = \mathbb{E}_{I_0^1, I_0^2} \left( 1 - \frac{e_1 \cdot e_2}{\|e_1\|_2 \cdot \|e_2\|_2} \right) $$
6.  **Extract Background Masks:** Apply a pre-trained face parsing net to $I_0^1$ and $I_0^2$ to obtain binary masks $s_1, s_2$ (using $s_1, s_2$ in source notation) [S1]. Values are 1 for background, 0 for face [S1].
7.  **Compute Background Consistency Loss ($L_{bg}$):** Compare pixel values only in the overlapping background regions [S1].
    $$ L_{bg} = \mathbb{E}_{I_0^1, I_0^2} \frac{\| (s_1 \cdot s_2) \cdot (I_0^1 - I_0^2) \|_2}{\| s_1 \cdot s_2 \|} $$
    where $\cdot$ denotes element-wise product [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spatio_temporal_consistency_loss(
    generator, regressor, identity_encoder, face_parsing_net,
    z, m1, m2, camera_params, beta_weights
):
    # Step 1: Generate paired images
    I_0_1 = generator.render(z=z, motion=m1, camera=camera_params)
    I_0_2 = generator.render(z=z, motion=m2, camera=camera_params)

    # Step 2: Extract attributes
    attrs_1 = regressor.predict(I_0_1) # Returns dict: lighting, albedo, texture, shape
    attrs_2 = regressor.predict(I_0_2)

    # Step 3: Attribute consistency loss
    L_consist = 0.0
    for attr_name in ['lighting', 'albedo', 'texture', 'shape']:
        x1 = attrs_1[attr_name]
        x2 = attrs_2[attr_name]
        beta = beta_weights.get(attr_name, 1.0)
        # Standard mean squared error calculation
        mse_val = sum((x1[i] - x2[i])**2 for i in range(len(x1))) / len(x1)
        L_consist += beta * mse_val

    # Step 4 & 5: Identity loss
    e1 = identity_encoder(I_0_1)
    e2 = identity_encoder(I_0_2)
    dot_prod = sum(e1[i] * e2[i] for i in range(len(e1)))
    norm1 = sum(v**2 for v in e1) ** 0.5
    norm2 = sum(v**2 for v in e2) ** 0.5
    eps = 1e-8
    cosine_sim = dot_prod / (norm1 * norm2 + eps)
    L_id = 1.0 - cosine_sim

    # Step 6 & 7: Background loss
    mask1 = face_parsing_net.get_background_mask(I_0_1)
    mask2 = face_parsing_net.get_background_mask(I_0_2)
    overlap = [mask1[i] * mask2[i] for i in range(len(mask1))]
    diff = [I_0_1[i] - I_0_2[i] for i in range(len(I_0_1))]
    weighted_diff = [overlap[i] * diff[i] for i in range(len(overlap))]
    numerator = sum(v**2 for v in weighted_diff) ** 0.5
    denominator = sum(v**2 for v in overlap) ** 0.5
    L_bg = numerator / (denominator + eps) if denominator > eps else 0.0

    return L_consist, L_id, L_bg
```

### Parameters
*   **$\lambda_1 \dots \lambda_5$:** Hyper-parameters adjusting the strength of adversarial, motion, consistency, identity, and background losses respectively [S1].
*   **$\beta_x$:** Loss weights for specific attributes in $L_{consist}$ [S1].
*   **Resolution:** Typically $256 \times 256$ in the source evaluation [S1].

### Edge Cases and Pitfalls
*   **No Background Overlap:** If the motion causes the face to occlude the entire background or shift entirely out of frame, the denominator in $L_{bg}$ may be zero, requiring a guard clause [G].
*   **Pre-trained Network Alignment:** The method relies on $R$, $E$, and the parsing net being pre-trained [S1]. If these networks are not aligned with the generator's output distribution, the consistency constraints may fail or introduce artifacts [G].

## Operating characteristics
*   **Time Complexity:** Adds overhead proportional to the number of forward passes through the regressor, identity encoder, and parsing net per training step [G].
*   **Memory Complexity:** Requires storing intermediate feature maps for two images and their derived attributes/embeddings [G].
*   **Performance:** Reduces flickering and attribute drift in dynamic face synthesis [S1]. Evaluated on FFHQ and face video benchmarks at $256 \times 256$ [S1].
*   **Strengths:** Explicitly decouples identity/background from motion, ensuring stable appearance over time [S1].
*   **Limitations:** Requires pre-trained auxiliary networks and does not handle non-face content or general scene consistency without adaptation [G].

## Background
The method was introduced in "Controllable Radiance Fields for Dynamic Face Synthesis" (CoRF) by Yadira et al. in 2022 [S1]. It addresses the lack of ground-truth targets for novel identities in generative radiance fields by using self-supervised consistency constraints [S1]. The generator adopts the generative strategy of StyleNeRF [S1].

## Sources
[S1] Controllable Radiance Fields for Dynamic Face Synthesis, https://doi.org/10.1109/3dv57658.2022.00075, fetched 2026-10-29

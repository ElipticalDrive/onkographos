# CoNeRF

Also called: Controllable NeRF, Controllable Neural Radiance Field

## Overview
CoNeRF is a learning framework that extends Neural Radiance Fields to allow intuitive and interpretable user control over specific scene attributes (e.g., facial expressions) via few-shot supervision, treating attributes as latent variables regressed by the network [S1]. Unlike standard NeRFs that reconstruct a single static scene, or HyperNeRF which learns an arbitrary attribute space that cannot be supervised or related to specific local attributes, CoNeRF provides direct, interpretable control over localized appearance via sparse mask annotations [S1]. It is domain-agnostic and does not require heavily engineered control models or dense 3D supervision, unlike domain-specific methods such as A-NeRF or NARF that rely on SMPL models [S1].

## How it works
CoNeRF builds on the HyperNeRF architecture [S1]. It introduces regressors to map latent codes to attribute values and mask fields, enabling control through sparse 2D annotations [S1].

**Inputs and Outputs:**
*   **Input:** A collection of $C$ color images $\{C_c\} \in [0, 1]^{W \times H \times 3}$ [S1].
*   **Sparse Supervision:** For each image $c$ and attribute $a$, the user provides:
    *   Attribute value $\alpha_{c,a} \in [-1, 1]$ [S1].
    *   Mask annotation $M_{c,a}^{gt} \in [0, 1]^{W \times H}$ specifying the region controlled by attribute $a$ [S1].
*   **Output:** Rendered color $C(r)$ and density $\sigma$ for rays $r$ passing through the scene [S1].

**Data Structures:**
1.  **Latent Code $\beta_c$:** A learnable vector for each image $c$ [S1].
2.  **Canonicalizer $K$:** A neural network mapping query point $x$ to canonical space: $K(x) \equiv K(x | \beta_c, \theta)$ [S1].
3.  **Hyper Map $H$:** A neural network mapping the latent code $\beta_c$ to a hyperspace field $\beta(x)$: $\beta(x) \equiv H(x | \beta_c, \theta)$ [S1].
4.  **Radiance Field $R$:** A neural network taking canonical coordinates $K(x)$ and hyperspace features $\beta(x)$ to output density $\sigma(x)$ and color $c(x)$ [S1].
5.  **Attribute Regressor $A$:** A network mapping latent code $\beta_c$ to attribute value $\alpha_c$ [S1].
6.  **Mask Regressor $M$:** A network that regresses the corresponding mask to enable few-shot attribute-based control [S1].

**Numbered Steps:**

1.  **Canonicalization:** For a 3D query point $x$ and image latent code $\beta_c$, compute the canonical coordinate:
    $$ K(x) = K(x | \beta_c, \theta) $$
    [S1]

2.  **Hyperspace Lifting:** Compute the hyperspace feature field at $x$ using the Hyper Map:
    $$ \beta(x) = H(x | \beta_c, \theta) $$
    [S1]

3.  **Radiance Field Evaluation:** Compute density $\sigma(x)$ and color $c(x)$ using the Radiance Field $R$:
    $$ c(x), \sigma(x) = R(K(x), \beta(x) | \theta) $$
    [S1]

4.  **Attribute Regression:** Predict the attribute value $\alpha_c$ for image $c$ from its latent code $\beta_c$:
    $$ \alpha_c = A(\beta_c) $$
    [S1]

5.  **Mask Field Regression:** Predict the 3D volumetric mask field $m_a(x)$ for attribute $a$ from the latent code $\beta_c$:
    $$ m_a(x) = M_a(\beta_c) $$
    [S1]

6.  **Volume Rendering:** Render the color $C(r)$ for a ray $r$ parameterized by origin and direction, integrating from near plane $t_n$ to far plane $t_f$:
    $$ C(r) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) c(r(t), v) dt $$
    where $v$ is the viewing angle, and transmittance $T(t)$ is:
    $$ T(t) = \exp \left( - \int_{t_n}^{t} \sigma(r(s)) ds \right) $$
    Integration is performed via numerical integration [S1].

7.  **Mask Rendering:** Project the 3D volumetric mask field $m_a(x)$ into image space along ray $r$ to obtain the rendered mask $M(r | \beta_c, \theta)$ [S1].

**Optimization Objective:**
The model is trained via auto-decoding optimization minimizing a total loss:
$$ \arg \min_{\theta=\{\theta, \beta_c\}} L_{rep}(\theta | \{C_c\}) + L_{ctrl}(\theta | \{M_{c,a}^{gt}\}, \{\alpha_{c,a}\}) $$
[S1]

**Loss Functions:**

1.  **Reconstruction Loss ($L_{rep}$):**
    $$ L_{rep}(\cdot) = L_{recon}(\theta, \{\beta_c\} | \{C_c\}) + L_{enc}(\{\beta_c\}) $$
    [S1]
    *   **Photometric Loss ($L_{recon}$):** Minimizes L2 error between rendered color $C(r | \beta_c, \theta)$ and ground truth $C_{gt}(r)$:
        $$ L_{recon}(\cdot) = \sum_c \mathbb{E}_{r \sim C_c} || C(r | \beta_c, \theta) - C_{gt}(r) ||^2 $$
        [S1]
    *   **Latent Code Regularization ($L_{enc}$):** Imposes a zero-mean Gaussian prior on latent codes:
        $$ L_{enc}(\cdot) = \sum_c || \beta_c ||^2 $$
        [S1]

2.  **Control Loss ($L_{ctrl}$):**
    $$ L_{ctrl}(\cdot) = L_{mask}(\theta, \{\beta_c\} | \{M_{c,a}^{gt}\}) + L_{attr}(\theta, \{\beta_c\} | \{\alpha_{c,a}\}) $$
    [S1]
    *   **Attribute Loss ($L_{attr}$):** Supervises the predicted attribute $\alpha_c$ against the user-specified $\alpha_{c,a}^{gt}$ only when an annotation is provided [S1]. Let $\delta_{c,a}$ be an indicator function where $\delta_{c,a}=1$ if annotation exists, else $0$:
        $$ L_{attr}(\cdot) = \sum_c \sum_a \delta_{c,a} | \alpha_{c,a} - \alpha_{c,a}^{gt} |^2 $$
        [S1]
    *   **Mask Loss ($L_{mask}$):** Supervises the rendered mask $M(r | \beta_c, \theta)$ against the ground truth mask $M_{c,a}^{gt}(r)$ using Cross-Entropy (CE):
        $$ L_{mask}(\cdot) = \sum_c \sum_a \delta_{c,a} \mathbb{E}_r [ CE(M(r | \beta_c, \theta), M_{c,a}^{gt}(r)) ] $$
        [S1]

**Parameters:**
*   Attribute values $\alpha_{c,a}$: Constrained to $[-1, 1]$ [S1].
*   Mask annotations $M_{c,a}$: Values in $[0, 1]^{W \times H}$ [S1].
*   Number of attributes $A$: User-defined discrete set [S1].
*   Number of images $C$: Size of the input collection [S1].

**Edge Cases and Pitfalls:**
*   **Quasi-Conditional Independence:** The method assumes spatial quasi-conditional independence of attributes, allowing the synthesis of attribute combinations never seen in training data (e.g., closed eyes with a smiling mouth) [S1].
*   **Sparse Supervision:** Attributes are supervised only when annotations are provided ($\delta_{c,a} = 1$) [S1]. For frames without annotations ($\delta_{c,a} = 0$), attributes are discovered automatically by the framework during training [S1].
*   **Domain Agnosticism:** Unlike methods relying on SMPL or other specific models, CoNeRF does not require domain-specific priors, making it applicable to general scenes but potentially less constrained for highly articulated subjects without explicit modeling [S1].

## Subtopics

### [Controllable Radiance Fields (CoRF)](21624-controllable-radiance-fields-corf.md)
CoRF is a method for generalizable, 3D-aware, and motion-controllable synthesis of face dynamics, generating never-before-seen faces with controlled dynamic motions and viewpoints. It extends the NeRF paradigm by integrating a style-based generator that decouples identity and motion, allowing for intuitive control over facial expressions while maintaining 3D consistency. Unlike standard NeRFs that reconstruct a single static scene, CoRF learns a latent space for motion representations that can be interpolated or sampled to synthesize novel dynamic behaviors.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Allows fine-grained, direct, and interpretable control over attributes with as little as two annotations per attribute [S1]. Enables synthesis of novel attribute combinations due to quasi-conditional independence assumption [S1]. Domain-agnostic, not requiring heavily engineered control models [S1].
*   **Limitations:** Relies on sparse 2D mask annotations which may be difficult to obtain for complex 3D structures [S1]. Performance depends on the quality of the sparse supervision [S1].
*   **When to use:** When interpretable, few-shot control over specific localized scene attributes is required without domain-specific priors [S1].
*   **When not:** When dense 3D supervision is available and domain-specific models (like SMPL) are appropriate [S1].

## Background
CoNeRF was introduced in the paper "CoNeRF: Controllable Neural Radiance Fields" [S1]. It extends the HyperNeRF framework [S1] by introducing explicit control mechanisms via sparse 2D mask annotations and attribute regressors. Prior works enabled only compositional control of object location or global illumination effects [S1]. Domain-specific methods like A-NeRF and NARF relied on SMPL models for human bodies [S1]. CoNeRF addresses the limitation of HyperNeRF, which learns an arbitrary attribute space that cannot be supervised or related to specific local attributes [S1].

## Sources
[S1] CoNeRF: Controllable Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01807, fetched 2026-10-26

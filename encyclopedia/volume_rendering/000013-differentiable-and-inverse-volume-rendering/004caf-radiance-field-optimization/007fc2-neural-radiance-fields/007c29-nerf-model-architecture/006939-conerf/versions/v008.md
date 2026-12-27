# CoNeRF

Also called: Controllable NeRF, Controllable Neural Radiance Field

## Overview
CoNeRF (Controllable Neural Radiance Field) is a learning framework that extends Neural Radiance Fields to allow intuitive and interpretable user control over specific scene attributes (e.g., facial expressions) via few-shot supervision [S1]. It treats attributes as latent variables regressed by the network, enabling the synthesis of novel attribute combinations (e.g., closed eyes with a smiling mouth) that were not present in the training data [S1]. Unlike HyperNeRF, which learns an arbitrary attribute space that cannot be directly supervised or related to specific local attributes, CoNeRF provides direct, interpretable control over localized appearance using sparse 2D mask annotations [S1]. Unlike domain-specific methods like A-NeRF or NARF that rely on heavily engineered models such as SMPL, CoNeRF is domain-agnostic and does not require dense 3D supervision [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A collection of $C$ color images $\{C_c\} \in [0, 1]^{W \times H \times 3}$ [S1].
*   **Sparse Supervision:** For a set of $A$ user-defined attributes, the user provides attribute values $\alpha_{c,a} \in [-1, 1]$ for the $a$-th attribute in the $c$-th image [S1]. The user also provides mask annotations $M_{c,a}^{gt} \in [0, 1]^{W \times H}$ specifying the image region controlled by the $a$-th attribute [S1].
*   **Output:** A rendered color $C(r)$ for a camera ray $r$, and a controllable radiance field representation [S1].

**Data Structures:**
The method uses an auto-decoding architecture where the model parameters $\theta$ and per-image latent codes $\{\beta_c\}$ are optimized jointly [S1]. The core components are:
1.  **Canonicalizer ($K$):** Maps a 3D query point $\mathbf{x}$ to a canonical space based on the latent code $\beta$ and parameters $\theta$: $K(\mathbf{x}) \equiv K(\mathbf{x} | \beta, \theta)$ [S1].
2.  **Hyper Map ($H$):** Maps the latent code $\beta$ to a hyperspace field $\beta(\mathbf{x})$: $\beta(\mathbf{x}) \equiv H(\mathbf{x} | \beta, \theta)$ [S1].
3.  **Radiance Field Network ($R$):** Takes canonical coordinates $K(\mathbf{x})$ and hyperspace features $\beta(\mathbf{x})$ to output density $\sigma(\mathbf{x})$ and color $\mathbf{c}(\mathbf{x})$ [S1].
4.  **Regressors ($A, M$):** Used to regress attribute values and volumetric mask fields from the latent code $\beta$ to enable few-shot control [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize model parameters $\theta$ and per-image latent codes $\{\beta_c\}_{c=1}^C$ [S1].
2.  **Canonicalization:** For each image $c$ and its latent code $\beta_c$, compute the canonicalized coordinates for query points $\mathbf{x}$ using $K(\mathbf{x} | \beta_c, \theta)$ [S1].
3.  **Hyperspace Lifting:** Compute the hyperspace features $\beta_c(\mathbf{x})$ using the Hyper Map $H(\mathbf{x} | \beta_c, \theta)$ [S1].
4.  **Attribute Regression:** Use regressor $A$ to map the latent code $\beta_c$ to attribute values $\alpha_c$, enabling few-shot control [S1]. (The exact architecture of $A$ is not specified in the sources.)
5.  **Mask Regression:** Use regressor $M$ to predict the volumetric mask field $m_a(\mathbf{x})$ for each attribute $a$ from the latent code $\beta_c$ [S1].
6.  **Radiance Field Query:** Query the network $R$ with canonical coordinates $K(\mathbf{x})$ and hyperspace features $\beta_c(\mathbf{x})$ to obtain density $\sigma(\mathbf{x})$ and color $\mathbf{c}(\mathbf{x})$ [S1].
7.  **Rendering:** Render the image by integrating along rays $r$ using volume rendering:
    $$ C(r) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) \mathbf{c}(r(t), v) dt $$
    where $T(t) = \exp\left(-\int_{t_n}^t \sigma(r(s)) ds\right)$ is the accumulated transmittance, and $t_n, t_f$ are the near and far planes [S1].
8.  **Mask Rendering:** Project the 3D volumetric neural mask field $m_a(\mathbf{x})$ into image space using volume rendering to obtain the predicted mask $M(r | \beta_c, \theta)$ [S1].
9.  **Loss Calculation:** Compute the total loss (see Formulas) and update $\theta$ and $\{\beta_c\}$ via optimization [S1].

**Formulas:**
The total optimization objective is [S1]:
$$ \arg \min_{\theta=\{\theta, \beta_c\}} L_{rep}(\theta | \{C_c\}) + L_{ctrl}(\theta | \{M_{c,a}^{gt}\}, \{\alpha_{c,a}\}) $$

The reconstruction loss $L_{rep}$ is composed of photometric reconstruction loss $L_{recon}$ and latent code regularization $L_{enc}$ [S1]:
$$ L_{rep}(\cdot) = L_{recon}(\theta, \{\beta_c\} | \{C_c\}) + L_{enc}(\{\beta_c\}) $$

$L_{recon}$ minimizes the L2 photometric reconstruction error [S1]:
$$ L_{recon}(\cdot) = \sum_c \mathbb{E}_{r \sim C_c} \| C(r | \beta_c, \theta) - C_{gt}(r) \|^2 $$

$L_{enc}$ imposes a zero-mean Gaussian prior on latent codes [S1]:
$$ L_{enc}(\cdot) = \sum_c \| \beta_c \|^2 $$

The control loss $L_{ctrl}$ is composed of mask loss $L_{mask}$ and attribute loss $L_{attr}$ [S1]:
$$ L_{ctrl}(\cdot) = L_{mask}(\theta, \{\beta_c\} | \{M_{c,a}^{gt}\}) + L_{attr}(\theta, \{\beta_c\} | \{\alpha_{c,a}\}) $$

Attribute loss uses an indicator function $\delta_{c,a}$, where $\delta_{c,a} = 1$ if an annotation for attribute $a$ for image $c$ is provided, and $0$ otherwise [S1]:
$$ L_{attr}(\cdot) = \sum_c \sum_a \delta_{c,a} \| \alpha_{c,a} - \alpha_{c,a}^{gt} \|^2 $$

Mask loss uses Cross-Entropy (CE) to supervise the rendered mask against the ground truth mask [S1]:
$$ L_{mask}(\cdot) = \sum_c \sum_a \delta_{c,a} \mathbb{E}_r \left[ CE \left( M(r | \beta_c, \theta), M_{c,a}^{gt}(r) \right) \right] $$

**Parameters:**
*   **Attribute values $\alpha_{c,a}$:** Constrained to $[-1, 1]$ [S1].
*   **Mask annotations $M_{c,a}^{gt}$:** Values in $[0, 1]^{W \times H}$ [S1].
*   **Number of attributes $A$:** User-defined discrete set [S1].
*   **Number of images $C$:** Collection size [S1].

**Edge Cases and Pitfalls:**
*   **Sparse Supervision:** The method assumes spatial quasi-conditional independence of attributes [S1]. This allows the synthesis of attribute combinations never seen in training data (e.g., closed eyes with a smiling mouth) [S1].
*   **Automatic Discovery:** For frames without annotations ($\delta_{c,a} = 0$), attributes are discovered automatically by the framework during training [S1].
*   **Domain Agnosticism:** Unlike methods relying on SMPL or other specific models, CoNeRF does not require domain-specific control models, making it applicable to general scenes [S1].

## Subtopics

### [Controllable Radiance Fields (CoRF)](21624-controllable-radiance-fields-corf.md)
CoRF is a method for generalizable, 3D-aware, and motion-controllable synthesis of face dynamics, generating never-before-seen faces with controlled dynamic motions and viewpoints. It extends the NeRF paradigm by integrating a style-based generator that decouples identity and motion, allowing for intuitive control over facial expressions while maintaining 3D consistency. Unlike standard NeRFs that reconstruct a single static scene, CoRF learns a latent space for motion representations that can be interpolated or sampled to synthesize novel dynamic behaviors.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Allows fine-grained, direct, and interpretable control over attributes with as little as two annotations per attribute [S1]. Enables synthesis of novel attribute combinations due to quasi-conditional independence assumption [S1]. Domain-agnostic, not requiring heavily engineered control models or dense 3D supervision [S1].
*   **Limitations:** Relies on the assumption of spatial quasi-conditional independence of attributes [S1]. Requires sparse user annotations for attributes and masks [S1].
*   **When to use:** When interpretable, few-shot control over specific local scene attributes is required without domain-specific priors [S1].
*   **When not:** When dense 3D supervision or domain-specific models (like SMPL) are available and preferred [S1].

## Background
CoNeRF was introduced in the paper "CoNeRF: Controllable Neural Radiance Fields" [S1]. It builds on the HyperNeRF framework [S1], which uses canonicalization and hyperspace lifting to model appearance changes. CoNeRF extends this by introducing explicit control via sparse 2D mask annotations and attribute value supervision, regressing these attributes from latent codes [S1]. It addresses limitations of existing works that either allow only compositional control of object location, model global illumination effects, or rely on domain-specific models like SMPL for human bodies [S1].

## Sources
[S1] CoNeRF: Controllable Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01807, fetched 2026-10-26

# CoNeRF

Also called: Controllable NeRF, Controllable Neural Radiance Field

## Overview
CoNeRF (Controllable Neural Radiance Field) is a learning framework that extends Neural Radiance Fields to allow intuitive and interpretable user control over specific scene attributes (e.g., facial expressions) via few-shot supervision [S1]. It treats attributes as latent variables regressed by the network, enabling the synthesis of novel attribute combinations (e.g., closed eyes with a smiling mouth) that were not present in the training data [S1]. Unlike HyperNeRF, which learns an arbitrary attribute space that cannot be directly supervised or related to specific local attributes, CoNeRF provides direct control over localized appearance using sparse 2D mask annotations [S1]. Unlike domain-specific methods like A-NeRF or NARF that rely on SMPL models, CoNeRF is domain-agnostic and does not require heavily engineered control models or dense 3D supervision [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A collection of $C$ color images $\{C_c\} \in [0, 1]^{W \times H \times 3}$ [S1].
*   **Sparse Supervision:** For each image $c$ and attribute $a$, the user provides:
    *   $\alpha_{c,a} \in [-1, 1]$: The value for the $a$-th attribute [S1].
    *   $M_{c,a}^{gt} \in [0, 1]^{W \times H}$: A mask specifying the image region controlled by the $a$-th attribute [S1].
*   **Output:** A rendered image $C(r)$ for a given ray $r$, along with optimized network parameters $\theta$ and per-image latent codes $\{\beta_c\}$ [S1].

**Data Structures:**
The model extends the HyperNeRF framework [S1] by introducing two additional regressors alongside the canonicalization components:
1.  **Canonicalizer $K$:** Maps a query point $x$ to canonical space, parameterized by the latent code and network weights: $K(x) \equiv K(x | \beta, \theta)$ [S1].
2.  **Hyper Map $H$:** Maps the latent code $\beta$ to a hyperspace feature field: $\beta(x) \equiv H(x | \beta, \theta)$ [S1].
3.  **Radiance Field $R$:** Takes canonical coordinates $K(x)$ and hyperspace features $\beta(x)$ to output density $\sigma(x)$ and color $c(x)$: $c(x), \sigma(x) = R(K(x), \beta(x) | \theta)$ [S1].
4.  **Attribute Regressor $A$:** Regresses the attribute value $\alpha$ from the latent code $\beta$ [S1].
5.  **Mask Regressor $M$:** Regresses the 3D volumetric mask field $m_a(x)$ for attribute $a$ [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize network parameters $\theta$ (including $K, H, R, A, M$) and latent codes $\{\beta_c\}$ for each image $c$ [S1].
2.  **Canonicalization:** For a query 3D point $x$ and latent code $\beta_c$, compute the canonical coordinate $x' = K(x | \beta_c, \theta)$ [S1].
3.  **Hyperspace Generation:** Compute the hyperspace feature field $\beta(x) = H(x | \beta_c, \theta)$ [S1].
4.  **Radiance Prediction:** Compute density $\sigma(x)$ and color $c(x)$ using $R(x', \beta(x) | \theta)$ [S1].
5.  **Attribute Regression:** Predict the attribute value $\hat{\alpha}_{c,a}$ from $\beta_c$ using regressor $A$ [S1].
6.  **Mask Projection:** Compute the 3D volumetric mask field $m_a(x)$ using regressor $M$, then project it to 2D image space via volume rendering to obtain $\hat{M}_{c,a}(r)$ [S1].
7.  **Rendering:** Render the color $C(r)$ for ray $r$ using volume rendering: $C(r) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) c(r(t), v) dt$, where $T(t) = \exp \left( - \int_{t_n}^{t} \sigma(r(s)) ds \right)$ is the accumulated transmittance, and $t_n, t_f$ are near/far planes [S1].
8.  **Loss Computation:** Compute the total loss as the sum of reconstruction loss $L_{rep}$ and control loss $L_{ctrl}$ [S1].
9.  **Optimization:** Update $\theta$ and $\{\beta_c\}$ to minimize the total loss via auto-decoding optimization [S1].

**Formulas:**
The total optimization objective is [S1]:
$$ \arg \min_{\theta, \{\beta_c\}} L_{rep}(\theta | \{C_c\}) + L_{ctrl}(\theta | \{M_{c,a}^{gt}\}, \{\alpha_{c,a}\}) $$
The reconstruction loss $L_{rep}$ is [S1]:
$$ L_{rep}(\cdot) = L_{recon}(\theta, \{\beta_c\} | \{C_c\}) + L_{enc}(\{\beta_c\}) $$
where:
*   Photometric reconstruction loss: $L_{recon}(\cdot) = \sum_c \mathbb{E}_{r \sim C_c} \| C(r | \beta_c, \theta) - C_{gt}(r) \|^2$ [S1].
*   Latent code regularization (zero-mean Gaussian prior): $L_{enc}(\cdot) = \sum_c \| \beta_c \|^2$ [S1].
The control loss $L_{ctrl}$ is [S1]:
$$ L_{ctrl}(\cdot) = L_{mask}(\theta, \{\beta_c\} | \{M_{c,a}^{gt}\}) + L_{attr}(\theta, \{\beta_c\} | \{\alpha_{c,a}\}) $$
where:
*   Attribute loss (sparse supervision): $L_{attr}(\cdot) = \sum_c \sum_a \delta_{c,a} \| \alpha_{c,a} - \alpha_{c,a}^{gt} \|^2$ [S1].
    *   $\delta_{c,a} = 1$ if annotation for attribute $a$ in image $c$ is provided, else $0$ [S1].
*   Mask loss (using Cross-Entropy $CE$): $L_{mask}(\cdot) = \sum_c \sum_a \delta_{c,a} \mathbb{E}_{r} [ CE(M(r | \beta_c, \theta), M_{c,a}^{gt}(r)) ]$ [S1].

**Parameters:**
*   Attribute values $\alpha_{c,a}$: Constrained to $[-1, 1]$ [S1].
*   Mask annotations $M_{c,a}^{gt}$: Values in $[0, 1]^{W \times H}$ [S1].
*   Number of attributes $A$: User-defined discrete set [S1].

**Edge Cases and Pitfalls:**
*   **Sparse Supervision:** The method assumes spatial quasi-conditional independence of attributes [S1]. This allows the synthesis of attribute combinations never seen in training data (e.g., closed eyes with smiling mouth) [S1].
*   **Mask Propagation:** Mask annotations are sparse in 2D but are automatically propagated to the whole input video during training via the latent codes [S1].
*   **Domain Agnosticism:** Unlike methods relying on SMPL, CoNeRF does not require specific domain models, making it applicable to general scenes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_conerf(images, masks_gt, attrs_gt, num_epochs, learning_rate):
    # Initialize network parameters theta (includes K, H, R, A, M)
    theta = initialize_parameters()
    # Initialize latent codes beta_c for each image c
    beta_c = [initialize_latent_code() for _ in images]
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        for c, image in enumerate(images):
            # Sample rays from image
            rays = sample_rays_from_image(image)
            
            # Forward pass: render colors
            colors_pred = []
            for r in rays:
                # Canonicalize
                x_prime = canonicalizer(K, r.point, beta_c[c], theta)
                # Hyperspace generation
                beta_x = hyper_map(H, r.point, beta_c[c], theta)
                # Radiance prediction
                sigma, color = radiance_field(R, x_prime, beta_x, theta)
                # Volume rendering (simplified single-sample approximation)
                T = exp(-sigma * r.step_size)
                color_pred = T * sigma * color + T * r.background_color
                colors_pred.append(color_pred)
            
            # Reconstruction loss
            L_recon = mean_squared_error(colors_pred, image)
            L_enc = sum(beta_c[c] ** 2)
            L_rep = L_recon + L_enc
            
            # Control loss
            L_ctrl = 0.0
            for a in range(num_attributes):
                # Check if annotation exists for this attribute in this image
                if (c, a) in masks_gt and (c, a) in attrs_gt:
                    delta = 1
                    alpha_gt = attrs_gt[(c, a)]
                    mask_gt = masks_gt[(c, a)]
                    
                    # Attribute regression
                    alpha_pred = attribute_regressor(A, beta_c[c], theta)
                    L_attr = (alpha_pred - alpha_gt) ** 2
                    
                    # Mask regression and projection
                    # Compute 3D mask field m_a(x) along ray
                    mask_values = []
                    for r in rays:
                        m_a_x = mask_regressor(M, r.point, beta_c[c], theta)
                        T_mask = exp(-sigma * r.step_size) # Reuse sigma from radiance field
                        mask_pred = T_mask * m_a_x
                        mask_values.append(mask_pred)
                    # Project to 2D and compute Cross-Entropy
                    L_mask = cross_entropy(mask_gt, mask_values)
                    
                    L_ctrl += L_attr + L_mask
                else:
                    delta = 0 # No supervision for this attribute in this image
                    
            total_loss += L_rep + L_ctrl
        
        # Backpropagate and update parameters
        update_params(theta, beta_c, total_loss, learning_rate)
```

## Subtopics

### [Controllable Radiance Fields (CoRF)](21624-controllable-radiance-fields-corf.md)
CoRF is a method for generalizable, 3D-aware, and motion-controllable synthesis of face dynamics, generating never-before-seen faces with controlled dynamic motions and viewpoints. It extends the NeRF paradigm by integrating a style-based generator that decouples identity and motion, allowing for intuitive control over facial expressions while maintaining 3D consistency. Unlike standard NeRFs that reconstruct a single static scene, CoRF learns a latent space for motion representations that can be interpolated or sampled to synthesize novel dynamic behaviors.

## Operating characteristics
*   **Time Complexity:** Training requires optimizing both network parameters $\theta$ and latent codes $\{\beta_c\}$ for each image, which is computationally intensive due to the auto-decoding nature [S1].
*   **Memory Complexity:** Memory usage scales with the number of images $C$ and the size of the latent codes $\beta_c$ [S1].
*   **Strengths:**
    *   Provides direct, interpretable control over localized appearance via sparse mask annotations [S1].
    *   Domain-agnostic; does not require heavily engineered control models or dense 3D supervision [S1].
    *   Allows synthesis of novel attribute combinations due to quasi-conditional independence assumption [S1].
*   **Limitations:**
    *   Requires sparse user annotations (masks and attribute values) for training [S1].
    *   Performance depends on the quality of sparse supervision [S1].
*   **When to use:** When fine-grained, interpretable control over specific scene attributes is required with minimal supervision, and the scene is not domain-specific (e.g., general objects, not just humans).
*   **When not to use:** When dense 3D supervision is available and more structured models (like SMPL-based methods) are appropriate, or when no user control is needed.

## Background
CoNeRF was introduced in the paper "CoNeRF: Controllable Neural Radiance Fields" [S1]. It builds upon the HyperNeRF framework [S1], which introduced canonicalization and hyperspace lifting for dynamic scenes. CoNeRF extends this by introducing sparse supervision mechanisms (masks and attribute values) to enable controllable rendering. It addresses the limitations of existing methods that either lack interpretability (HyperNeRF) or are domain-specific (A-NeRF, NARF) [S1].

## Sources
[S1] CoNeRF: Controllable Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01807, fetched 2026-10-26

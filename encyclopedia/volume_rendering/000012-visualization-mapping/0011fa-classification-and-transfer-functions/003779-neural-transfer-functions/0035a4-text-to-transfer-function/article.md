# Text-to-Transfer Function

Also called: CLIP-based learning of TFs, T2TF Transfer Function Parameterization and Optimization, T2TF optimization, Text-based Transfer Function Optimization, Text-based transfer function design

## Overview
Text-to-Transfer Function (T2TF) is a method for designing transfer functions (TFs) for volume rendering via the specification of natural language text prompts [S1]. It optimizes TF parameters to produce volume-rendered images that are semantically compatible with the user's description while discouraging alignment with negative prompts [S1]. Unlike methods that optimize a fixed 3D field (such as neural radiance fields), T2TF optimizes the parameters of a TF for a fixed, pre-existing volumetric scalar field [S1]. It sets itself apart from naive CLIP maximization by using a contrastive loss with negative prompts to ensure the rendered image is unique to the description, avoiding overfitting to transparent materials or background noise [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric scalar field $f$, a positive text prompt $y$, and a set of negative prompts $\mathcal{P}$ (e.g., from LAION) [S1].
*   **Output:** TF parameters $\phi$ defining density $\sigma_\phi$ and color $c_\phi$ [S1].

**Data Structures:**
The TF parameters $\phi$ consist of control point locations, density values, and color values [S1].
*   **Control Points:** Represented via spacing between adjacent points. Unconstrained spacing parameters are transformed via softplus to ensure strictly non-negative values. A cumulative sum yields absolute positions, which are normalized such that the first control point maps to the minimum value of $f$ and the last to the maximum value of $f$ [S1].
*   **Density ($\sigma_\phi$):** Unconstrained values mapped to the range $[0, 255]$ via a hyperbolic tangent nonlinearity [S1].
*   **Color ($c_\phi$):** Each RGB channel is an unconstrained value mapped to the range $[0, 1]$ via a hyperbolic tangent nonlinearity [S1].

**Algorithm:**
The optimization maximizes CLIP-based similarity between the rendered image and the text description while minimizing alignment with random descriptions [S1].

1.  **Initialization:**
    *   Initialize color TF parameters $c_\phi$ randomly in the range $[0.3, 0.7]$ to avoid saturated gradients [S1].
    *   Initialize density TF parameters $\sigma_\phi$ such that the average transmittance $T_N$ at a fixed viewpoint $V_0$ is approximately $\rho = 0.05$. Density is initialized inversely proportional to the estimated density of the scalar field, approximated via the volume histogram [S1].
2.  **Optimization Loop:** For $i$ from 1 to $N$ (typically 300 steps):
    *   Sample a camera pose $V$ from distribution $\mathcal{V}$ (arbitrary yaw, pitch in $[-\pi/4, \pi/4]$, distance $2\times$ to $4\times$ center distance) [S1].
    *   Sample a background image $B$ from distribution $\mathcal{B}$:
        *   For steps $1$ to $25$: constant random gray color [S1].
        *   For steps $26$ to $N$: uniformly at random from checkerboard, noise, or random Fourier feature [S1].
    *   Sample negative prompts $\check{y}$ uniformly at random from $\mathcal{P}$ (128 prompts from 12M LAION subsample) [S1].
    *   Compute the volume-rendered image $I$:
        $$ I = C(V; \phi) + T_N(V; \phi) B $$
        where $C(V; \phi)$ is the foreground render and $T_N(V; \phi)$ is the transmittance [S1].
    *   Compute the contrastive CLIP loss $L_{CLIP}$ using cross-entropy between the logits of the image encoded by CLIP $e_I(I)$ and the text encodings of $y$ and $\check{y}$ [S1]:
        $$ L_{CLIP}(\phi) = \text{CE}\left( \begin{bmatrix} e_I(I)^T e_y(y) \\ e_I(I)^T e_y(\check{y}) \end{bmatrix} \right) $$
    *   Compute the density loss $L_{density}$ (applied only after step 100) using a negative log-beta prior on transmittance $T_N(V; \phi)$ with parameters $a=b<1$ to bias transmittance towards 0 or 1 [S1]:
        $$ L_{density}(\phi) = -\log P_{\text{beta}}(T_N(V; \phi); a, b) $$
    *   Compute the regularization loss $L_{reg}$:
        $$ L_{reg}(\phi) = \lambda_1 \|\sigma_\phi\|_1 + \lambda_2 \|c_\phi - 0.5\|_2^2 $$
        where $\lambda_1 = 2 \cdot 10^{-5}$ and $\lambda_2 = 8 \cdot 10^{-4}$ [S1].
    *   Update $\phi$ using Stochastic Gradient Descent (SGD) with momentum (0.75) and learning rate 10 (with linear annealing) on the sum of losses [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def text_to_transfer_function(scalar_field, positive_prompt, negative_prompts, num_steps=300):
    # 1. Initialize TF parameters phi
    # Control points: normalized spacing via softplus and cumsum
    phi = initialize_tf_parameters(scalar_field)
    
    # Initialize color in [0.3, 0.7]
    phi.color = random_uniform(0.3, 0.7)
    
    # Initialize density to achieve target transmittance rho=0.05 at fixed view V0
    # Density inversely proportional to volume histogram estimate
    phi.density = initialize_density_for_transmittance(scalar_field, target_transmittance=0.05)
    
    # 2. Optimization Loop
    for step in range(1, num_steps + 1):
        # Sample camera pose V
        V = sample_camera_pose()
        
        # Sample background B
        if step <= 25:
            B = random_gray_color()
        else:
            B = random_background_augmentation()
            
        # Sample negative prompts
        y_neg = sample_negative_prompts(negative_prompts, count=128)
        
        # Render volume
        # C(V; phi) is the accumulated color, T_N(V; phi) is the accumulated transmittance
        C, T_N = differentiable_volume_render(scalar_field, phi, V)
        I = C + T_N * B
        
        # Encode image and texts using CLIP
        e_I = clip_image_encoder(I)
        e_y_pos = clip_text_encoder(positive_prompt)
        e_y_neg = [clip_text_encoder(y) for y in y_neg]
        
        # Compute CLIP logits
        logits_pos = dot(e_I, e_y_pos)
        logits_neg = [dot(e_I, y_n) for y_n in e_y_neg]
        
        # Contrastive Loss (Cross-Entropy)
        # Treat positive as class 0, negatives as other classes
        all_logits = [logits_pos] + logits_neg
        L_CLIP = cross_entropy_loss(all_logits, target_class=0)
        
        # Density Prior Loss (Beta prior on transmittance)
        # Applied only after step 100
        if step > 100:
            # Beta distribution parameters a=b<1 (e.g., 0.5)
            L_density = -log_beta_pdf(T_N, a=0.5, b=0.5)
        else:
            L_density = 0.0
            
        # Regularization Loss
        # L1 on density, L2 on color towards 0.5
        L_reg = (2e-5 * l1_norm(phi.density)) + (8e-4 * l2_norm(phi.color - 0.5))
        
        # Total Loss
        L_total = L_CLIP + L_density + L_reg
        
        # Gradient Descent Update
        phi = sgdm_update(phi, L_total, lr=10.0, momentum=0.75, anneal=True)
        
    return phi
```

## Subtopics

### CLIP-based Text Optimization
A text-to-drawing optimization pipeline that combines DiffBMP with a CLIP image-text encoder to optimize primitive parameters based on semantic similarity [S2, unofficial]. It duplicates the DiffBMP output raster, applies data augmentation (perspective transformation, cropping, resizing), and minimizes the negative cosine similarity between augmented output images and the input text prompt, adding cosine similarity with negative prompts to the loss [S2, unofficial]. It uses the CLIP model for image-text similarity computation [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by backpropagation through the volume renderer. Optimization takes approximately 0.5s per gradient descent step for the 'visible male' volume (single camera pose) and ~2s for the 'Rayleigh-Taylor instability' volume [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Uses 300 optimization steps conservatively to ensure convergence [S1].
*   **Strengths:** Produces dense, realistic renderings with natural colors/thickness compared to naive CLIP maximization [S1]. Curated negative prompts effectively isolate specific features (e.g., teeth) by creating opacity peaks only at target values [S1].
*   **Limitations:** Not interactive due to optimization time [S1]. Assumes user descriptions are visible at arbitrary camera poses, which may not hold for localized, view-specific features [S1]. Naive CLIP maximization is unreliable, emphasizing transparent materials and background [S1].
*   **When to use:** When a user wants to intuitively specify semantic content in a volume via natural language and requires an editable, interpretable TF [S1].
*   **When not to use:** When interactive, real-time parameter adjustment is required, or when the target features are highly view-dependent and cannot be captured by arbitrary camera poses [S1].

## Background
T2TF was introduced in the paper "Text-based transfer function design for semantic volume rendering" [S1]. It builds on [Neural Transfer Functions](8015-neural-transfer-functions.md) by replacing the MLP with a piecewise linear TF representation for interpretability and editability, while using CLIP for semantic guidance. It is used on datasets from Open Scientific Visualization Datasets and OpenVisus, including scanned data (Visible Male CT) and numerical simulations (Rayleigh-Taylor instability) [S1].

## Sources
[S1] Text-based transfer function design for semantic volume rendering, https://doi.org/10.1109/vis55277.2024.00047, fetched 2026-10-26
[S2] DiffBMP: Differentiable Rendering with Bitmap Primitives, https://doi.org/10.48550/arXiv.2602.22625, fetched 2026-10-27 (unofficial)

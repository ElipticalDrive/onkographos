# Total Loss Function

Also called: CATRF Loss Function, Optimization Objectives, Total Loss Formulation, Total Loss Optimization, Total Objective

## Overview
The Total Loss Function defines the composite objective $\mathcal{L}_{total}$ used to optimize differentiable volume rendering representations by minimizing the discrepancy between rendered outputs and ground-truth observations while enforcing structural priors [S1, S2, S5, S7, S9, S10, S11, S12]. It solves the problem of balancing conflicting optimization goals—such as photometric fidelity, geometric consistency, and perceptual quality—into a single scalar value for gradient-based optimization [G]. What sets it apart from sibling methods like [Total Variation Regularization](860-total-variation-regularization.md) or [Photometric and Image Reconstruction Losses](9789-photometric-and-image-reconstruction-losses.md) is that it serves as the structural aggregation mechanism, combining multiple distinct loss terms (data, regularization, auxiliary) with specific weighting coefficients, rather than defining the metric for a single signal [G].

## How it works
The method aggregates multiple loss components into a single scalar objective [G]. The specific terms and weights vary by implementation, but the general structure follows the additive composition principle defined in the parent [Regularization losses](1413-regularization-losses.md) [G].

**Inputs and Outputs:**
*   **Inputs:** Ground-truth observations (images $I^*$, depth maps $D^*$, normals $N$), rendered outputs (images $\hat{I}$, depth $\hat{D}$, normals $\hat{N}$), scene parameters $\Theta$ (e.g., density $\sigma$, color $c$, SDF values, Gaussian attributes), and hyperparameters $\lambda_i$ [G].
*   **Outputs:** A scalar loss value $\mathcal{L}_{total}$ and its gradients $\nabla_\Theta \mathcal{L}_{total}$ with respect to the scene parameters [G].

**Data Structures:**
The loss is typically computed over batches of rays or pixels [G].
*   **Batch Rays:** A set of $N$ rays, each defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
*   **Sample Points:** For each ray, $M$ sample points $\mathbf{x}_i$ along the ray segment [G].
*   **Parameters:** $\Theta$ includes all trainable variables (e.g., neural network weights, voxel grid values, Gaussian attributes) [G].

**Numbered Steps:**
1.  **Render:** Compute rendered observations (e.g., color $\hat{I}$, depth $\hat{D}$) from the current scene parameters $\Theta$ using differentiable volume rendering or path tracing [S1, S2, S5, S7, S9, S10, S11, S12, S17, S18][S19, unofficial][S21].
2.  **Compute Data Loss:** Calculate the primary fidelity term (e.g., photometric $L_{data}$, depth error $L_{depth}$) between rendered and ground-truth observations [S1, S2][S3, unofficial][S5, S7, S9, S10, S11, S12, S13][S16, unofficial][S17, S18][S19, unofficial][S21].
3.  **Compute Regularization Losses:** Calculate auxiliary terms enforcing spatial smoothness, geometric plausibility, or sparsity (e.g., Total Variation $L_{tv}$, Eikonal $L_{eik}$, Sparsity $L_{sparse}$) [S1, S2][S3, unofficial][S5, S7, S8, S9, S11][S16, unofficial][S21].
4.  **Compute Auxiliary/Other Losses:** Calculate any additional terms such as perceptual losses, discriminator losses, or budget penalties [S2][S4, unofficial][S6, S12, S13, S18][S19, unofficial][S20].
5.  **Aggregate:** Combine all terms using their respective weights $\lambda_i$ to form $\mathcal{L}_{total}$ [S1, S2][S3, S4, unofficial][S5, S6, S7, S8, S9, S10, S11, S12, S13][S16, unofficial][S17, S18][S19, unofficial][S20, S21].
6.  **Backpropagate:** Compute gradients $\nabla_\Theta \mathcal{L}_{total}$ and update $\Theta$ using gradient descent [S5] or an optimizer like Adam [S7, S12].

**Formulas:**
The general form is:
$$ \mathcal{L}_{total} = \sum_{i} \lambda_i \mathcal{L}_i $$
Specific formulations from sources include:

*   **General Composite:**
    $$ \mathcal{L}_{total} = \lambda_{photo} \mathcal{L}_{photo} + \lambda_{reg} \mathcal{L}_{reg} + \lambda_{refD} \mathcal{L}_{refD} $$
    where $\mathcal{L}_{refD} = |D_t - D_t^*|$ is the L1 loss between rendered depth and refined target [S3, unofficial].

*   **Surface/Geometry Focused (S1):**
    $$ \mathcal{L} = \mathcal{L}_{RGB} + \lambda_1 \mathcal{L}_{DR} + \lambda_2 \mathcal{L}_{Nor} + \lambda_3 \mathcal{L}_{Eik} + \lambda_4 \mathcal{L}_{DC} + \lambda_5 \mathcal{L}_{NCC} + \lambda_6 \mathcal{L}_{Fit} $$
    where $\lambda_1=0.1, \lambda_5=0.1, \lambda_6=0.5$ [S1].

*   **Neural Volumes (S7):**
    $$ \ell(\theta) = \frac{1}{P} \sum_{\mathbf{p}} \left\| \hat{\mathbf{I}}_{\text{rgb}}(\mathbf{p}) - \mathbf{I}_{\text{rgb}}^*(\mathbf{p}) \right\|^2 + \lambda_{\text{KL}} D_{\text{KL}}(\mathbf{z} \parallel \mathcal{N}(0, 1)) + J_{\text{tv}}(\mathbf{V}_\alpha) + J_{\text{B}}(\mathbf{I}_\alpha) $$
    where $\lambda_{\text{KL}}=0.001$ [S7].

*   **CATRF (S9):**
    $$ \mathcal{L} = \lambda_{\text{rec}} \| \mathcal{R}(\tilde{\mathcal{P}}, \tilde{D}, \pi; \phi) - I^* \|_1 + \lambda_{\text{tv}} (\text{TV}(\mathcal{P}) + \text{TV}(D)) $$
    where TV is total variation [S9].

*   **TriDF (S10):**
    $$ \mathcal{L}_{total} = \mathcal{L}_{color} + \lambda_1 \mathcal{L}_{depth} + \lambda_2 \mathcal{L}_{smooth} $$
    where $\mathcal{L}_{color} = \mathbb{E}_{r \in R_i} \| \hat{C}(r) - C(r) \|_2^2$ and $\mathcal{L}_{smooth} = |\partial_x d_t^*| e^{-|\partial_x I_t|} + |\partial_y d_t^*| e^{-|\partial_y I_t|}$ [S10].

*   **I2-SDF (S11):**
    $$ L_{geo} = \lambda_1 L_{ikonal} + \lambda_2 L_{depth} + \lambda_3 L_{normal} + \lambda_4 L_{smooth} + \lambda_5 L_{bubble} $$
    $$ L_1 = L_{rgb} + \lambda_{geo} L_{geo} + \lambda_{emi} L_{emi} $$
    with fixed weights $\lambda_{geo}=1, \lambda_{emi}=0.5, \lambda_2=0.1, \lambda_3=0.05$ [S11].

*   **FWD (S12):**
    $$ L = \lambda_{l2} L_{l2} + \lambda_c L_c $$
    where $\lambda_{l2}=5.0, \lambda_c=1.0$ [S12].

*   **Point-NeuS (S16):**
    $$ L = (L_{rgb} + 0.1 L_{eik}) + (\lambda_1 L_{usdf} + \lambda_2 L_{bias} + \lambda_3 L_{pc}) $$
    where $L_{eik} = \frac{1}{M \cdot N} \sum_{i,j=1}^{M \cdot N} \| \nabla f(p_{i,j}) - 1 \|^2$ and $L_{rgb} = \frac{1}{N} \sum_{i=1}^N |C_i - \hat{C}_i|$ [S16, unofficial].

*   **Dual-Buffer (S19):**
    $$ \mathcal{L}_{dual}(\hat{y}, \hat{y}', y) = \frac{1}{N} \sum_{i=0}^{N} \frac{(\hat{y}_i - y) \cdot (\hat{y}'_i - y)}{2} $$
    where $\hat{y}, \hat{y}'$ are two independent noisy estimates [S19, unofficial].

*   **Budget-Penalisation (S20):**
    A component added to the total loss that is low up to a target budget and rapidly increases if the cost exceeds it [S20].

**Parameters with Typical Values:**
*   $\lambda_{photo}$: 0.1 [S3, unofficial]
*   $\lambda_{reg}$: 1.0 [S3, unofficial]
*   $\lambda_{refD}$: 0.05 [S3, unofficial]
*   $\lambda_{KL}$: 0.001 [S7]
*   $\lambda_{tv}$: 0.01 [S7]
*   $\lambda_{rec}$: Not given in the sources.
*   $\lambda_{tv}$ (CATRF): Not given in the sources.
*   $\lambda_1$ (TriDF): Initial 0.001, final 0 [S10]
*   $\lambda_2$ (TriDF): Initial 0, final 1.0 [S10]
*   $\lambda_{geo}$: 1 [S11]
*   $\lambda_{emi}$: 0.5 [S11]
*   $\lambda_2$ (I2-SDF): 0.1 [S11]
*   $\lambda_3$ (I2-SDF): 0.05 [S11]
*   $\lambda_{l2}$: 5.0 [S12]
*   $\lambda_c$: 1.0 [S12]
*   $\lambda_1$ (Point-NeS): 1 [S16, unofficial]
*   $\alpha$ (S6): 5 for real-world, 1 for synthetic [S6]
*   $\beta$ (S6): 0.0008 [S6]
*   $\lambda_1$ (S5): 1e+2 [S5]
*   $\lambda_2$ (S5): 5e-3 [S5]

**Edge Cases and Pitfalls:**
*   **Weight Sensitivity:** Using 10x or 0.1x weights on surface constraints (e.g., $\mathcal{L}_{DC}, \mathcal{L}_{NCC}, \mathcal{L}_{Fit}$) degrades reconstruction accuracy by failing to balance with volume rendering constraints [S1].
*   **Noisy Gradients:** Using L2/MSE loss against a single noisy render yields biased gradients because the squared noise does not average to zero [S19, unofficial].
*   **Budget Excess:** In budget-penalisation, the detector design can exceed the target budget if the performance increase vastly surpasses the budget excess [S20].
*   **Discrete Selection:** Refreshing targets (e.g., depth candidates) every $R$ iterations avoids backpropagating through discrete selection, which can cause instability [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_total_loss(rendered_image, ground_truth_image, 
                       rendered_depth=None, ground_truth_depth=None,
                       scene_params=None, hyperparams=None):
    # 1. Photometric Loss (L2) [S7, S10, S12]
    l2_loss = sum((r - g)**2 for r, g in zip(rendered_image, ground_truth_image)) / len(rendered_image)
    
    # 2. Depth Loss (L1) [S3, unofficial][S9, S10]
    depth_loss = 0.0
    if rendered_depth is not None and ground_truth_depth is not None:
        depth_loss = sum(abs(r - g) for r, g in zip(rendered_depth, ground_truth_depth)) / len(rendered_depth)
        
    # 3. Regularization Losses
    reg_loss = 0.0
    
    # Total Variation (TV) on opacity [S7, S9]
    tv_loss = sum(abs(scene_params.opacity[i] - scene_params.opacity[i+1]) for i in range(len(scene_params.opacity)-1))
    reg_loss += hyperparams.get('lambda_tv', 0.0) * tv_loss
    
    # Eikonal Loss for SDF fields [S8, S11][S16, unofficial]
    if scene_params.has_sdf:
        # Enforces ||grad(f)|| = 1
        grad_sq = sum((scene_params.sdf_field[i+1] - scene_params.sdf_field[i])**2 for i in range(len(scene_params.sdf_field)-1))
        eikonal_loss = sum((grad_sq - 1)**2)
        reg_loss += hyperparams.get('lambda_eik', 0.1) * eikonal_loss
        
    # Sparsity Loss [S2, S5]
    sparsity_loss = sum(abs(scene_params.opacity[i]) for i in range(len(scene_params.opacity))) / len(scene_params.opacity)
    reg_loss += hyperparams.get('lambda_sparse', 0.0) * sparsity_loss
    
    # 4. Auxiliary Losses
    aux_loss = 0.0
    if hyperparams.get('use_kl', False):
        # KL Divergence for latent encoding [S7]
        kl_loss = sum(0.5 * (z**2 + 1) for z in scene_params.latent_z)
        aux_loss += hyperparams.get('lambda_kl', 0.001) * kl_loss
        
    if hyperparams.get('use_perceptual', False):
        # Perceptual Loss [S12]
        perceptual_loss = sum(abs(r - g) for r, g in zip(rendered_image, ground_truth_image))
        aux_loss += hyperparams.get('lambda_perceptual', 1.0) * perceptual_loss
        
    # 5. Aggregate
    lambda_photo = hyperparams.get('lambda_photo', 1.0)
    lambda_depth = hyperparams.get('lambda_depth', 0.0)
    
    total_loss = (lambda_photo * l2_loss + 
                  lambda_depth * depth_loss + 
                  reg_loss + 
                  aux_loss)
                  
    return total_loss
```

## Subtopics

### [Auxiliary Losses](4678-auxiliary-losses.md)
Auxiliary losses are regularization terms added to the total training objective in differentiable volume rendering to improve rendering quality, prevent overfitting, and enforce physical plausibility in particle trajectories. They distinguish themselves from the primary photometric reconstruction loss by supervising intermediate representations, such as per-point color or background probability distributions, rather than only the final rendered image. This method builds on [Total Loss Function](4177-total-loss-function.md) by providing specific components for stability and structure.

### [Loss Function Configuration](6782-loss-function-configuration.md)
Loss Function Configuration specifies the composition, weighting, and parameterization of the objective function used to optimize radiance fields and related 3D representations [G]. It balances pixel-wise fidelity, perceptual quality, geometric consistency, and regularization constraints to prevent artifacts such as sphere clumping or ambiguous scene decomposition. It sets itself apart from sibling methods by focusing on the selection and tuning of loss terms (e.g., replacing SSIM with L2, removing repulsion terms, or adjusting weights for specific stages) rather than deriving new loss metrics or defining the overall training schedule.

### [Total Variation Loss](7047-total-variation-loss.md)
Total Variation (TV) Loss is a regularization constraint applied to explicit feature volumes or bilateral grid parameters to enforce spatial smoothness in learned radiance fields. It penalizes large variations between adjacent elements in the grid tensors, encouraging smooth color transformations and reducing noise. It is distinct from photometric reconstruction losses by acting as a prior on the latent representation rather than the rendered output, and differs from Eikonal losses by operating on discrete grid values rather than continuous field gradients.

### [Discriminator Loss with Gradient Penalty](7695-discriminator-loss-with-gradient-penalty.md)
A regularization loss for training the discriminator in Generative Adversarial Networks (GANs) that enforces Lipschitz continuity by penalizing the gradient norm of the discriminator's output with respect to its input. It distinguishes itself from weight clipping or spectral normalization methods by using an explicit penalty term on the gradients of real samples, specifically stabilizing training in radiance-field optimization contexts like GANeRF.

### [Background Blending for Loss Computation](7719-background-blending-for-loss-computation.md)
This method blends the predicted RGB image with a resolved background color for accurate loss computation, particularly when the background is not black. It resolves the background configuration (e.g., `'last_sample'`, `'random'`, or explicit) and applies alpha-compositing to both the predicted and ground truth images before loss evaluation.

### [Loss Weight Configuration](7883-loss-weight-configuration.md)
Loss weight configuration determines the scalar coefficients used to balance the relative contributions of distinct loss terms within the total optimization objective of a radiance-field model. It solves the problem of conflicting optimization goals, such as prioritizing photometric accuracy against geometric consistency or balancing expert utilization in mixture-of-experts architectures. It is distinguished from sibling methods like [Total Variation Loss](7047-total-variation-loss.md) (which defines the penalty structure itself) and [Auxiliary Losses](4678-auxiliary-losses.md) (which define additional error metrics) by focusing exclusively on the scalar multipliers that scale these terms during gradient descent.

### [Photometric and Image Reconstruction Losses](9789-photometric-and-image-reconstruction-losses.md)
This family defines the objective terms used to align differentiable rendered images with ground-truth observations by minimizing pixel-wise or perceptual errors during radiance-field optimization. It sets itself apart from auxiliary regularization losses by focusing on direct data fidelity rather than structural smoothness or geometric constraints, and from discriminator losses by operating directly in pixel space rather than feature space [G].

### [Numerical Gradient Eikonal Loss](9954-numerical-gradient-eikonal-loss.md)
Numerical Gradient Eikonal Loss is a regularization term used in differentiable volume rendering and neural surface reconstruction to enforce that a predicted Signed Distance Field (SDF) satisfies the eikonal equation $\|\nabla f(\mathbf{x})\|_2 = 1$. It solves the problem of noisy or unstable higher-order derivatives (surface normals) when using hash-encoded fields, which are only piecewise smooth. Unlike analytical gradients, which suffer from locality issues in hash encoding due to non-differentiable rounding operations, numerical gradients distribute back-propagation updates beyond the local hash grid cell by sampling points along each axis around the query coordinate, enabling simultaneous optimization of multiple cells and enforcing surface normal consistency at a larger scale.

### [DeSplat Loss Function](12938-desplat-loss-function.md)
The DeSplat Loss Function is a composite regularization objective designed for decomposed Gaussian Splatting to eliminate distractor artifacts and enforce background smoothness in novel view synthesis. It extends the standard Gaussian Splatting loss by adding specific terms for distractor Gaussians and background color consistency, distinguishing it from standard photometric losses by explicitly modeling non-scene elements.

### [Energy Function for Optimization](13257-energy-function-for-optimization.md)
The Energy Function for Optimization evaluates candidate solutions in visibility-aware direct volume rendering to guide search-based optimization. It combines a coherence metric with a context metric to filter invalid candidates and select those that introduce new information while maintaining structural consistency with previously generated views.

### [Opacity and Coverage Constraints](20166-opacity-and-coverage-constraints.md)

### [Depth and Sparse Geometry Consistency](20167-depth-and-sparse-geometry-consistency.md)

### [Composite and Total Loss Functions](20168-composite-and-total-loss-functions.md)
This family defines the structural mechanism for aggregating multiple supervision signals into a single scalar value for optimizing differentiable volume rendering representations [G]. It solves the problem of balancing photometric fidelity, geometric consistency, semantic alignment, and regularization constraints during end-to-end training [G]. What sets this family apart from its siblings is that it serves as the structural definition for how individual loss components are combined, weighted, and scheduled, rather than defining the specific metric for a single signal [G].

### Curriculum Learning Loss
A curriculum learning loss that transitions from depth/photometric supervision to RGB supervision during training, controlled by an exponential schedule based on iteration count [S17]. The formula is $\mathcal {L}_{\text {final}} = 2^{\beta \cdot t} (\mathcal {L}_{\text {depth}} + \mathcal {L}_{\text {photo}}) + (1-2^{\beta \cdot t}) \mathcal {L}_{\text {rgb}}$, where $\beta = -1e5$ and $t$ is the current training iteration number [S17].

### Softmax Weighted Volume Rendering
A rendering equation that accumulates colors along a ray weighted by densities after applying softmax, used to speed up convergence [S18]. The total loss is the sum of contrastive loss and color loss: $L_{total} = L_{contrast} + L_{color}$ [S18].

### Dual-Buffer Loss
A loss function for material reconstruction using unbiased path tracing that cancels Monte Carlo noise by correlating errors from two independent noisy estimates against the ground truth, avoiding biased gradients from L2/MSE on single noisy renders [S19, unofficial]. It renders the scene twice with the same parameters but different random seeds to obtain two independent noisy estimates $\hat{y}$ and $\hat{y}'$, and correlates their errors against the ground-truth view $y$ [S19, unofficial]. The formula is $L_{dual}(\hat{y}, \hat{y}', y) = \frac{1}{N} \sum_{i=0}^{N} \frac{(\hat{y}_i - y) \cdot (\hat{y}'_i - y)}{2}$ [S19, unofficial]. Using L2/MSE loss against a single noisy render yields biased gradients because the squared noise does not average to zero [S19, unofficial].

### Budget-Penalisation Loss Function
A loss function component that penalizes detector cost exceeding a target budget [S20]. The function is low up to the target budget and rapidly increases if the detector exceeds it [S20]. The detector design can go over budget, but only if the increase in performance vastly surpasses the budget excess [S20].

### Static Total Loss
Applies annealing for the weights of auxiliary losses during training [S21]. It masks out all dynamic regions while applying these losses and the L2 reconstruction loss [S21].

## Operating characteristics
*   **Time and Memory Complexity:** The computation of the total loss is typically $O(N \cdot M)$ per iteration, where $N$ is the number of batch rays and $M$ is the number of sample points per ray [S16, unofficial]. Memory usage scales with the number of scene parameters $\Theta$ and the intermediate gradients stored for backpropagation [S7].
*   **Measured Performance:** Training can be computationally expensive [S7]. For example, Neural Volumes training takes about 10 days on a single NVIDIA Tesla V100 for 500,000 iterations [S7].
*   **Scaling:** The loss function scales with the complexity of the scene representation (e.g., voxel grid size, number of Gaussians) and the number of loss terms [S1, S2, S5, S7, S9, S10, S11, S12][S16, unofficial].
*   **Strengths and Limitations:** The primary strength is the ability to incorporate diverse priors (geometric, photometric, perceptual) into a single optimization framework [G]. A limitation is the sensitivity to hyperparameter weights $\lambda_i$, which require careful tuning to balance competing objectives [S1][S3, unofficial][S11].
*   **When to Use:** Use when optimizing differentiable volume rendering representations that require both data fidelity and structural regularization [G].
*   **When Not to Use:** Avoid if the scene representation is too simple to benefit from regularization or if computational resources are insufficient for the additional loss computations [G].

## Background
The Total Loss Function is a fundamental concept in differentiable volume rendering and neural radiance fields (NeRF) [G]. It originated with the introduction of NeRF [Mildenhall et al., 2020], which used a photometric loss to optimize a neural network representing a 3D scene [G]. Subsequent works have expanded the loss function to include geometric constraints (e.g., Eikonal loss for SDFs [Kerr et al., 2021]), perceptual losses [Zhang et al., 2018], and various regularization terms to improve reconstruction quality and training stability [S1, S2, S5, S7, S9, S10, S11, S12][S16, unofficial][S17, S18][S19, unofficial][S20, S21].

## Sources
[S1] Sensing Surface Patches in Volume Rendering for Inferring Signed Distance Functions, https://doi.org/10.1609/aaai.v39i4.32426, fetched 2026-10-26
[S2] City-on-Web: Real-Time Neural Rendering of Large-Scale Scenes on the Web, https://doi.org/10.1007/978-3-031-72970-6_22, fetched 2026-10-26
[S3] Advancing Structured Priors for Sparse-Voxel Surface Reconstruction, https://doi.org/10.48550/arxiv.2601.17720, fetched 2026-10-26 (unofficial)
[S4] DITTO-NeRF: Diffusion-based Iterative Text To Omni-directional 3D Model, https://arxiv.org/abs/2304.02827v1, fetched 2026-10-26 (unofficial)
[S5] Self-Calibrating, Fully Differentiable NLOS Inverse Rendering, https://doi.org/10.1145/3610548.3618140, fetched 2026-10-27
[S6] Time of the Flight of the Gaussians: Optimizing Depth Indirectly in Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52734.2025.01958, fetched 2026-10-26
[S7] Neural Volumes: Learning Dynamic Renderable Volumes from Images, https://arxiv.org/abs/1906.07751, fetched 2026-10-26
[S8] Neuralangelo: High-Fidelity Neural Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00817, fetched 2026-10-26
[S9] CATRF: Codec-Adaptive TriPlane Radiance Fields for Volumetric Content Delivery, https://doi.org/10.1109/cvprf71909.2026.00048, fetched 2026-10-30
[S10] TriDF: Triplane-Accelerated Density Fields for Few-Shot Remote Sensing Novel View Synthesis, https://doi.org/10.1109/tgrs.2025.3643432, fetched 2026-10-30
[S11] I 2 -SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs, https://doi.org/10.1109/cvpr52729.2023.01202, fetched 2026-11-01
[S12] FWD: Real-time Novel View Synthesis with Forward Warping and Depth, https://doi.org/10.1109/cvpr52688.2022.01526, fetched 2026-10-29
[S13] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
[S14] SOGS: Second-Order Anchor for Advanced 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.01043, fetched 2026-10-30
[S15] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
[S16] Point-NeuS: Point-Guided Neural Implicit Surface Reconstruction by Volume Rendering, https://doi.org/10.48550/arXiv.2310.07997, fetched 2026-10-30 (unofficial)
[S17] DBARF: Deep Bundle-Adjusting Generalizable Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00011, fetched 2026-10-29
[S18] ContraNeRF: Generalizable Neural Radiance Fields for Synthetic-to-real Novel View Synthesis via Contrastive Learning, https://doi.org/10.1109/cvpr52729.2023.01584, fetched 2026-10-29
[S19] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S20] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
[S21] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26

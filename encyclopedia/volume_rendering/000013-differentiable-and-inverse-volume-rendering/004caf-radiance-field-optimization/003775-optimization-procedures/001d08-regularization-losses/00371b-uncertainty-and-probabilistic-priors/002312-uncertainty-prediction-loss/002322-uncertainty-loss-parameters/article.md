# Uncertainty Loss Parameters

Also called: Uncertainty Loss Weights

## Overview
Uncertainty Loss Parameters are the scalar weights used to balance different components of an uncertainty-aware training objective in radiance field optimization. They determine the relative importance of fitting the observed data against the regularization of the predicted uncertainty estimates, ensuring the model learns reliable confidence scores rather than overfitting to noise [S1]. This method differs from sibling approaches like [Uniform and Gaussian Noise Models](5127-uniform-and-gaussian-noise-models.md) by explicitly parameterizing the trade-off between likelihood and uncertainty regularization, rather than assuming a fixed noise distribution [S1].

## How it works
The method defines a composite loss function $\mathcal{L}_{unct}$ composed of a squared error term ($\mathcal{L}_{SE}$) and a regularization term ($\mathcal{L}_0$), weighted by parameters $\alpha_1$ and $\alpha_2$ [S1].

**Inputs:**
- $\mathcal{R}$: Set of rays.
- $N$: Number of samples per ray.
- $\delta_{c_i}$: Predicted uncertainty for sample $i$ on ray $r$.
- $\alpha_1, \alpha_2$: Scalar weights.

**Outputs:**
- $\mathcal{L}_{unct}$: Total uncertainty loss value.

**Data Structures:**
- $\delta_{c_i}$: Scalar float representing uncertainty magnitude.

**Steps:**
1. Compute the squared error loss $\mathcal{L}_{SE}$ between the rendered prediction and ground truth (standard MSE or similar, implied by context of $\mathcal{L}_{SE}$ in [S1]).
2. Compute the regularization loss $\mathcal{L}_0$ to penalize non-zero uncertainty:
   $$ \mathcal{L}_0 = \sum_{r \in \mathcal{R}} \sum_{i=1}^N \max(\delta_{c_i}, 0) $$
   [S1]
3. Combine the losses using the weights:
   $$ \mathcal{L}_{unct} = \alpha_1 \mathcal{L}_{SE} + \alpha_2 \mathcal{L}_0 $$
   [S1]

**Parameters:**
- $\alpha_1$: Weight for the squared error term. Typical value: $1.0$ [S1].
- $\alpha_2$: Weight for the uncertainty regularization term. Typical value: $0.01$ [S1].

**Edge Cases and Pitfalls:**
- The regularization term $\mathcal{L}_0$ uses $\max(\delta_{c_i}, 0)$, implying $\delta_{c_i}$ should be non-negative. If the network outputs negative values, they are clamped to zero in the loss calculation [S1].
- The weights are unbalanced ($\alpha_1 \gg \alpha_2$) to allow larger penalties for points where uncertainty is lower than the loss, while lessening punishment for points where uncertainty is higher, facilitating the learning of uncertainty into the network [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_uncertainty_loss(rendered_values, ground_truth, predicted_uncertainties, alpha1=1.0, alpha2=0.01):
    """
    Computes the uncertainty loss for radiance field optimization.
    
    Args:
        rendered_values: Tensor of shape (num_rays, num_samples), predicted colors/intensities.
        ground_truth: Tensor of shape (num_rays, num_samples), target values.
        predicted_uncertainties: Tensor of shape (num_rays, num_samples), predicted uncertainty deltas.
        alpha1: Weight for the squared error term.
        alpha2: Weight for the regularization term.
        
    Returns:
        loss: Scalar tensor, the total uncertainty loss.
    """
    # Step 1: Compute Squared Error Loss (L_SE)
    # Note: The source [S1] refers to L_SE but does not explicitly define it beyond context.
    # Standard implementation assumes Mean Squared Error over all samples.
    squared_errors = (rendered_values - ground_truth) ** 2
    l_se = torch.sum(squared_errors)
    
    # Step 2: Compute Regularization Loss (L_0)
    # L_0 = sum(max(delta_ci, 0))
    # Clamp uncertainties to be non-negative before summing
    clamped_uncertainties = torch.clamp(predicted_uncertainties, min=0.0)
    l_0 = torch.sum(clamped_uncertainties)
    
    # Step 3: Combine with weights
    loss = alpha1 * l_se + alpha2 * l_0
    
    return loss
```

## Subtopics

### [Heteroscedastic Gaussian and Asinh Composite Loss](16858-heteroscedastic-gaussian-and-asinh-composite-loss.md)
The Heteroscedastic Gaussian and Asinh Composite Loss is a training objective for neural tomography that combines a heteroscedastic Gaussian image loss with a fixed-scale asinh image loss to optimize density and temperature fields under observational noise. It addresses the limitation of pure Gaussian losses in physical field reconstruction by incorporating a task-aware asinh term, which yields lower log-field mean absolute error (MAE) than Gaussian-only objectives.

### [Ray Hit Probability Loss](17241-ray-hit-probability-loss.md)
The Ray Hit Probability Loss supervises differentiable density field (DDF) models by enforcing that predicted ray hit probabilities match ground truth hits. It operates on the discrete probability mass function of ray intersections, using entropy to regularize the spatial concentration of the predicted surface toward peaked, unimodal distributions. It builds on [Uncertainty Loss Parameters](2965-uncertainty-loss-parameters.md) and differs from the [Heteroscedastic Gaussian and Asinh Composite Loss](16858-heteroscedastic-gaussian-and-asinh-composite-loss.md) by focusing on hit distribution entropy rather than heteroscedastic uncertainty modeling [G].

### Pixel-Wise Uncertainty with Volumetric Rendering
This variant computes pixel-wise uncertainties by examining diagonal Hessians along the casted ray for volumetric rendering, leveraging the correspondence between parameters and spatial locations in Radiance Field models [S2]. Let $G_n$ be the submatrix of the Hessian $H''[w^*|D_{train}]$ containing rows and columns corresponding to parameters at location $n$. The uncertainty for a ray $r$ is calculated as:
$$ U(r) = \sum_{n=1}^{N} T_i (1 - \exp(-\sigma_n \delta_n)) \text{tr}(G_n) $$
[S2]
This uncertainty is relative and derived from observed information on model parameters; it does not involve metric scales. To estimate absolute uncertainties (e.g., on depth maps), the uncertainty must be denormalized by the depth $d_n$ [S2].

### Confidence-Guided 3D Wavelet Regularization
This method applies a 3D wavelet transform to local volumetric blocks and enhances high-frequency details where ray confidence is high, while suppressing them where confidence is low, to recover details blurred by heavy tails [S3]. During training, a local volumetric block $V$ is sampled and transformed: $W(V) = \{B_0, B_1, \dots, B_{M_b-1}\}$, where $B_0$ is low-frequency and the rest are high-frequency [S3]. The method focuses on mid-frequency subbands (indices 1 to 6 in an 8-subband decomposition) which capture structured features [S3]. For each selected subband, the high-frequency strength $g(p)$ (gradient magnitude) is computed for each voxel $p$ [S3]. A K-nearest neighbor search over primitives retrieves indices $N_K(p)$ of the $K$ closest primitives with confidence $c_j$ [S3]. The enhancement $E$ and suppression $S$ contributions are averaged over all voxels to compute the loss $\mathcal{L}_{wavelet} = \lambda_{supp}S - \lambda_{enh}E$ [S3]. The parameter $K$ is the number of nearest neighbors [S3].

## Operating characteristics
- **Time Complexity:** The base uncertainty loss computation is linear with respect to the number of samples $N$ and rays $|\mathcal{R}|$ [S1]. The Hessian-based pixel-wise uncertainty calculation [S2] requires computing or accessing diagonal Hessian elements, which can be expensive depending on the model size and whether approximations (like Fisher Information) are used. The wavelet regularization [S3] adds overhead for sampling blocks, performing 3D DWT, and KNN searches.
- **Memory Complexity:** Requires storing predicted uncertainties $\delta_{c_i}$ for all samples [S1]. The Hessian-based method [S2] requires storing or computing submatrices $G_n$ for each location, which can be memory-intensive for large scenes.
- **Strengths:** Allows flexible balancing of data fidelity and uncertainty regularization [S1]. The Hessian-based approach [S2] provides a principled, relative measure of uncertainty based on model confidence. The wavelet method [S3] effectively recovers high-frequency details in sparse-view scenarios.
- **Limitations:** The relative nature of the Hessian-based uncertainty [S2] requires post-processing (denormalization) for metric accuracy. The wavelet method [S3] depends on the quality of confidence scores and the choice of $K$ and subbands.
- **When to use:** Use when training neural radiance fields or tomography models where reliable uncertainty estimates are required for downstream tasks like active view selection or sparse-view reconstruction.

## Background
The concept of weighting uncertainty loss components originates from efforts to train neural networks to predict not just values but also their own confidence [S1]. The specific parameters $\alpha_1=1.0$ and $\alpha_2=0.01$ were introduced in the context of Recursive-NeRF to handle the difficulty of shallow networks predicting accurate uncertainty directly [S1]. The Hessian-based approach [S2] draws from Fisher Information Matrix methods for active view selection, linking parameter uncertainty to rendering uncertainty. The wavelet regularization [S3] was developed to address the blurring effects of heavy-tailed distributions (like Student's t) in sparse-view CT reconstruction.

## Sources
[S1] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S2] FisherRF: Active View Selection and Mapping with Radiance Fields Using Fisher Information, https://doi.org/10.1007/978-3-031-72624-8_24, fetched 2026-10-31
[S3] TR-GS: High-Fidelity Sparse-View CT Volumetric Rendering via t-Distribution Gaussian Splatting and Ray-Confidence Modeling, https://doi.org/10.1145/3767308.3835527, fetched 2026-10-27

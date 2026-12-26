# SpotLessSplats (SLS)

## Overview
SpotLessSplats (SLS) is a robust optimization framework for 3D Gaussian Splatting (3DGS) that enables high-quality reconstruction of casually captured scenes containing transient distractors (e.g., moving people, wind-blown elements) [S1]. It distinguishes itself from prior methods like RobustNeRF and NeRF-W by leveraging pre-trained 2D foundation model features for semantic outlier detection rather than relying solely on photometric RGB residuals, which often misclassify transients with colors similar to the background [S1]. SLS integrates semantic masking with a sparsification strategy called Utilization-Based Pruning (UBP) to reduce Gaussian count and training compute while maintaining reconstruction fidelity [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of posed images $\{I_n\}_{n=1}^N$ from a casual capture (not strictly static or 3D-consistent); a pre-trained 2D foundation model for feature extraction; initial 3D Gaussian parameters [S1].
*   **Outputs:** Optimized 3D Gaussian scene representation (positions, covariances, opacities, colors, spherical harmonics coefficients) and inlier masks for training images [S1].

**Data Structures:**
1.  **3D Gaussians:** Standard 3DGS representation [G]. Each Gaussian $g$ has position $\mathbf{x}_g$, covariance $\Sigma_g$, opacity $\alpha_g$, color $\mathbf{c}_g$, and SH coefficients [S1].
2.  **Feature Maps:** Semantic feature maps $F_n$ extracted from each input image $I_n$ using the foundation model [S1].
3.  **Histogram Buckets:** An array of $B$ buckets storing population counts for residual magnitudes, used to estimate the generalized median $\rho$. Bucket width is $10^{-3}$ [S1].
4.  **MLP Classifier:** A lightweight MLP $H$ with parameters $\theta^{(t)}$ for predicting pixel-wise inlier probabilities [S1].
5.  **Utilization Tracker:** Accumulated gradient statistics for each Gaussian $g$ to compute utilization $u_g$ [S1].

**Parameters:**
*   $\tau$: Percentile threshold for generalized median $\rho$. Typical values: 0.5 or 0.9 [S1].
*   $\kappa$: Pruning threshold for utilization. Value: $10^{-8}$ [S1].
*   $T$: Steps between utilization calculations. Value: 100 [S1].
*   $|N_T(t)|$: Number of images accumulated for utilization calculation. Value: 100 [S1].
*   $\lambda$: Weight for regularization loss in MLP training. Value: 0.5 [S1].
*   $B$: Number of histogram buckets for residual distribution. Not given in the sources.

**Numbered Steps:**

1.  **Feature Extraction:** For each training image $I_n$, compute semantic feature map $F_n$ using a pre-trained 2D foundation model (e.g., [Tang et al. 2023]) [S1].
2.  **Photometric Baseline Masking:**
    *   Render the current 3DGS model to obtain $\hat{I}_n$ [S1].
    *   Compute pixel-wise 1-norm residual $R_n = \|I_n - \hat{I}_n\|_1$ [S1].
    *   Update the global histogram of residuals using a discounted update to maintain a moving estimate of the distribution [S1].
    *   Compute the generalized median $\rho$ as the $\tau$-quantile of the histogram population [S1].
    *   Compute the initial inlier mask $M_n^{(t)}$:
        $$ M_n^{(t)} = \mathbb{1}\{R_n > \rho\} \circledast B_{3\times3} > 0.5 $$
        where $\mathbb{1}$ is the indicator function, $\circledast$ denotes convolution with a normalized $3 \times 3$ box filter $B_{3\times3}$, and the condition $> 0.5$ implies a majority vote within the filter window [S1].
3.  **Spatio-Temporal Clustering (SLS-MLP):**
    *   Define self-supervision labels $U^{(t)}$ and $L^{(t)}$ from $M_n^{(t)}$ using $\tau=0.5$ and $\tau=0.9$ respectively:
        $$ U^{(t)} = M_n^{(t)}(\tau=0.5) $$
        $$ L^{(t)} = M_n^{(t)}(\tau=0.9) $$
    *   Train the MLP classifier $H(F; \theta^{(t)})$ to predict inlier probabilities $M_{mlp}^{(t)}$. The loss function is:
        $$ L(\theta^{(t)}) = L_{sup}(\theta^{(t)}) + \lambda L_{reg}(\theta^{(t)}) $$
        where:
        $$ L_{sup}(\theta^{(t)}) = \max(U^{(t)} - H(F; \theta^{(t)}), 0) + \max(H(F; \theta^{(t)}) - L^{(t)}, 0) $$
        and $L_{reg}$ minimizes the Lipschitz constant of $H$ as defined in [Liu et al. 2022, Eq. (13)] [S1].
    *   Interleave MLP training with 3DGS optimization: fix one while optimizing the other [S1].
    *   Use $M_{mlp}^{(t)}$ as the final inlier/outlier mask for 3DGS training [S1].
4.  **3DGS Optimization:**
    *   Perform standard 3DGS rasterization and rendering using the mask $M_{mlp}^{(t)}$ to weight the photometric loss [S1].
5.  **Utilization-Based Pruning (UBP):**
    *   Every $T=100$ steps, compute the utilization $u_g$ for each Gaussian $g$:
        $$ u_g = \sum_{t \in N_T(t)} \mathbb{E}_{w,h} \left[ M_{h,w}^{(t)} \cdot \left( \frac{\partial \hat{I}_{h,w}^{(t)}}{\partial x_g} \right)^2 \right] $$
        where the expectation is over pixels $(w,h)$ in the image, and the sum is over the accumulated set of $|N_T(t)|=100$ images [S1]. The gradient is computed with respect to the *projected* splat position $x_g$, not the 3D position [S1].
    *   Prune Gaussians where $u_g < \kappa$ ($10^{-8}$) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpotLessSplats:
    def __init__(self, num_buckets=1000, tau=0.5, kappa=1e-8, T=100, n_accum_images=100, lambda_reg=0.5):
        self.num_buckets = num_buckets
        self.tau = tau
        self.kappa = kappa
        self.T = T
        self.n_accum_images = n_accum_images
        self.lambda_reg = lambda_reg
        
        # Histogram for generalized median
        self.bucket_width = 1e-3
        self.bucket_counts = torch.zeros(num_buckets)
        self.discount_factor = 0.99  # Standard fast median filter decay [G]
        
        # MLP Classifier for semantic masking
        # 1x1 convs acting i.i.d. across pixels [S1]
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1) # Output probability
        )
        
        # 3DGS parameters (simplified representation)
        self.gaussians = None # Position, Covariance, Opacity, Color, SH
        
        # Accumulator for utilization
        self.utilization_accum = None
        self.step_count = 0
        self.accumulated_images = []

    def extract_features(self, image):
        # Forward pass through frozen pre-trained 2D foundation model to extract semantic features F_n [S1]
        # Returns semantic feature maps F_n [G]
        return self.foundation_model(image)

    def update_residual_histogram(self, residuals):
        # Discretize residuals into buckets [S1]
        # Residuals are pixel-wise 1-norm: ||I - I_hat||_1 [S1]
        bucket_indices = (residuals / self.bucket_width).long().clamp(0, self.num_buckets - 1)
        
        # Discounted update [S1]
        self.bucket_counts *= self.discount_factor
        self.bucket_counts.scatter_add_(0, bucket_indices.flatten(), 1.0)

    def compute_generalized_median(self, tau):
        # Compute cumulative sum and find tau-quantile [S1]
        cum_counts = torch.cumsum(self.bucket_counts, dim=0)
        total = cum_counts[-1]
        threshold = tau * total
        median_bucket = torch.argmax((cum_counts >= threshold).float())
        return median_bucket * self.bucket_width

    def compute_photometric_mask(self, residuals, median_rho):
        # M_n = 1{R_n > rho} convolved with 3x3 box filter > 0.5 [S1]
        raw_mask = (residuals > median_rho).float()
        # Convolution with normalized 3x3 box filter
        kernel = torch.ones(1, 1, 3, 3) / 9.0
        mask = F.conv2d(raw_mask.unsqueeze(1), kernel, padding=1).squeeze(1)
        inlier_mask = (mask > 0.5).float()
        return inlier_mask

    def train_mlp(self, features, u_labels, l_labels):
        # L_sup = max(U - H, 0) + max(H - L, 0) [S1]
        # U is mask with tau=0.5, L is mask with tau=0.9 [S1]
        pred = self.mlp(features)
        loss_sup = torch.maximum(u_labels - pred, torch.zeros_like(pred)) + \
                   torch.maximum(pred - l_labels, torch.zeros_like(pred))
        loss_sup = loss_sup.mean()
        
        # L_reg: Lipschitz regularization [Liu et al. 2022, Eq. (13)] [S1]
        # Implementation details not provided in sources [G]
        loss_reg = torch.tensor(0.0) 
        loss = loss_sup + self.lambda_reg * loss_reg
        loss.backward()
        # Optimizer step for MLP parameters theta [S1]

    def compute_utilization(self, gaussians, masks, rendered_images):
        # u_g = sum_t E_{w,h} [ M_{h,w} * (d I_hat / d x_g)^2 ] [S1]
        # Gradient w.r.t projected splat position x_g [S1]
        # Accumulate over |N_T(t)|=100 images [S1]
        total_util = torch.zeros(len(gaussians), device=rendered_images.device)
        for img_idx in range(len(masks)):
            # Standard 3DGS forward/backward pass to get dI_hat/dx_g [G]
            grad_proj_pos = self.get_gradient_wrt_projected_position(gaussians, rendered_images[img_idx])
            # Weight by mask and average over spatial dimensions
            weighted_grad = masks[img_idx] * (grad_proj_pos ** 2)
            total_util += weighted_grad.mean(dim=(1, 2))
        return total_util

    def prune_gaussians(self, utilization):
        # Prune if u_g < kappa [S1]
        keep_mask = utilization >= self.kappa
        # Remove Gaussians not in keep_mask [G]
        pass

    def step(self, images, poses):
        self.step_count += 1
        
        # 1. Render and compute residuals
        rendered_images = render_3dgs(self.gaussians, poses)
        # 1-norm residual across color channels [S1]
        residuals = torch.sum(torch.abs(images - rendered_images), dim=1) 
        
        # 2. Update histogram and compute medians for tau=0.5 and tau=0.9
        self.update_residual_histogram(residuals)
        rho_05 = self.compute_generalized_median(tau=0.5)
        rho_09 = self.compute_generalized_median(tau=0.9)
        
        # 3. Compute photometric masks
        M_tau_05 = self.compute_photometric_mask(residuals, rho_05)
        M_tau_09 = self.compute_photometric_mask(residuals, rho_09)
        
        # 4. Train MLP (interleaved) [S1]
        features = self.extract_features(images)
        self.train_mlp(features, M_tau_05, M_tau_09)
        
        # 5. Get semantic mask
        M_semantic = self.mlp(features)
        
        # 6. Optimize 3DGS with semantic mask
        optimize_3dgs(self.gaussians, images, poses, M_semantic)
        
        # 7. Utilization-Based Pruning
        if self.step_count % self.T == 0:
            self.accumulated_images.append(rendered_images)
            if len(self.accumulated_images) > self.n_accum_images:
                self.accumulated_images.pop(0)
            utilization = self.compute_utilization(self.gaussians, self.accumulated_images, self.accumulated_images)
            self.prune_gaussians(utilization)

def render_3dgs(gaussians, poses):
    # Standard 3DGS alpha-blending rasterization along view direction [G]
    pass

def optimize_3dgs(gaussians, images, poses, mask):
    # Standard 3DGS parameter update using masked photometric loss [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Skewed Residual Distribution:** Outliers may be skewed between images. The histogram tracking with discounted updates mitigates this [S1].
*   **Overfitting to Premature Model:** The robust mask can overfit to a premature 3DGS model. Interleaved training and semantic features help avoid this [S1].
*   **Memory Intensity:** Computing gradients w.r.t. 3D positions is memory-intensive. Using gradients w.r.t. *projected* splat positions reduces memory usage [S1].
*   **Opacity Reset Interference:** Standard opacity reset interferes with residual distribution tracking. UBP replaces opacity reset to avoid this [S1].

## Operating characteristics
*   **Time Complexity:** Training time is reduced by at least 2× and inference time is reduced by 3× [S1].
*   **Memory Complexity:** Scene representation is compressed by 2× to 6× (Gaussian count reduced by 2× to 4×) [S1].
*   **Performance:** Achieves state-of-the-art reconstruction quality on casually captured scenes [S1]. Effectively removes floaters and transient objects [S1].
*   **Strengths:** Robust to transient distractors; does not require manual hyperparameter tuning for blur kernels or regularizers like RobustNeRF; reduces compute and memory costs [S1].
*   **Limitations:** Requires pre-trained 2D foundation model for feature extraction [S1].
*   **When to Use:** Casual captures with moving people, wind-blown elements, or inconsistent lighting [S1].
*   **When Not to Use:** Highly controlled environments with perfect 3D consistency (standard 3DGS is sufficient) [S1].

## Background
*   **Origin:** Introduced by Sara Sabour, Lily Goli, George Kopanas, Mark Mathews, and Dmitry Lagun in "SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting" [S1].
*   **History:** Builds on prior work in robust NeRF optimization (RobustNeRF, NeRF-W) and 3D Gaussian Splatting [S1]. Addresses limitations of RGB-residual-based masking which fails when distractors have colors similar to the background [S1].
*   **Usage:** Used for 3D scene reconstruction from casual captures, such as videos with transient occluders [S1].

## Sources
[S1] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27

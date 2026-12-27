# TensoRF Training Loop

Also called: TensoRF Optimization

## Overview
The TensoRF Training Loop is the iterative optimization procedure used to minimize the L2 rendering loss of a tensorial radiance field, using ground truth pixel colors as supervision [S1, unofficial]. It differs from standard NeRF training by explicitly managing orthogonal and total variation (TV) regularizations on the factorized feature planes and vectors, and by supporting dynamic resolution updates via an alpha mask [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training dataset (images, poses, intrinsics), bounding box (`aabb`), near/far clipping distances (`near_far`), background color flag (`white_bg`), and NDC ray flag (`ndc_ray`) [S1, unofficial].
*   **Outputs:** Optimized TensoRF model parameters (density and appearance components) [S1, unofficial].

**Data Structures:**
The model `tensorf` stores parameters defined at initialization: `density_n_comp`, `appearance_n_comp`, `app_dim`, `shadingMode`, `alphaMask_thres`, `density_shift`, `distance_scale`, `pos_pe`, `view_pe`, `fea_pe`, `featureC`, `step_ratio`, and `fea2denseAct` [S1, unofficial]. The training data is stored in `allrays` (ray origins and directions) and `allrgbs` (ground truth colors) [S1, unofficial].

**Parameters:**
*   `N_voxel_init`: Initial number of voxels [S1, unofficial].
*   `nSamples`: Number of samples per ray, calculated as $\min(\text{args.nSamples}, \text{cal\_n\_samples}(\text{reso\_cur}, \text{args.step\_ratio}))$ [S1, unofficial].
*   `lr_decay_target_ratio`: Target learning rate ratio for decay [S1, unofficial].
*   `Ortho_weight`: Weight for orthogonal regularization [S1, unofficial].
*   `L1_weight_inital`: Initial weight for L1 density regularization [S1, unofficial].
*   `TV_weight_density`: Initial weight for TV density regularization [S1, unofficial].
*   `TV_weight_app`: Initial weight for appearance regularization [S1, unofficial].

**Numbered Steps:**
1.  Initialize the dataset and load train/test data. Extract `aabb`, `near_far`, `white_bg`, and `ndc_ray` [S1, unofficial].
2.  Initialize the `tensorf` model with the parameters listed above [S1, unofficial].
3.  Calculate the learning rate decay factor: $\text{lr\_factor} = \text{args.lr\_decay\_target\_ratio}^{(1/\text{args.lr\_decay\_iters})}$ [S1, unofficial].
4.  If not using NDC, filter rays: `allrays, allrgbs = tensorf.filtering_rays(allrays, allrgbs, bbox_only=True)` [S1, unofficial].
5.  Initialize a `SimpleSampler` for ray batching [S1, unofficial].
6.  For each iteration:
    a.  Get ray indices: `ray_idx = trainingSampler.nextids()` [S1, unofficial].
    b.  Fetch rays and RGBs: `rays_train, rgb_train = allrays[ray_idx], allrgbs[ray_idx].to(device)` [S1, unofficial].
    c.  Render: `rgb_map, alphas_map, depth_map, weights, uncertainty = renderer(rays_train, tensorf, chunk=args.batch_size, N_samples=nSamples, white_bg=white_bg, ndc_ray=ndc_ray, device=device, is_train=True)` [S1, unofficial].
    d.  Compute MSE loss: $\text{loss} = \text{torch.mean}((\text{rgb\_map} - \text{rgb\_train})^2)$ [S1, unofficial].
    e.  Add Orthogonal regularization if `Ortho_reg_weight > 0`: $\text{loss\_reg} = \text{tensorf.vector\_comp\_diffs}()$; $\text{total\_loss} += \text{Ortho\_reg\_weight} \times \text{loss\_reg}$ [S1, unofficial].
    f.  Add L1 density regularization if `L1_reg_weight > 0`: $\text{loss\_reg\_L1} = \text{tensorf.density\_L1}()$; $\text{total\_loss} += \text{L1\_reg\_weight} \times \text{loss\_reg\_L1}$ [S1, unofficial].
    g.  Add TV density regularization if `TV_weight_density > 0`: Decay weight by `lr_factor`, compute $\text{loss\_tv} = \text{tensorf.TV\_loss\_density}(\text{tvreg}) \times \text{TV\_weight\_density}$, add to `total_loss` [S1, unofficial].
    h.  Add TV appearance regularization if `TV_weight_app > 0`: Decay weight by `lr_factor`, compute $\text{loss\_tv} = \text{tensorf.TV\_loss\_app}(\text{tvreg}) \times \text{TV\_weight\_app}$, add to `total_loss` [S1, unofficial].
    i.  Backpropagate and step optimizer: `optimizer.zero_grad(); total_loss.backward(); optimizer.step()` [S1, unofficial].
    j.  Update learning rate for all parameter groups: `param_group['lr'] = param_group['lr'] * lr_factor` [S1, unofficial].
7.  Periodically evaluate test PSNR and log metrics to TensorBoard [S1, unofficial].
8.  If iteration is in `update_AlphaMask_list`, update volume resolution if current voxel count $< 256^3$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_tensorf(dataset, args, device):
    # 1. Initialize data and model
    aabb, near_far, white_bg, ndc_ray = dataset.get_metadata()
    model = TensoRFModel(
        density_n_comp=args.density_n_comp,
        appearance_n_comp=args.appearance_n_comp,
        app_dim=args.app_dim,
        near_far=near_far,
        shadingMode=args.shadingMode,
        alphaMask_thres=args.alphaMask_thres,
        density_shift=args.density_shift,
        distance_scale=args.distance_scale,
        pos_pe=args.pos_pe,
        view_pe=args.view_pe,
        fea_pe=args.fea_pe,
        featureC=args.featureC,
        step_ratio=args.step_ratio,
        fea2denseAct=args.fea2denseAct
    )
    
    # 2. Setup learning rate decay
    lr_factor = args.lr_decay_target_ratio ** (1.0 / args.lr_decay_iters)
    
    # 3. Filter rays if not NDC
    if not ndc_ray:
        allrays, allrgbs = model.filtering_rays(dataset.allrays, dataset.allrgbs, bbox_only=True)
    else:
        allrays, allrgbs = dataset.allrays, dataset.allrgbs
        
    # 4. Initialize sampler
    sampler = RayBatchSampler(allrays)
    
    for iteration in range(args.max_iters):
        # 5. Get ray indices
        ray_idx = sampler.nextids()
        
        # 6. Fetch rays and RGBs
        rays_train = allrays[ray_idx]
        rgb_train = allrgbs[ray_idx]
        
        # 7. Render
        n_samples = min(args.nSamples, cal_n_samples(model.reso_cur, args.step_ratio))
        rgb_map, alphas_map, depth_map, weights, uncertainty = volume_render(
            rays_train, model, 
            chunk=args.batch_size, 
            N_samples=n_samples,
            white_bg=white_bg, 
            ndc_ray=ndc_ray, 
            device=device, 
            is_train=True
        )
        
        # 8. Compute MSE loss
        loss = sum((rgb_map - rgb_train) ** 2) / len(rgb_map)
        total_loss = loss
        
        # 9. Orthogonal regularization
        if args.Ortho_reg_weight > 0:
            loss_reg = model.vector_comp_diffs()
            total_loss += args.Ortho_reg_weight * loss_reg
            
        # 10. L1 density regularization
        if args.L1_reg_weight > 0:
            loss_reg_L1 = model.density_L1()
            total_loss += args.L1_reg_weight * loss_reg_L1
            
        # 11. TV density regularization
        if args.TV_weight_density > 0:
            current_tv_weight = args.TV_weight_density * lr_factor
            tvreg = TVLoss(TVLoss_weight=current_tv_weight)
            loss_tv = model.TV_loss_density(tvreg)
            total_loss += loss_tv
            
        # 12. TV appearance regularization
        if args.TV_weight_app > 0:
            current_tv_weight = args.TV_weight_app * lr_factor
            tvreg = TVLoss(TVLoss_weight=current_tv_weight)
            loss_tv = model.TV_loss_app(tvreg)
            total_loss += loss_tv
            
        # 13. Backpropagate and step
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # 14. Update learning rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * lr_factor
            
        # 15. Evaluate and log
        if iteration % args.eval_interval == 0:
            evaluate_test_set(model, dataset, iteration)
            log_metrics(iteration, total_loss.item())
            
        # 16. Update Alpha Mask
        if iteration in args.update_AlphaMask_list:
            if model.get_voxel_count() < 256**3:
                model.update_volume_resolution()

class TVLoss(nn.Module):
    def __init__(self, TVLoss_weight=1):
        super(TVLoss, self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:, :, 1:, :])
        count_w = max(self._tensor_size(x[:, :, :, 1:]), 1)
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x-1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x-1]), 2).sum()
        return self.TVLoss_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    def _tensor_size(self, t):
        return t.size()[1] * t.size()[2] * t.size()[3]

class RayBatchSampler:
    def __init__(self, rays):
        self.rays = rays
        self.idx = 0
    def nextids(self):
        # Returns a batch of ray indices
        return [i for i in range(self.idx, min(self.idx + args.batch_size, len(self.rays)))]

def volume_render(rays, model, chunk, N_samples, white_bg, ndc_ray, device, is_train):
    # Performs volume rendering along rays using the tensorf model
    return model.render(rays, N_samples, white_bg, ndc_ray, device, is_train)

def cal_n_samples(reso_cur, step_ratio):
    # Calculates samples based on resolution and step ratio
    return int(reso_cur * step_ratio)

def evaluate_test_set(model, dataset, iteration):
    # Computes test PSNR and logs to TensorBoard
    pass

def log_metrics(iteration, loss):
    # Logs metrics to TensorBoard
    pass
```

**Formulas:**
*   Learning Rate Decay: $\text{lr\_factor} = \text{args.lr\_decay\_target\_ratio}^{(1/\text{args.lr\_decay\_iters})}$ [S1, unofficial].
*   MSE Loss: $\text{loss} = \frac{1}{N} \sum_{i=1}^{N} (\text{rgb\_map}_i - \text{rgb\_train}_i)^2$ [S1, unofficial].
*   TV Loss (Density/Appearance): Implemented as the sum of squared differences between adjacent elements in the feature planes, normalized by batch size and spatial dimensions, as defined in the `TVLoss` module [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Alpha Mask Update:** The volume resolution is only updated if the current voxel count is less than $256^3$ [S1, unofficial].
*   **TV Weight Decay:** TV regularization weights must be decayed by `lr_factor` at each step to prevent over-regularization as learning progresses [S1, unofficial].

## Subtopics

### [NeuManifold](9771-neumanifold.md)
NeuManifold is a three-stage pipeline for reconstructing neural watertight manifolds with efficient, high-quality rendering support. It solves the problem of generating high-fidelity 3D meshes from 2D images by combining the robust initialization of volume rendering with the geometric precision of differentiable rasterization. Unlike pure volumetric methods, it produces explicit triangle meshes; unlike pure mesh-based methods, it avoids the artifacts caused by linear interpolation in non-linear density fields by using a differentiable marching cubes algorithm.

### [Separable Component-Wise Convolution for Joint Pose Optimization](10576-separable-component-wise-convolution-for-joint-pose-optimiza.md)
This method enables robust joint optimization of camera poses and decomposed low-rank tensorial radiance fields by controlling the frequency spectrum of the scene representation. It prevents premature high-frequency signals in the voxel volume from causing camera poses to get stuck in local minima, a failure mode common in naive joint optimization. It sets itself apart from hash-encoding-based methods by specifically leveraging the separability of the input low-rank tensor signal, making it more efficient than traditional separable convolution kernels.

### StyleTRF
StyleTRF is a method for stylized view generation that decouples style adaptation from view capture by fine-tuning the appearance component of a pre-optimized Tensorial Radiance Field (TensoRF) using sparse stylized priors [S1, unofficial]. It sets itself apart from joint optimization methods like SNeRF by freezing the geometric density parameters of the scene representation, thereby preserving crisp geometry while adapting appearance, and by using a deterministic CNN-based stylization module (Johnson et al.) to ensure 3D consistency across viewpoints [S1, unofficial].

### [TensoRF Decomposition Models](13296-tensorf-decomposition-models.md)
This family defines the tensor decomposition strategies used to factorize the radiance field density and color fields in TensoRF, balancing storage efficiency against rendering quality. It differs from sibling methods like [NeuManifold](9771-neumanifold.md) or [StyleTRF](11815-styletrf.md) by explicitly structuring the low-rank approximation into discrete rank groups (rank-residual learning) and offering specific variants (CP, HY, HY-S) to control the ratio of vector- to matrix-based components.

### [Coarse-to-fine feature grid](15277-coarse-to-fine-feature-grid.md)
A training optimization scheme that reduces initial training cost and regularizes feature matrices and vectors by initializing a 3D feature grid at a coarse resolution and progressively upscaling it to higher resolutions. It improves model convergence and makes camera refinement more effective compared to training at full resolution from the start. Unlike static grid methods, this approach dynamically adapts the spatial detail of the feature representation during the optimization process.

### [Codec-Adaptive TriPlane Radiance Fields](17898-codec-adaptive-triplane-radiance-fields.md)
Codec-Adaptive TriPlane Radiance Fields (CATRF) is a compression framework for plane-factorized radiance fields that optimizes neural features directly in the decoded space of a standard video or image codec. It solves the problem of severe rendering degradation at low bitrates by integrating a real codec round-trip (JPEG, VP9, HEVC, or AV1) into the training loop via a Straight-Through Estimator (STE). Unlike Codec-Agnostic (CA) methods that compress features after training, or Learned-Codec-in-the-Loop (LCL) methods that require shipping scene-specific neural decoder parameters, CATRF adapts features to real codec distortions without introducing any learned codec parameters or entropy models.

### [TensoRF with Density-Shift Fix](18750-tensorf-with-density-shift-fix.md)
TensoRF with Density-Shift Fix is a parameter correction for the TensoRF [13296-tensorf-decomposition-models.md] density parameterization that prevents the density field from collapsing to zero during training. It replaces the default configuration ($\Delta = -10, s = 25$) which causes degenerate attenuation geometry and zero gradient flow, with a corrected configuration ($\Delta = 0, s = 1$) that stabilizes volumetric reconstruction and thresholding. Unlike the default TensoRF which may achieve high photometric fidelity (PSNR 32.0 dB) but unstable geometry, this fix yields stable volumetric errors across adjacent percentiles.

### TensoIR
TensoIR is a differentiable inverse rendering method that reconstructs geometry, material properties (albedo, roughness), and lighting from multi-view images by combining radiance field rendering with physically-based shading [S1, unofficial]. It solves the problem of jointly optimizing scene appearance and illumination without explicit geometry inputs, leveraging the efficiency of tensor factorization [S1, unofficial]. It differs from its parent [TensoRF Training Loop](8644-tensorf-training-loop.md) by introducing a physically-based rendering path that estimates surface points from volume density and computes indirect lighting via secondary ray sampling, while maintaining the low-rank tensor structure for memory efficiency [S1, unofficial].

### ZeroRF
ZeroRF is a per-scene optimization method for sparse-view 360° reconstruction that integrates a tailored Deep Image Prior into a factorized NeRF representation, specifically TensoRF-VM [S1, unofficial]. It parametrizes spatial feature grids using untrained deep generator networks driven by frozen standard Gaussian noise, eliminating the need for pretraining, handcrafted regularization, or progressive upsampling [S1, unofficial]. Unlike generalizable NeRFs or methods relying on pretrained priors (e.g., RegNeRF, DietNeRF), ZeroRF avoids data bias and resolution limits, while outperforming non-pretrained priors (e.g., InfoNeRF, FlipNeRF) in robustness and quality on both synthetic and real-world data [S1, unofficial].

### TensoRF Downsampling
Downsamples both train and test data by a factor of 4 [S2, unofficial]. Training iterations are reduced to 2,500 (vs. 30,000 in original TensoRF paper) [S2, unofficial]. Tested on the Synthetic Lego scene from NeRF dataset [4] with 100 training views and 200 test views [S2, unofficial].

### Depth Supervised TensoRF
Applies depth supervision loss during training [S2, unofficial]. Pitfall: Low PSNR with low data. Minimal improvement (0.01 PSNR) over non-depth supervised approach because COLMAP key points are orders of magnitude fewer than color pixel comparisons, causing depth loss gradients to affect only a small portion of voxel space [S2, unofficial].

### TensoRF with PATA
Parameters: TensoRF T: Maximum time step set to 8. Initial membrane time constant $\tau = 2.0$. Firing threshold = 0.5 [S3, unofficial]. TensoRF Input Dimensions: Spike-based color decoder receives 150-dimensional input on Synthetic-NeRF and 30-dimensional input on LLFF [S3, unofficial].

### TensoRF Grid Resolution Configuration
Applies marching cubes with a percentile sweep [S4, unofficial]. Grid resolution: $128^3$ [S4, unofficial]. Pitfall: Extreme threshold sensitivity makes the approach unreliable in practice [S4, unofficial]. Best-case 22.4% error at p=93, but errors of 92.8% at p=95 and 518.7% at p=99 [S4, unofficial].

### TensoRF Baseline with DINO
Constructs the DINO field which is factorized along 3 directions the same as its radiance field [S5].

### TensoRF with Generator Prior
Definition: Factorizes the radiance field feature volume using TensoRF and applies a deep generative prior (generator) to regularize the learned plane features during optimization [S6]. Steps: Select TensoRF as the base factorization for the feature volume. Apply a chosen generator architecture to the factorized planes during optimization to impose a structural prior on the features [S6]. Parameters: Generator architecture options tested: MLP, SimMIM (Attention/ViT), SD VAE (Convolutional), Kadinsky (Attention+Convolutional), DD (Linear+Upsampling), SD Decoder (Convolutional) [S6]. Pitfall: Over-parametrization is not critical; scaling the decoder with 2x more layers yields similar results to the standard architecture [S6]. Numbers: On the OpenIllumination dataset: 1k iterations take ~2 min (26.26 PSNR, 0.939 SSIM, 0.097 LPIPS); 2k iterations take ~5 min (26.49 PSNR, 0.941 SSIM, 0.090 LPIPS); full training takes ~25 min (26.15 PSNR, 0.939 SSIM, 0.080 LPIPS) [S6]. Comparison: Convolutional architectures produce features that align best with the scene. MLP assumes overly smooth transitions and cannot represent scene content faithfully. Fully attentional ViT decoders work with patches and introduce visible blocky artifacts [S6].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
On the OpenIllumination dataset, TensoRF with Generator Prior achieves 26.26 PSNR in 2 minutes (1k iterations) and 26.15 PSNR in 25 minutes (full training) [S6]. On the Synthetic Lego scene with downsampling, it achieves a test PSNR of 31.297 in 2,500 iterations [S2, unofficial].

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
Strengths: Efficient training with generator priors (convolutional architectures align best with scene) [S6]. Robust to over-parametrization [S6]. Limitations: Depth supervision provides minimal improvement (0.01 PSNR) due to sparse COLMAP points [S2, unofficial]. Grid resolution configuration with marching cubes is extremely sensitive to threshold selection [S4, unofficial].

**When to use it and when not:**
Use when efficient training with structural priors is needed [S6]. Do not use when depth supervision is critical and COLMAP points are sparse [S2, unofficial]. Do not use when exact geometric thresholding is required without careful percentile tuning [S4, unofficial].

## Background
Origin: TensoRF was introduced in ECCV 2022 [S1, unofficial]. The training loop described is based on the official implementation [S1, unofficial].

## Sources
[S1] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S2] Low-Cost Neural Radiance Fields, https://doi.org/10.48550/arxiv.2605.09312, fetched 2026-10-26 (unofficial)
[S3] Adaptive Time-step Training for Enhancing Spike-Based Neural Radiance Fields, https://arxiv.org/abs/2507.23033v2, fetched 2026-10-27 (unofficial)
[S4] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
[S5] AssetField: Assets Mining and Reconfiguration in Ground Feature Plane Representation, https://doi.org/10.1109/iccv51070.2023.00301, fetched 2026-10-29
[S6] ZeroRF: Fast Sparse View 360° Reconstruction with Zero Pretraining, https://doi.org/10.1109/cvpr52733.2024.01995, fetched 2026-10-26

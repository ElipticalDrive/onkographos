# NeRF Evaluation and Metric Calculation

Also called: Evaluation and Metric Calculation, NeRF Evaluation, NeRF Validation, Single Image Rendering, Validation Rendering

## Overview
NeRF Evaluation and Metric Calculation renders a single image from a trained Neural Radiance Field (NeRF) model given a specific camera pose and computes quantitative metrics to assess reconstruction quality [S1, S2, S3, unofficial]. It solves the problem of validating novel-view synthesis by generating predicted RGB maps and comparing them against ground-truth reference data using metrics such as PSNR and MSE [S1, S2, S3, unofficial]. What sets it apart from training procedures is the use of deterministic rendering (no perturbation) and the computation of perceptual and structural metrics (SSIM) alongside raw error, providing a standardized benchmark for comparing architectures [S2, S3, S1, unofficial].

## How it works
**Inputs:**
- `coarse_model`: Trained coarse NeRF MLP [S1, unofficial].
- `fine_model`: Trained fine NeRF MLP [S1, unofficial].
- `pose`: 4x4 camera-to-world matrix (numpy array or torch tensor) [S1, S2, unofficial].
- `H`: Image height (int) [S1, S2, unofficial].
- `W`: Image width (int) [S1, S2, unofficial].
- `K`: 3x3 camera intrinsic matrix (numpy array or torch tensor) [S1, S2, unofficial].
- `near`: Near plane distance (float) [S1, S2, unofficial].
- `far`: Far plane distance (float) [S1, S2, unofficial].
- `args`: Configuration object containing `chunk` (default 1024), `n_samples_coarse`, `n_samples_fine`, `white_bkgd`, `lindisp`, `netchunk`, `use_ndc` [S1, S3, unofficial].
- `device`: Torch device (e.g., 'cuda') [S1, unofficial].

**Outputs:**
- `rgb`: Rendered RGB image [H, W, 3] (numpy array) [S1, S2, unofficial].
- `depth`: Rendered depth map [H, W] (numpy array) [S1, unofficial].
- `disp`: Rendered disparity map [H, W] (numpy array) [S1, unofficial].
- `metrics`: Dictionary containing PSNR, SSIM, and MSE [S2, S3, unofficial].

**Data Structures:**
- Rays: Flattened arrays of shape `[-1, 3]` for origins (`rays_o`) and directions (`rays_d`) [S1, unofficial].
- Chunked Results: Lists of tensors for `rgb`, `sigma` (density), `depth`, and `disp` accumulated during chunked evaluation [S1, S2, unofficial].

**Steps:**
1.  **Setup:** Set `coarse_model` and `fine_model` to evaluation mode (`model.eval()`) [S2, S3, unofficial]. Disable gradient computation (`torch.no_grad()`) [S2, unofficial].
2.  **Input Conversion:** If `pose` or `K` are numpy arrays, convert them to `torch.float32` tensors on the specified `device` [S1, unofficial].
3.  **Ray Generation:** Generate ray origins and directions using `get_rays(H, W, K, pose)` [S1, S3, unofficial]. Flatten `rays_o` and `rays_d` to shape `[-1, 3]` [S1, unofficial].
4.  **NDC Conversion (Optional):** If `args.use_ndc` is true, convert rays to Normalized Device Coordinates using `ndc_rays(H, W, focal, 1.0, rays_o, rays_d)` [S1, unofficial].
5.  **Chunked Rendering:** Process rays in chunks of size `args.chunk` (default 1024) to manage GPU memory [S2, unofficial]:
    a.  Slice `rays_o` and `rays_d` for the current chunk [S1, unofficial].
    b.  Call `batchify_render` (or equivalent) with `rays_o`, `rays_d`, `chunk`, models, `near`, `far`, sample counts, `perturb=False`, `raw_noise_std=0.0`, `white_bkgd`, `lindisp`, `netchunk` [S1, unofficial].
    c.  `batchify_render` performs volume rendering:
        i.  Sample points along rays.
        ii. Query `coarse_model` for density and color [G].
        iii. Perform alpha compositing to get coarse RGB, depth, and disparity [G].
        iv. If fine model exists, resample based on coarse weights and query `fine_model` [G].
        v.  Composite fine results [G].
    d.  Store results (`rgb`, `depth`, `disp`) for the chunk [G].
6.  **Aggregation:** Concatenate results from all chunks [S2, unofficial]. Reshape `rgb` to `[H, W, 3]`, `depth` to `[H, W]`, and `disp` to `[H, W]` [S1, unofficial]. Move tensors to CPU and convert to numpy arrays [S1, unofficial].
7.  **Metric Calculation:**
    a.  **MSE:** Calculate Mean Squared Error between predicted `rgb` and ground truth `rgb_gt` [S3, unofficial].
    b.  **PSNR:** Calculate PSNR using $PSNR = -10 \cdot \log_{10}(MSE)$ [S3, unofficial].
    c.  **SSIM:** Calculate Structural Similarity Index using `compare_ssim` with `full=True` and `multichannel=True` [S3, unofficial].
    d.  **LPIPS (Optional):** Calculate Learned Perceptual Image Patch Similarity if implemented [S1, unofficial].
8.  **Visualization (Optional):** Create a side-by-side image of Ground Truth and Prediction [S2, unofficial]. Save predicted RGB as PNG [S3, unofficial].
9.  **Return:** Return `rgb`, `depth`, `disp`, and `metrics` [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
from skimage.metrics import structural_similarity as compare_ssim

def evaluate_nerf(coarse_model, fine_model, pose, H, W, K, near, far, args, device, gt_rgb=None):
    """
    Renders a single image from a trained NeRF and computes metrics.
    """
    # 1. Setup
    coarse_model.eval()
    fine_model.eval()
    with torch.no_grad():
        # 2. Input Conversion
        if isinstance(pose, np.ndarray):
            pose = torch.from_numpy(pose).float().to(device)
        if isinstance(K, np.ndarray):
            K = torch.from_numpy(K).float().to(device)
            
        # 3. Ray Generation
        rays_o, rays_d = get_rays(H, W, K, pose)
        rays_o = rays_o.reshape(-1, 3)
        rays_d = rays_d.reshape(-1, 3)
        
        # 4. NDC Conversion
        if args.use_ndc:
            focal = K[0, 0]
            rays_o, rays_d = ndc_rays(H, W, focal, 1.0, rays_o, rays_d)
            
        # 5. Chunked Rendering
        chunk = args.chunk
        all_rgb = []
        all_depth = []
        all_disp = []
        
        for i in range(0, rays_o.size(0), chunk):
            chunk_o = rays_o[i:i+chunk]
            chunk_d = rays_d[i:i+chunk]
            
            # Call batchify_render (implementation details depend on specific NeRF variant)
            # This function handles coarse/fine sampling and compositing
            results = batchify_render(
                chunk_o, chunk_d, coarse_model, fine_model, 
                near, far, args.n_samples_coarse, args.n_samples_fine,
                perturb=False, raw_noise_std=0.0, 
                white_bkgd=args.white_bkgd, lindisp=args.lindisp,
                netchunk=args.netchunk, device=device
            )
            
            # Extract results based on keys (e.g., 'rgb', 'rgb_fine')
            rgb_key = 'rgb_fine' if 'rgb_fine' in results else 'rgb'
            depth_key = 'depth_fine' if 'depth_fine' in results else 'depth'
            disp_key = 'disp_fine' if 'disp_fine' in results else 'disp'
            
            all_rgb.append(results[rgb_key].cpu())
            all_depth.append(results[depth_key].cpu())
            all_disp.append(results[disp_key].cpu())
            
        # 6. Aggregation
        rgb_tensor = torch.cat(all_rgb, dim=0).reshape(H, W, 3)
        depth_tensor = torch.cat(all_depth, dim=0).reshape(H, W)
        disp_tensor = torch.cat(all_disp, dim=0).reshape(H, W)
        
        rgb_np = rgb_tensor.numpy()
        depth_np = depth_tensor.numpy()
        disp_np = disp_tensor.numpy()
        
        # 7. Metric Calculation
        metrics = {}
        if gt_rgb is not None:
            gt_rgb_tensor = torch.from_numpy(gt_rgb).float().to(device)
            mse = torch.mean((rgb_tensor - gt_rgb_tensor) ** 2)
            psnr = -10.0 * torch.log10(mse)
            metrics['PSNR'] = psnr.item()
            metrics['MSE'] = mse.item()
            
            # SSIM calculation (requires numpy arrays, normalized to [0,1])
            rgb_np_uint8 = np.clip(rgb_np * 255, 0, 255).astype(np.uint8)
            gt_rgb_uint8 = np.clip(gt_rgb * 255, 0, 255).astype(np.uint8)
            ssim_val = compare_ssim(rgb_np_uint8, gt_rgb_uint8, full=True, multichannel=True)
            metrics['SSIM'] = ssim_val
            
        return rgb_np, depth_np, disp_np, metrics

def get_rays(H, W, K, pose):
    """
    Generate rays from camera intrinsics and pose.
    """
    i, j = torch.meshgrid(torch.arange(W, dtype=torch.float32), 
                          torch.arange(H, dtype=torch.float32), indexing='ij')
    dirs = torch.stack([(i - K[0, 2]) / K[0, 0], 
                        -(j - K[1, 2]) / K[1, 1], 
                        -torch.ones_like(i)], dim=-1)
    
    # Rotate ray directions from camera frame to world frame
    # pose is 4x4 c2w
    dirs = dirs.view(-1, 3)
    rays_d = torch.sum(torch.matmul(dirs.unsqueeze(1), pose[:3, :3]).unsqueeze(2), dim=1)
    rays_o = pose[:3, 3].expand_as(rays_d)
    
    return rays_o, rays_d

def ndc_rays(H, W, focal, near, rays_o, rays_d):
    """
    Convert rays to Normalized Device Coordinates.
    """
    # Shift origin to camera center
    rays_o_center = rays_o - rays_d * near
    # Project to NDC
    # Note: Exact NDC formula depends on projection matrix definition
    # Simplified version for perspective camera:
    ndc_o = rays_o_center / rays_d
    ndc_d = torch.ones_like(rays_d)
    
    # Rescale to [-1, 1] range assuming focal length and aspect ratio
    # This is a simplified representation; actual implementation varies
    ndc_o = ndc_o * (2.0 * focal / W) 
    ndc_d = ndc_d
    
    return ndc_o, ndc_d

def batchify_render(rays_o, rays_d, coarse_model, fine_model, near, far, 
                    n_samples_coarse, n_samples_fine, perturb, raw_noise_std, 
                    white_bkgd, lindisp, netchunk, device):
    """
    Renders rays using coarse and fine models.
    """
    # Sample points along rays
    t_vals = torch.linspace(0., 1., steps=n_samples_coarse).to(device)
    z_vals = near * (1. - t_vals) + far * t_vals
    
    if perturb > 0.:
        mids = .5 * (z_vals[1:] + z_vals[:-1])
        upper = torch.cat([mids, z_vals[-1:]], -1)
        lower = torch.cat([z_vals[:-1], mids[:1]], -1)
        z_vals = near + (far - near) * torch.rand(rays_o.shape[0], n_samples_coarse).to(device)
        
    pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[:, :, None]
    
    # Query coarse model
    raw_coarse = run_nerf(coarse_model, pts, rays_d, netchunk, device)
    rgb_coarse, sigma_coarse = raw_coarse[..., :3], raw_coarse[..., 3]
    
    # Alpha compositing for coarse
    noise_std = raw_noise_std * torch.exp(-sigma_coarse / 0.1)
    noise = torch.randn_like(sigma_coarse) * noise_std
    alpha_coarse = 1. - torch.exp(-sigma_coarse - noise)
    
    transmittance_coarse = torch.cumprod(1. - alpha_coarse, dim=1)
    # Fix shape mismatch: alpha and transmittance must align on the sample dimension
    weights_coarse = alpha_coarse[:, :-1] * transmittance_coarse[:, :-1]
    
    rgb_coarse_rendered = torch.sum(weights_coarse[..., None] * rgb_coarse[:, :-1, :], dim=1)
    depth_coarse = torch.sum(weights_coarse * z_vals[:, :-1], dim=1)
    disp_coarse = torch.sum(weights_coarse / z_vals[:, :-1], dim=1)
    
    # Fine sampling (if fine model exists)
    if fine_model is not None:
        # Resample based on coarse weights
        z_vals_mid = .5 * (z_vals[:, 1:] + z_vals[:, :-1])
        z_samples = sample_pdf(z_vals_mid, weights_coarse[:, 1:-1].detach(), n_samples_fine).detach()
        z_vals = torch.cat([z_vals, z_samples], -1)
        z_vals, _ = torch.sort(z_vals, dim=1)
        
        pts_fine = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[:, :, None]
        raw_fine = run_nerf(fine_model, pts_fine, rays_d, netchunk, device)
        rgb_fine, sigma_fine = raw_fine[..., :3], raw_fine[..., 3]
        
        # Alpha compositing for fine
        alpha_fine = 1. - torch.exp(-sigma_fine)
        transmittance_fine = torch.cumprod(1. - alpha_fine, dim=1)
        # Fix shape mismatch for fine weights
        weights_fine = alpha_fine[:, :-1] * transmittance_fine[:, :-1]
        
        rgb_fine_rendered = torch.sum(weights_fine[..., None] * rgb_fine[:, :-1, :], dim=1)
        depth_fine = torch.sum(weights_fine * z_vals[:, :-1], dim=1)
        disp_fine = torch.sum(weights_fine / z_vals[:, :-1], dim=1)
        
        return {
            'rgb': rgb_fine_rendered,
            'rgb_fine': rgb_fine_rendered,
            'depth': depth_fine,
            'depth_fine': depth_fine,
            'disp': disp_fine,
            'disp_fine': disp_fine
        }
    else:
        return {
            'rgb': rgb_coarse_rendered,
            'depth': depth_coarse,
            'disp': disp_coarse
        }

def run_nerf(model, pts, dirs, netchunk, device):
    """
    Queries the NeRF MLP in chunks.
    """
    # Flatten points
    pts_flat = pts.reshape(-1, 3)
    dirs_flat = dirs.unsqueeze(1).expand(pts.shape).reshape(-1, 3)
    
    # Chunked evaluation
    num_pts = pts_flat.shape[0]
    raw_list = []
    for i in range(0, num_pts, netchunk):
        pts_chunk = pts_flat[i:i+netchunk]
        dirs_chunk = dirs_flat[i:i+netchunk]
        raw_chunk = model(pts_chunk, dirs_chunk)
        raw_list.append(raw_chunk)
        
    raw = torch.cat(raw_list, dim=0)
    return raw.reshape(pts.shape[0], pts.shape[1], -1)

def sample_pdf(z_vals, weights, N_samples):
    """
    Hierarchical sampling as described in NeRF paper.
    """
    bins = z_vals
    weights = weights + 1e-5  # prevent nans
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    
    u = torch.rand(list(cdf.shape[:-1]) + [N_samples]).to(z_vals.device)
    ind = torch.searchsorted(cdf, u, right=True)
    z_samples = torch.gather(bins, dim=-1, index=ind)
    return z_samples
```

## Subtopics

### [MIMO Objective](10931-mimo-objective.md)
The MIMO objective is the total training loss for MIMO-NeRF, combining pixel-wise reconstruction errors with a 3D consistency regularization term across $M$ reformulated multi-input multi-output (MIMO) neural radiance fields. It enforces consistency between parallel MLPs trained with different sampling configurations, enabling faster rendering without sacrificing quality.

### [Novel View Selection Policy](12895-novel-view-selection-policy.md)
This policy selects the most informative synthetic views for active learning in neural radiance fields by quantifying information gain through uncertainty metrics. It distinguishes itself from heuristic baselines (Random, FVS) by using epistemic uncertainty as a proxy for information gain, consistently outperforming them in reconstruction quality. It builds on NeRF Evaluation and Metric Calculation by providing the mechanism to choose *which* new views to render and evaluate next [G].

### [Standard Metric Computation](13741-standard-metric-computation.md)
Standard Metric Computation quantifies the fidelity of rendered outputs against reference data to evaluate the quality of novel-view synthesis and editing in Neural Radiance Fields (NeRF). It addresses the problem of assessing rendering quality by balancing pixel-level precision, structural integrity, and perceptual similarity, providing standardized benchmarks for comparing different NeRF architectures and training procedures. What sets this family apart from raw error metrics is the inclusion of perceptual models (LPIPS) and structural models (SSIM) that correlate better with human judgment, alongside specialized protocols for geometric and semantic evaluation.

### [Depth Supervision and Pseudo-Depth](13742-depth-supervision-and-pseudo-depth.md)
This family of techniques incorporates geometric constraints into the radiance field optimization loop to improve reconstruction quality, particularly in low-data regimes or when explicit geometry is required for downstream tasks [G]. While standard NeRF optimization relies solely on photometric RGB losses, these methods introduce depth-related penalties or sampling strategies [G]. Depth Supervision explicitly minimizes the difference between rendered depth and ground-truth depth (derived from SfM keypoints or stereo), whereas Pseudo-Depth approximates surface geometry via weighted averaging of sampled points to guide feature distillation or segmentation without requiring explicit depth labels. This family builds on NeRF Evaluation and Metric Calculation by extending metric calculation with geometric losses.

### [Ray-Based Volumetric Uncertainty Estimator](17852-ray-based-volumetric-uncertainty-estimator.md)
The Ray-Based Volumetric Uncertainty Estimator computes the uncertainty of the underlying 3D geometry in a Neural Radiance Field (NeRF) by calculating the entropy of the weight distribution of color samples along each ray. It treats the opacity function as a cumulative distribution function (CDF) and its derivative as a probability density function (PDF), allowing the weight distribution to serve as a proxy for geometric certainty. Unlike explicit 3D representations or RGB-D fusion methods, this approach leverages the implicit neural shape representation to estimate information gain without relying on structure-from-motion or depth sensors. It is distinct from methods like S-NeRF or NeRF-W as it requires no model modification or additional training, functioning as a post-hoc analysis plug-in.

### [Depth-Regularizing Loss Functions](17876-depth-regularizing-loss-functions.md)
Depth-Regularizing Loss Functions enforce geometric consistency in radiance field optimization by penalizing discrepancies between rendered depth and external geometric cues, such as stereo depth estimates or optical flow [G]. Unlike sibling methods that focus on photometric accuracy [Standard Metric Computation](13741-standard-metric-computation.md) or view selection [Novel View Selection Policy](12895-novel-view-selection-policy.md), these losses explicitly constrain the scene structure, accelerating convergence and resolving ambiguities in textureless or dynamic regions [G].

### [Active Scout Tracking with NeRF](20507-active-scout-tracking-with-nerf.md)
Active Scout Tracking with NeRF is a multi-target tracking method for pursuit-evasion games in highly occluded urban environments, where a quadrotor scout tracks dynamic targets on the ground using Neural Radiance Fields (NeRFs) built online from RGB and depth images. It solves the problem of selecting the next best view for a scout to maximize information gain about target locations and unknown parts of the city. Unlike [Standard Metric Computation](3079-nerf-evaluation-and-metric-calculation.md) which evaluates static performance, this method actively drives the scout's trajectory by maximizing mutual information between future observations and past observations, conditioned on the future scout location. It differs from [MIMO Objective](10931-mimo-objective.md) by focusing on single-scout active perception rather than multi-agent coordination, and from [Novel View Selection Policy](12895-novel-view-selection-policy.md) by explicitly integrating NeRF-based scene representation with Bayes filter target tracking.

### Expected Termination Depth Synthesis
Synthesizes depth maps from a trained NeRF's density field by computing the expected termination depth of a ray [S4]. Cast a ray towards the camera. Use the density field to determine how deep into the volumetric object the ray is expected to penetrate [S4]. Use that distance as the depth map value [S4]. NeRF does not directly estimate object boundaries nor directly produce depth maps; hard surfaces are simulated using a very dense but not infinitely dense field [S4]. Differs from direct depth sensors (e.g., RealSense D415) which fail on thin/reflective objects, and from MVS (e.g., COLMAP) which assumes Lambertian surfaces and fails on specularities [S4].

### Ray Integration-based Depth Estimation
A method to convert the continuous density field of a trained NeRF into a discrete surface point cloud for DSM generation by computing a weighted average of sampled point depths [S5]. Compute the final depth $D_f$ for each ray using the weighted sum of sample depths [S5]. Calculate 3D coordinates $P$ using the ray origin $o$, direction $d$, and computed depth $D_f$ [S5]. Transform point cloud coordinates into geographic latitude and longitude using the RPC model [S5]. Project the coordinates into a 2D planar coordinate system through Universal Transverse Mercator (UTM) projection [S5]. Map elevation values to grid cells based on predefined spatial resolution and grid range to complete DSM generation [S5]. Formula: $D_f = \sum_{i=1}^{N} T_i \alpha_i z_i$, where $z_i$ is the depth of the $i$-th sample, $\alpha_i$ is the opacity, and $T_i$ is the transmittance [S5].

### Visual Hull Density Masking
Computes visual hulls from ground-truth masks of training views to remove extraneous geometry blobs from reconstructions [S6]. During training pose reconstruction, compute visual hulls from ground-truth masks of training views and set density values outside the visual hulls to 0 [S6]. During testing on unseen poses, disable the mask usage [S6]. Without masking, extraneous geometry blobs appear in reconstructions by Neural Body and Ani-NeRF [S6].

### Camera Pose Perturbation Evaluation
1. Define perturbation ranges for translation ($\Delta T$) and rotation ($\Delta R$) [S7]. 2. Initialize iteration counter to 0. 3. While iterations < $N$: a. Randomly sample $\Delta T \in [-T_{max}, T_{max}]$ and $\Delta R \in [-R_{max}, R_{max}]$ [S7]. b. Apply perturbations to camera parameters [S7]. c. Run reconstruction pipeline (e.g., Instant-NGP) [S7]. d. Compute RMSE between generated reconstruction and reference data [S7]. e. Store RMSE [S7]. f. Increment counter [S7]. 4. Compute Average RMSE = mean(stored RMSEs) [S7]. 5. Compute Error Range = max(stored RMSEs) - min(stored RMSEs) [S7]. 6. Compute Uncertainty = Error Range / 2 [S7]. Formula: Uncertainty = (Max RMSE - Min RMSE) / 2 [S7]. Parameters: $N$: Number of Monte Carlo iterations. Typical value: 30 [S7]. $R_{max}$: Maximum rotation perturbation magnitude. Typical values: 2 degrees (Scenario A), 4 degrees (Scenario B) [S7]. Scenario A ($\pm 20$ mm, $\pm 2^\circ$): Average RMSE = 19.72 mm, Uncertainty = 2.95 mm [S7].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of pixels ($H \times W$) and the number of samples per ray ($N$). Chunked evaluation adds overhead but prevents OOM errors.
- **Memory Complexity:** Linear with respect to the number of rays processed in a chunk. Total memory is dominated by the model parameters and the chunk size.
- **Measured Performance:** On the Ignatius dataset with Instant-NGP, Scenario A ($\pm 20$ mm, $\pm 2^\circ$) yielded an Average RMSE of 19.72 mm with an uncertainty of 2.95 mm over 30 Monte Carlo iterations [S7].
- **Scaling:** Scales well with chunking. Performance is limited by GPU memory for large images or high sample counts.
- **Strengths:** Deterministic (no perturbation), provides multiple metrics (PSNR, SSIM, Depth), supports hierarchical rendering for quality.
- **Limitations:** Does not directly output depth; depth is an approximation. Sensitive to camera pose accuracy [S7].
- **When to use:** Validating trained NeRF models, comparing architectures, generating depth maps for downstream tasks.
- **When not to use:** Scenes with extreme specularities or thin structures where depth estimation is unreliable [S4].

## Background
Originated with the NeRF paper (Mildenhall et al., 2020) [S1, unofficial][S4]. The evaluation protocol typically involves rendering test images and computing PSNR, SSIM, and LPIPS [S2, S3, unofficial]. Recent work has extended this to include depth metrics [S4, S5] and active view selection [G].

## Sources
[S1] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S2] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S3] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S4] NeRF-Supervision: Learning Dense Object Descriptors from Neural Radiance Fields, https://arxiv.org/abs/2203.01913v2, fetched 2026-10-26
[S5] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
[S6] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
[S7] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26

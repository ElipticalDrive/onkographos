# Camera Pose Refinement
## Overview
Camera Pose Refinement corrects inaccuracies in coarse camera poses estimated by initial scene regressors or registration pipelines by minimizing geometric consistency losses [S1, unofficial][S2, unofficial]. It isolates pose alignment from scene reconstruction to prevent training instability in memory-constrained differentiable rendering setups [S1, unofficial]. Unlike joint optimization methods that update scene and pose parameters simultaneously (e.g., BARF [33]), this approach optimizes extrinsics independently or via lightweight consistency losses [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Coarse camera poses $\mathbf{P}_k$, 3D scene elements (reconstructed points $\mathbf{X}_i$ or Gaussian means $\mathbf{g}_{kj}$), and 2D image observations (patch centers $\mathbf{u}_i$ or ray directions) [S1, unofficial][S2, unofficial].
- **Outputs:** Refined camera poses $\mathbf{P}_k$ [S1, unofficial][S2, unofficial].

**Data Structures:**
- Camera pose $\mathbf{P}_k$: A $4 \times 4$ SE(3) transformation matrix or a tuple $(\mathbf{R}, \mathbf{t})$ [G].
- 3D Elements: A set of points $\{\mathbf{X}_i\}$ or Gaussian means $\{\mathbf{g}_{kj}\}$ linked to image patches [S1, unofficial][S2, unofficial].
- Correspondences: A mapping from 3D elements to 2D image coordinates $\mathbf{u}_i$ [S2, unofficial].

**Steps:**
1. **Initialization Constraints:** Fix the camera pose of the seed image to an identity matrix to resolve gauge ambiguity [S1, unofficial]. Fix the scaling factor between the seed image and its most similar adjacent image to resolve scale ambiguity [S1, unofficial].
2. **Correspondence Establishment:** Identify 2D-3D correspondences for each view [S2, unofficial]. For token-based representations, use persistent Gaussian-patch associations where each Gaussian $j$ of token $k$ with supporting patch $i \in C_k$ is visible in view $n$ [S2, unofficial]. For point-based regressors, extract points $\mathbf{X}_i$ and camera centers $\mathbf{C}_k$ from the scene model [S1, unofficial].
3. **Pose Optimization:** Minimize a geometric consistency loss per view [S1, unofficial][S2, unofficial]. For point-based consistency, minimize the point-to-camera ray consistency loss [S1, unofficial]:
   $$ \mathcal{L} = \sum_{i,k} \rho(\|d_{i,k} \cdot \nu_{i,k} - (\mathbf{X}_i - \mathbf{C}_k)\|_2) $$
   where $\mathbf{C}_k$ is the camera center, $d_{i,k}$ is the scaling factor between the 3D point and camera center, and $\nu_{i,k}$ is the ray direction [S1, unofficial]. For Gaussian-patch correspondences, minimize the robust reprojection error independently per view [S2, unofficial]:
   $$ E_{\mathrm{cam}}(\mathbf{P}_n) = \sum_{(k,j,i)} \rho(\|\pi(\mathbf{P}_n, \mathbf{g}_{kj}) - \mathbf{u}_i\|) $$
   where $\pi$ is the projection function and $\rho$ is a robust penalty [S2, unofficial]. Optimize $\mathbf{P}_n$ using iterative solvers with graduated non-convexity [S2, unofficial].
4. **Photometric Polish:** Perform a short photometric optimization to reduce patch-center quantization errors after geometric refinement [S2, unofficial].

**Parameters:**
- **Batch Size:** Limited to 1 for transformer-based scene regressors on consumer GPUs (e.g., 24GB) to prevent divergence [S1, unofficial].
- **Robust Penalty $\rho$:** A robust norm function (e.g., Huber or Cauchy) applied to the geometric residuals [S2, unofficial].
- **Seed Image:** One reference image is fixed during initialization [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Divergence with MLP Refiners:** Using an MLP-based pose refiner (like ACE0) with a transformer-based scene regressor causes training divergence [S1, unofficial]. The transformer's GPU memory limits batch size to 1, preventing the multi-view constraint mixing that MLPs require for stable optimization [S1, unofficial].
- **Gauge Ambiguity:** Failing to fix at least one pose and one scale factor leads to trivial or unbounded solutions [S1, unofficial].
- **Quantization Error:** Discrete patch-center assignments introduce quantization noise, mitigated by the optional photometric polish step [S2, unofficial].

## Subtopics

### Camera Pose Refinement via Robust PnP
Refines camera poses using Gaussian-patch correspondences by minimizing robust reprojection error, estimated independently per view via robust PnP with graduated non-convexity [S2, unofficial]. Each pose is optimized independently over all its correspondences, followed by a short photometric polish to reduce patch-center quantization [S2, unofficial]. Choose this method when independent view refinement is preferred over joint optimization, or when 2D-3D correspondences are reliably established via token associations [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Significantly improves pose accuracy over coarse regressor outputs [S1, unofficial]. Maintains sharp renders as input coverage increases [S2, unofficial].
- **Strengths:** Avoids training instability in memory-constrained differentiable rendering pipelines [S1, unofficial].
- **Limitations:** Requires reliable initial 2D-3D correspondences [S2, unofficial]. Unsuitable for MLP-based scene regressors due to batch size constraints [S1, unofficial].
- **When to Use:** Transformer-based scene regressors with limited batch sizes, or when independent view refinement suffices [S1, unofficial][S2, unofficial].
- **When Not to Use:** MLP-based scene regressors that rely on multi-view constraint mixing for stable training [S1, unofficial].

## Background
Originated in training 3D Gaussian Splatting from unposed images, specifically in ZeroGS [S1, unofficial] and ZipSplat [S2, unofficial]. ZeroGS introduced point-to-camera ray consistency loss to correct scene regressor inaccuracies, while noting the failure of MLP-based refiners (ACE0) with transformers [S1, unofficial]. ZipSplat introduced robust PnP refinement using persistent Gaussian-patch correspondences [S2, unofficial]. These methods address pose initialization without ground-truth data, building on earlier approaches like ACE0 [9] [S1, unofficial].

## Sources
[S1] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
[S2] ZipSplat: Fewer Gaussians, Better Splats, https://doi.org/10.48550/arXiv.2606.05102, fetched 2026-10-29 (unofficial)

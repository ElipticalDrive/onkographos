# Optical Flow Loss

Also called: Flow-guided shape reconstruction, Forward Optical Flow Loss, Optical Flow Weak Supervision

## Overview
Optical Flow Loss supervises the temporal consistency of a dynamic radiance field by comparing estimated optical flow between adjacent frames with ground truth or pseudo-ground truth flow [S1, S3]. It differs from static depth regularization by explicitly enforcing geometric consistency across time, making it suitable for dynamic scenes where camera poses and scene geometry evolve [S1, S3]. Unlike sibling methods that may rely solely on photometric consistency or static depth priors, this method leverages the displacement of surface points between timesteps to regularize both the implicit scene representation and camera poses [S1, S3].

## How it works
The method computes a loss by projecting 3D surface points from one timestep to an adjacent timestep using relative camera transformations and comparing the resulting 2D displacement against known optical flow [S1, S3].

**Inputs and Outputs:**
- **Inputs:**
  - Set of rays $\mathcal{R}$ sampled from the current view [S1, S3].
  - Predicted depth $\hat{z}$ (or $\hat{D}$) for each ray at current timestep $k$ [S1, S3].
  - Relative camera transformation $[R|T]_{k \rightarrow k \pm 1}$ between current timestep $k$ and adjacent timestep $k \pm 1$ [S1, S3].
  - Camera intrinsics for projection $\pi_{2D}$ and deprojection $\pi_{3D}$ [S1].
  - Ground truth (or pseudo-ground truth) optical flow $\mathcal{F}_{k \rightarrow k \pm 1}$ [S1, S3].
- **Outputs:**
  - Scalar loss value $\mathcal{L}_f$ [S1, S3].

**Data Structures:**
- **Ray:** Defined by origin $\mathbf{o}$, direction $\mathbf{d}$, and pixel coordinates $(u, v)$ [S2, S3].
- **3D Point:** $\mathbf{X} = [x, y, z]^T$ [S2].
- **2D Pixel:** $\mathbf{p} = [u, v]^T$ [S3].
- **Optical Flow:** $\mathcal{F} = [u_{flow}, v_{flow}]^T$ [S3].

**Steps:**
1. **Deprojection:** For each ray $\mathbf{r} \in \mathcal{R}$ at timestep $k$, compute the 3D surface point $\mathbf{X}_k$ using the predicted depth $\hat{z}$ and the ray's origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1, S2].
   $$ \mathbf{X}_k = \mathbf{o} + \hat{z} \cdot \mathbf{d} $$
   [S2] notes this as $[x, y, z] = r_o + r_d * \text{depth}$. [S1] refers to this operation as $\pi_{3D}(\mathbf{r}, \hat{z})$.

2. **Transformation:** Transform the 3D point $\mathbf{X}_k$ to the coordinate system of the adjacent timestep $k \pm 1$ using the relative camera pose $[R|T]_{k \rightarrow k \pm 1}$ [S1, S3].
   $$ \mathbf{X}_{k \pm 1} = R_{k \rightarrow k \pm 1} \mathbf{X}_k + T_{k \rightarrow k \pm 1} $$
   [S3] denotes this transformation as $\{R, t\}_{k \rightarrow k+1}$.

3. **Re-projection:** Project the transformed 3D point $\mathbf{X}_{k \pm 1}$ back to the 2D image plane of the adjacent view using camera intrinsics $\pi_{2D}$ [S1, S3].
   $$ \mathbf{p}_{proj} = \pi_{2D}(\mathbf{X}_{k \pm 1}) $$
   [S3] denotes back-projection as $\Pi^{-1}$ and projection as $\Pi$. Thus, the projected pixel is $\Pi(\{R, t\}_{k \rightarrow k+1} \Pi^{-1}(u, v, \hat{D}))$ [S3].

4. **Flow Estimation:** Calculate the estimated optical flow $\hat{\mathcal{F}}_{k \rightarrow k \pm 1}$ as the difference between the original pixel location $\mathbf{p}(\mathbf{r})$ and the projected location $\mathbf{p}_{proj}$ [S1, S3].
   $$ \hat{\mathcal{F}}_{k \rightarrow k \pm 1}(\mathbf{r}) = \mathbf{p}(\mathbf{r}) - \mathbf{p}_{proj} $$
   [S1] defines this as $\hat{\mathcal{F}}_{k \rightarrow k \pm 1}(\mathbf{r}) = \mathbf{p}(\mathbf{r}) - \pi_{2D} ([R|T]_{k \rightarrow k \pm 1} \pi_{3D}(\mathbf{r}, \hat{z}))$. [S3] defines forward flow as $\mathcal{F}_{k \rightarrow k+1} = (u, v) - \Pi \left( \{R, t\}_{k \rightarrow k+1} \Pi^{-1}(u, v, \hat{D}) \right)$.

5. **Loss Calculation:** Compute the loss by comparing the estimated flow $\hat{\mathcal{F}}$ with the ground truth flow $\mathcal{F}$ [S1, S3].
   $$ \mathcal{L}_f = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \| \hat{\mathcal{F}}_{k \rightarrow k \pm 1}(\mathbf{r}) - \mathcal{F}_{k \rightarrow k \pm 1}(\mathbf{r}) \|_1 $$
   [S1] uses L1 norm. [S3] also uses L1 norm for forward ($\mathcal{L}_{fa}$) and backward ($\mathcal{L}_{fb}$) flow.
   
   *Alternative Formulation:* [S2] proposes a variant where the loss is computed on the column ($w$) and row ($h$) coordinates of the depth image in adjacent views, using Mean Squared Error (MSE):
   $$ \mathcal{L}_{flow} = \sum \| w_0 - w_{g.t.} \|_2^2 + \| h_0 - h_{g.t.} \|_2^2 $$
   where $w_0, h_0$ are predicted coordinates and $w_{g.t.}, h_{g.t.}$ are ground truth values [S2]. This formulation includes a mask $M$ to weight the loss based on pixel similarity thresholds [S2].

**Parameters:**
- **Temporal Direction:** Both forward ($k \rightarrow k+1$) and backward ($k \rightarrow k-1$) flows are often used [S1, S3]. [S1] removes the loss after 20% of refinement [S1].
- **Flow Estimator:** Ground truth flow is typically estimated using external models like RAFT [S1, S3].
- **Masking:** [S2] uses an optical flow mask $M$ to filter unreliable correspondences based on a similarity threshold $w$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_optical_flow_loss(rays, predicted_depth, relative_pose, intrinsics, ground_truth_flow):
    """
    Computes the Optical Flow Loss as described in [S1, S3].
    
    Args:
        rays: List of ray objects, each with attributes 'o' (origin), 'd' (direction), 'u', 'v' (pixel coords).
        predicted_depth: List of depth values corresponding to rays.
        relative_pose: Tuple (R, T) where R is 3x3 rotation matrix, T is 3x1 translation vector.
        intrinsics: 3x3 camera intrinsic matrix K.
        ground_truth_flow: List of ground truth flow vectors [u, v] for each ray.
        
    Returns:
        loss: Scalar loss value.
    """
    def mat_vec_mul(M, v):
        return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]
    
    def vec_add(a, b):
        return [a[i] + b[i] for i in range(3)]
        
    estimated_flow_sum = 0.0
    count = 0
    
    for ray, depth, gt_flow in zip(rays, predicted_depth, ground_truth_flow):
        # Step 1: Deproject 2D ray to 3D point
        x_k = vec_add(ray.o, [depth * ray.d[i] for i in range(3)])
        
        # Step 2: Transform 3D point to adjacent view
        x_next = vec_add(mat_vec_mul(relative_pose.R, x_k), relative_pose.T)
        
        # Step 3: Project 3D point back to 2D
        p_proj_hom = mat_vec_mul(intrinsics, x_next)
        p_proj = [p_proj_hom[0] / p_proj_hom[2], p_proj_hom[1] / p_proj_hom[2]]
        
        # Step 4: Calculate estimated flow
        p_current = [ray.u, ray.v]
        flow_est = [p_current[i] - p_proj[i] for i in range(2)]
        
        # Step 5: Accumulate L1 loss
        loss_val = sum(abs(flow_est[i] - gt_flow[i]) for i in range(2))
        estimated_flow_sum += loss_val
        count += 1
        
    if count == 0:
        return 0.0
        
    loss = estimated_flow_sum / count
    return loss

def get_pixel_coordinate_for_ray(ray):
    """Returns the 2D pixel coordinates (u, v) associated with a ray."""
    return [ray.u, ray.v]
```

**Edge Cases and Pitfalls:**
- **Occlusions:** Points visible in frame $k$ may be occluded in $k \pm 1$. The flow estimation may be invalid in these regions. [S2] uses a mask $M$ to handle this by checking pixel similarity thresholds [S2].
- **Depth Ambiguity:** Predicted depth $\hat{z}$ may be inaccurate, leading to incorrect 3D points and thus incorrect flow estimates. [S1] uses pseudo-ground-truth depth from RAFT to ensure fair comparison and stability [S1].
- **Precision:** The calculation involves matrix multiplications and homogeneous divisions. Numerical stability should be maintained, especially for points far from the camera [S3].

## Subtopics

### Forward vs. Backward Flow
Some implementations use only forward flow [S3], while others use bidirectional flow for stronger temporal consistency [S1, S3]. Bidirectional flow can help detect occlusions and inconsistencies [G].

### Masked Flow Loss
[S2] introduces a mask $M$ to weight the loss, ignoring pixels where the correspondence is unreliable based on photometric similarity [S2].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of rays $|\mathcal{R}|$ [S1, S3]. The dominant cost is the matrix multiplications for transformation and projection per ray [G].
- **Memory Complexity:** Linear with respect to the number of rays to store intermediate 3D points and flow vectors [S1, S3].
- **Performance:** Improves view synthesis quality, especially in dynamic scenes or with few input views [S2, S3]. It helps in optimizing camera poses when photometric loss is insufficient [S1].
- **Strengths:** Provides strong geometric constraints for dynamic scenes; helps in pose optimization [S1, S3].
- **Limitations:** Relies on accurate ground truth or pseudo-ground truth flow, which may be noisy in textureless or repetitive regions [S1, S3].

## Background
Optical Flow Loss in the context of NeRF and radiance fields was introduced to address the challenges of dynamic scene reconstruction and pose estimation. [S1] proposes it for stereo endoscopic videos, using it to supervise both the scene representation and camera poses [S1]. [S2] applies it to improve view synthesis under fewer input views, using it to guide the view synthesis network [S2]. [S3] uses it for large-scale scenes with monocular cameras, combining it with depth and photometric losses [S3]. The method leverages the fact that optical flow provides dense correspondence information between frames, which can be used to enforce geometric consistency in the learned implicit representation [S3].

## Sources
[S1] FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos, https://doi.org/10.1007/s11548-025-03446-6, fetched 2026-10-26
[S2] Bidirectional Optical Flow NeRF: High Accuracy and High Quality under Fewer Views, https://doi.org/10.1609/aaai.v37i1.25109, fetched 2026-10-29
[S3] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29

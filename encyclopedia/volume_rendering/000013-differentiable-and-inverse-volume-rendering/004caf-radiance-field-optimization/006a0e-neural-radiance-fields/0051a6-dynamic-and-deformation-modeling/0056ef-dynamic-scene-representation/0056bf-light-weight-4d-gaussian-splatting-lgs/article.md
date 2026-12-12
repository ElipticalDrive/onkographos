# Light-weight 4D Gaussian Splatting (LGS)
## Overview
Light-weight 4D Gaussian Splatting (LGS) is a method for efficient reconstruction and real-time rendering of dynamic scenes, specifically designed for surgical endoscopy [S1]. It addresses the high memory consumption and computational cost of standard 4D Gaussian Splatting by combining three compression techniques: Deformation-Aware Pruning (DAP), Gaussian-Attribute Pruning (GAP), and Feature Field Condensation (FFC) [S1]. Unlike sibling methods that may rely on heavy neural deformation fields or uncompressed Gaussian attributes, LGS achieves a model size comparable to NeRF-based methods (e.g., 15x smaller than EndoGaussian) while maintaining rendering speeds exceeding 180 FPS [S1].

## How it works
LGS optimizes a 4D Gaussian splatting representation by first training an uncompressed "teacher" model and then compressing it into a "student" model using knowledge distillation [S1]. The student model incorporates DAP, GAP, and FFC to reduce redundancy in Gaussian quantities, Gaussian attributes, and the spatial-temporal feature field, respectively [S1].

### Inputs and Outputs
*   **Inputs:** A sequence of images from a dynamic scene (e.g., endoscopic video), camera poses for each timestamp, and initial 4D Gaussian parameters (position, covariance, opacity, spherical harmonics coefficients, feature field values) from a pre-trained uncompressed model [S1].
*   **Outputs:** A compressed set of 4D Gaussians and a condensed spatial-temporal feature field capable of rendering novel views at arbitrary timestamps [S1].

### Data Structures
1.  **4D Gaussians:** Each Gaussian $k$ is defined by:
    *   Mean position $\mu_k \in \mathbb{R}^3$ and time $t_k \in \mathbb{R}$ (or implicit time dependence) [G].
    *   Covariance matrix $\Sigma_k \in \mathbb{R}^{3 \times 3}$ (or rotation/scale representation) [G].
    *   Opacity $\alpha_k \in [0, 1]$ [G].
    *   Spherical Harmonics (SH) coefficients: The dimensionality is reduced by GAP [S1].
    *   Feature values: Stored in a spatial-temporal feature grid, compressed by FFC [S1].
2.  **Spatial-Temporal Feature Field:** A 4D grid with dimensions $[D_x, D_y, D_z, D_t]$ [G]. In the compressed student model, this is condensed to a resolution of $[16, 16, 16, 25]$ [S1].

### Steps

1.  **Teacher Model Training:** Train an uncompressed 4D Gaussian Splatting model on the dynamic scene data until convergence. This model serves as the teacher [S1].
2.  **Deformation-Aware Pruning (DAP):** Prune Gaussians based on their contribution to deformation [S1].
    *   Calculate a pruning score for each Gaussian [S1].
    *   Parameters: The threshold parameter $h$ is set to 0.5, and the weighting parameter $\beta$ is set to 0.1 [S1].
    *   Remove Gaussians with scores below the threshold to minimize redundancy in Gaussian quantities [S1].
3.  **Gaussian-Attribute Pruning (GAP):** Reduce the dimensionality of Gaussian attributes (e.g., SH coefficients) to simplify texture and lighting representation in non-crucial areas [S1].
    *   Parameter: The threshold $h_{sh}$ is set to 2 [S1].
    *   This step reduces the Gaussian parameter count by approximately 40% [S1].
4.  **Feature Field Condensation (FFC):** Compress the spatial-temporal feature field to tackle high-resolution redundancy [S1].
    *   Apply 3D adaptive pooling on each 4D voxel plane of the feature field [S1].
    *   The compression is performed using a tiny MLP $F$ to preserve deformation calculation ability [S1]. For a subplane $\Phi \in \{(x, y), (x, z), (y, z), (x, t), (y, t), (z, t)\}$, the condensed feature $E_{\Phi'}$ at index $(i, j)$ is calculated as:
        $$ E_{\Phi'}(i, j) = \frac{1}{r_{\Phi1} r_{\Phi2}} \sum_{i'=i \cdot r_{\Phi1}}^{(i+1) \cdot r_{\Phi1}} \sum_{j'=j \cdot r_{\Phi2}}^{(j+1) \cdot r_{\Phi2}} E_{\Phi}(i', j') $$
        where $r_{\Phi i}$ is the compression rate on the $\Phi i$ axis [S1].
    *   The target resolution for the feature field is $[16, 16, 16, 25]$ [S1].
5.  **Knowledge Distillation Optimization:** Optimize the student model (DAP + GAP + FFC) by minimizing a combined loss function [S1].
    *   The teacher model is fixed.
    *   The student model is updated using differential rasterization [S1].
    *   Loss function:
        $$ L = L_d + L_r $$
        where $L_d$ is the distillation loss and $L_r$ is the rendering loss [S1].
    *   Distillation Loss ($L_d$): Mean Squared Error (MSE) between the rendered image of the teacher model $\hat{I}_{tch}(t)$ and the student model $\hat{I}_{stu}(t)$ at timestamp $t$:
        $$ L_d = \frac{1}{T} \sum_{t=1}^{T} \| \hat{I}_{tch}(t) - \hat{I}_{stu}(t) \|^2 $$
    *   Rendering Loss ($L_r$): MSE between the rendered image of the student model $\hat{I}_{stu}(t)$ and the ground truth image $I_{gt}(t)$ at timestamp $t$:
        $$ L_r = \frac{1}{T} \sum_{t=1}^{T} \| I_{gt}(t) - \hat{I}_{stu}(t) \|^2 $$
        where $T$ is the number of training timestamps [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# LGS Optimization Loop
# Inputs:
#   teacher_model: Uncompressed 4D Gaussian Splatting model (frozen)
#   student_model: Compressed 4D Gaussian Splatting model (trainable)
#   gt_images: List of ground truth images for timestamps t=0..T-1
#   camera_poses: List of camera poses for timestamps t=0..T-1
#   h_dap: 0.5 (DAP threshold)
#   beta_dap: 0.1 (DAP weight)
#   h_sh: 2 (GAP threshold)
#   feature_res: [16, 16, 16, 25] (FFC target resolution)

def apply_dap(gaussians, h=0.5, beta=0.1):
    # [S1] DAP score calculation formula is not provided in the sources.
    # Prune Gaussians based on their contribution to deformation.
    scores = [0.0] * len(gaussians)
    threshold = h * max(scores) if scores else 0.0
    return [g for g, s in zip(gaussians, scores) if s > threshold]

def apply_gap(gaussians, h_sh=2):
    # Reduce SH dimensionality for non-crucial areas.
    # [S1] Exact truncation logic for h_sh is not provided in the sources.
    compressed = []
    for g in gaussians:
        g.sh_coeffs = g.sh_coeffs[:h_sh]
        compressed.append(g)
    return compressed

def apply_ffc(feature_field, target_res=[16, 16, 16, 25]):
    # Compress spatial-temporal feature field using 3D adaptive pooling.
    # Preserves deformation via tiny MLP F.
    subplanes = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    for phi1, phi2 in subplanes:
        r1 = feature_field.shape[phi1] // target_res[phi1]
        r2 = feature_field.shape[phi2] // target_res[phi2]
        condensed_plane = [[0.0] * target_res[phi2] for _ in range(target_res[phi1])]
        for i in range(target_res[phi1]):
            for j in range(target_res[phi2]):
                sum_val = 0.0
                count = 0
                for i_prime in range(i * r1, (i + 1) * r1):
                    for j_prime in range(j * r2, (j + 1) * r2):
                        sum_val += feature_field[i_prime][j_prime]
                        count += 1
                condensed_plane[i][j] = sum_val / count if count > 0 else 0.0
        feature_field = condensed_plane
    return feature_field

def differentiable_rasterize(gaussians, feature_field, camera_pose, timestamp):
    # [G] Standard differentiable Gaussian rasterization step.
    return render(gaussians, feature_field, camera_pose, timestamp)

def train_lgs(teacher_model, student_model, gt_images, camera_poses, T, num_epochs=100, lr=1e-4):
    student_model.copy_params(teacher_model)
    student_model.gaussians = apply_dap(student_model.gaussians, h=h_dap, beta=beta_dap)
    student_model.gaussians = apply_gap(student_model.gaussians, h_sh=h_sh)
    student_model.feature_field = apply_ffc(student_model.feature_field, target_res=feature_res)
    
    optimizer = Optimizer(student_model.parameters(), lr=lr)
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        for t in range(T):
            img_stu = differentiable_rasterize(student_model.gaussians, student_model.feature_field, camera_poses[t], t)
            img_tch = differentiable_rasterize(teacher_model.gaussians, teacher_model.feature_field, camera_poses[t], t)
            
            # L_d = (1/T) * sum || I_tch(t) - I_stu(t) ||^2
            L_d = sum((img_tch[p] - img_stu[p]) ** 2 for p in range(len(img_tch))) / len(img_tch)
            # L_r = (1/T) * sum || I_gt(t) - I_stu(t) ||^2
            L_r = sum((gt_images[t][p] - img_stu[p]) ** 2 for p in range(len(gt_images[t]))) / len(gt_images[t])
            L = L_d + L_r
            
            optimizer.zero_grad()
            L.backward()
            optimizer.step()
            total_loss += L
            
        print(f"Epoch {epoch}, Loss: {total_loss / T}")
```

### Edge Cases and Pitfalls
*   **Pruning Aggressiveness:** Without GAP, the model size increases to 26.30MB and FPS drops to 187.9, indicating that GAP is critical for reducing Gaussian parameters by 40% and handling repetitive textures [S1].
*   **Feature Field Resolution:** Setting the feature field resolution too low may degrade deformation calculation ability, as the tiny MLP $F$ relies on sufficient spatial-temporal granularity [S1].

## Operating characteristics
*   **Memory Efficiency:** LGS achieves a model size of 25.00MB on the ENDONERF dataset and 20.40MB on the SCARED dataset [S1]. This is 15x and 9x smaller than EndoGaussian (334.5MB and 184.0MB, respectively) [S1].
*   **Rendering Speed:** LGS achieves 188.3 FPS on ENDONERF and 194.66 FPS on SCARED [S1]. This is 21.8 FPS higher than EndoGaussian and 87.9 FPS higher than EndoGS on ENDONERF [S1].
*   **Rendering Quality:** On ENDONERF, LGS achieves SSIM 0.963, PSNR 37.48, and LPIPS 0.068 [S1]. The quality difference compared to EndoGaussian is minimal (0.3 lower PSNR, 0.05 lower SSIM) [S1]. On SCARED, LGS achieves SSIM 0.826, PSNR 27.05, and LPIPS 0.297, outperforming EndoGaussian in SSIM and PSNR [S1].
*   **Strengths:** High memory efficiency comparable to NeRF-based methods; real-time rendering speeds; effective handling of dynamic surgical scenes [S1].
*   **Limitations:** Performance is specific to dynamic scenes with significant temporal redundancy; may not generalize to scenes with rapid, non-deformation-based changes without re-tuning [S1].

## Background
LGS was proposed by Liu et al. in the paper "LGS: A Light-Weight 4D Gaussian Splatting for Efficient Surgical Scene Reconstruction" [S1]. It was developed to address the challenges of rendering efficiency and memory efficiency in endoscopic reconstruction, building upon the principles of 4D Gaussian Splatting and knowledge distillation [S1]. The method is implemented using PyTorch and differential rasterization [S1].

## Sources
[S1] LGS: A Light-Weight 4D Gaussian Splatting for Efficient Surgical Scene Reconstruction, https://doi.org/10.1007/978-3-031-72384-1_62, fetched 2026-10-27

# Light-weight 4D Gaussian Splatting (LGS)
## Overview
Light-weight 4D Gaussian Splatting (LGS) is a method for efficient reconstruction and real-time rendering of dynamic scenes, specifically designed for surgical endoscopy [S1]. It addresses the high memory consumption and computational cost of standard 4D Gaussian Splatting by combining three compression techniques: Deformation-Aware Pruning (DAP), Gaussian-Attribute Pruning (GAP), and Feature Field Condensation (FFC) [S1]. Unlike sibling methods that may retain full-resolution feature fields or unpruned Gaussian attributes, LGS significantly reduces model size (up to 15x smaller than EndoGaussian) while maintaining high-quality rendering speeds [S1].

## How it works
LGS operates on the principle of knowledge distillation, where a compressed "student" model learns from an uncompressed, well-trained "teacher" model [S1]. The student model incorporates DAP, GAP, and FFC to minimize redundancy in Gaussian quantities, Gaussian attributes, and spatial-temporal feature fields, respectively [S1].

### Inputs and Outputs
*   **Inputs:**
    *   A set of training images with known camera poses and timestamps $t$ [S1].
    *   An uncompressed, well-trained 4D Gaussian Splatting model (Teacher) [S1].
    *   Hyperparameters: $h=0.5$, $\beta=0.1$ (for DAP); $h_{sh}=2$ (for GAP); Feature field resolution $[16, 16, 16, 25]$ (for FFC) [S1].
*   **Outputs:**
    *   A compressed 4D Gaussian Splatting model (Student) capable of real-time differentiable rendering [S1].

### Data Structures
The method relies on a 4D Gaussian Splatting representation augmented with a spatial-temporal feature field [S1].
1.  **Gaussian Primitives:** Standard 4D Gaussian Splatting primitives [S1].
2.  **Spatial-Temporal Feature Field:** A 4D voxel grid storing features for deformation and appearance [S1].
3.  **Deformation Field:** Preserved via a tiny MLP $F$ [S1].

### Optimization Steps
The optimization minimizes a total loss $L = L_d + L_r$ [S1].

1.  **Teacher Rendering:** Render images from the uncompressed teacher model for all training timestamps $t \in \{1, \dots, T\}$ to obtain $I_{tch}(t)$ [S1].
2.  **Student Rendering:** Render images from the student model (with DAP, GAP, FFC applied) to obtain $I_{stu}(t)$ [S1].
3.  **Ground Truth Comparison:** Compare student renders with ground truth images $I_{gt}(t)$ [S1].
4.  **Loss Calculation:**
    *   Distillation Loss $L_d$: Mean squared error between teacher and student renders [S1].
        $$
        L_d = \frac{1}{T} \sum_{t=1}^{T} \| I_{tch}(t) - I_{stu}(t) \|^2
        $$
    *   Rendering Loss $L_r$: Mean squared error between student renders and ground truth [S1].
        $$
        L_r = \frac{1}{T} \sum_{t=1}^{T} \| I_{gt}(t) - I_{stu}(t) \|^2
        $$
5.  **Backpropagation:** Update student model parameters to minimize $L$ [S1].

### Compression Techniques

#### 1. Deformation-Aware Pruning (DAP)
DAP minimizes the redundancy of unnecessary Gaussian quantities [S1].
*   **Parameters:** $h=0.5$, $\beta=0.1$ [S1].
*   **Mechanism:** Prunes Gaussians to reduce the total number of primitives [S1].

#### 2. Gaussian-Attribute Pruning (GAP)
GAP prunes the dimensions of Gaussian attributes to simplify the representation of textures and lighting in non-crucial areas [S1].
*   **Parameter:** $h_{sh}=2$ [S1].
*   **Mechanism:** Reduces attribute dimensions for Gaussians in less complex regions, lowering memory usage per Gaussian [S1].
*   **Pitfall:** Without GAP, the model size increases to 26.30MB and FPS drops to 187.9, showing GAP reduces Gaussian parameters by 40% and solves repetitive textures [S1].

#### 3. Feature Field Condensation (FFC)
FFC tackles high-resolution redundancy in the spatial-temporal feature field [S1].
*   **Resolution:** The feature field resolution is set to $[16, 16, 16, 25]$ [S1].
*   **Mechanism:** Applies 3D adaptive pooling on each 4D voxel plane to reduce the size of the voxel plane while preserving 4D features [S1].
*   **Deformation Preservation:** A tiny MLP $F$ preserves the deformation calculation ability after condensation [S1]. The condensed feature $E_{\Phi'}$ is computed from the original feature $E_{\Phi}$ using Eq. 5:
    $$
    E_{\Phi'}(i, j) = \frac{1}{r_{\Phi1} r_{\Phi2}} \sum_{i'=i \cdot r_{\Phi1}}^{(i+1) \cdot r_{\Phi1}} \sum_{j'=j \cdot r_{\Phi2}}^{(j+1) \cdot r_{\Phi2}} E_{\Phi}(i', j')
    $$
    where $\Phi \in \{(x, y), (x, z), (y, z), (x, t), (y, t), (z, t)\}$ denotes subplanes of the spatial-temporal feature field, and $r_{\Phi i}$ represents the compression rate on the $\Phi i$ axis [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mean_squared_error(img1, img2):
    """Computes MSE between two flattened image tensors."""
    return sum((a - b) ** 2 for a, b in zip(img1, img2)) / len(img1)

def apply_ffc_pooling(feature_grid, r1, r2):
    """
    Applies 3D adaptive pooling to condense the feature field per Eq. 5.
    feature_grid: dict mapping plane names to 3D arrays (depth, height, width).
    """
    condensed = {}
    for plane_name, plane_data in feature_grid.items():
        new_h = len(plane_data) // r1
        new_w = len(plane_data[0]) // r2
        new_plane = [[0.0] * new_w for _ in range(new_h)]
        for i in range(new_h):
            for j in range(new_w):
                block_sum = 0.0
                count = 0
                for di in range(r1):
                    for dj in range(r2):
                        block_sum += plane_data[i * r1 + di][j * r2 + dj]
                        count += 1
                new_plane[i][j] = block_sum / count
        condensed[plane_name] = new_plane
    return condensed

def train_lgs(teacher_model, training_data, num_epochs, lr):
    # Initialize student model by explicitly copying teacher parameters
    student_model = type(teacher_model)()
    for param_name in teacher_model.parameters:
        student_model.parameters[param_name] = teacher_model.parameters[param_name].copy()

    # Apply compression structures
    student_model.apply_dap(h=0.5, beta=0.1)
    student_model.apply_gap(h_sh=2)
    student_model.feature_field = apply_ffc_pooling(student_model.feature_field, r1=16, r2=16)

    # Optimization loop
    for epoch in range(num_epochs):
        total_distillation_loss = 0.0
        total_rendering_loss = 0.0
        T = len(training_data.timestamps)

        for t in training_data.timestamps:
            # Render teacher and student images
            I_tch = teacher_model.render(training_data.images, training_data.poses, t)
            I_stu = student_model.render(training_data.images, training_data.poses, t)
            I_gt = training_data.images[t]

            # Compute losses
            L_d = mean_squared_error(I_tch, I_stu)
            L_r = mean_squared_error(I_gt, I_stu)

            total_distillation_loss += L_d
            total_rendering_loss += L_r

        L_d_avg = total_distillation_loss / T
        L_r_avg = total_rendering_loss / T
        L = L_d_avg + L_r_avg

        # Backpropagation and parameter update
        L.backward()
        for param in student_model.parameters:
            param -= lr * param.grad
        for param in student_model.parameters:
            param.grad = 0.0

    return student_model
```

## Operating characteristics
*   **Memory Efficiency:** LGS achieves a model size of 25.00MB on the ENDONERF dataset and 20.40MB on the SCARED dataset [S1]. This is 15x and 9x smaller than EndoGaussian (334.5MB and 184.0MB, respectively) [S1].
*   **Rendering Speed:** LGS achieves 188.3 FPS on ENDONERF and 194.66 FPS on SCARED [S1]. It is 21.8 FPS faster than EndoGaussian and 87.9 FPS faster than EndoGS on ENDONERF [S1].
*   **Rendering Quality:** On ENDONERF, LGS achieves SSIM 0.963, PSNR 37.48, and LPIPS 0.068 [S1]. The quality difference compared to EndoGaussian is negligible (0.3 lower PSNR, 0.05 lower SSIM) [S1]. On SCARED, LGS achieves SSIM 0.826, PSNR 27.05, and LPIPS 0.297, outperforming EndoGaussian in SSIM and PSNR [S1].
*   **Ablation Impact:** Removing DAP increases size to 56.70MB and drops FPS to 74.44 [S1]. Removing GAP increases size to 26.30MB and drops FPS to 187.9 [S1]. Removing FFC increases size to 329.6MB and drops FPS to 177.9 [S1].
*   **Strengths:** High memory efficiency comparable to NeRF-based methods while maintaining real-time rendering speeds and high-quality visual details [S1].
*   **Limitations:** Performance is evaluated primarily on surgical endoscopic datasets (ENDONERF, SCARED); generalization to other dynamic scenes is not detailed in the sources [S1].

## Background
LGS was proposed by Liu et al. in a paper titled "LGS: A Light-Weight 4D Gaussian Splatting for Efficient Surgical Scene Reconstruction" [S1]. It is designed specifically for endoscopic reconstruction, addressing the challenges of rendering efficiency and memory efficiency in dynamic surgical scenes [S1]. The method builds upon the differentiable rendering framework of 4D Gaussian Splatting and incorporates knowledge distillation from a pre-trained uncompressed model [S1].

## Sources
[S1] LGS: A Light-Weight 4D Gaussian Splatting for Efficient Surgical Scene Reconstruction, https://doi.org/10.1007/978-3-031-72384-1_62, fetched 2026-10-27

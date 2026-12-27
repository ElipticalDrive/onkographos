# DIF-Net

Also called: Continuous Intensity Field Representation, Deep Intensity Field Network

## Overview
DIF-Net is a supervised deep learning method for sparse-view Cone-Beam CT (CBCT) reconstruction that formulates the CT volume as a continuous intensity field $g: \mathbb{R}^3 \rightarrow \mathbb{R}$, regressing the intensity value $v$ of an arbitrary 3D point $p$ from $K$ 2D projections $I$ [S1]. Unlike NeRF-based methods that require per-patient optimization, DIF-Net learns prior knowledge from a large dataset, enabling high-quality reconstruction from extremely sparse views ($\le 10$) without per-scan training [S1]. It differs from voxel-based methods by avoiding 3D CNNs for feature decoding, thereby reducing memory requirements and enabling scalable output resolutions without model retraining [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $K$ 2D projection images $I = \{I_1, \dots, I_K\}$, where each $I_i \in \mathbb{R}^{H \times W}$ [S1]. The projections correspond to scanning angles $\alpha_i$ and imaging parameters $\beta$ (distance, spacing) [S1].
*   **Outputs:** A 3D volume of intensity values $V$, where each voxel's intensity is the output of the network for its corresponding 3D coordinate [S1].

**Data Structures:**
*   **Feature Maps:** $\{F_1, \dots, F_K\}$, where $F_i \in \mathbb{R}^{C \times H \times W}$ [S1]. $C$ is the number of feature channels (default 128) [S1].
*   **Point Coordinates:** A set of 3D points $P = \{p_1, \dots, p_N\}$ in world coordinates, ranging from $(0,0,0)$ to $(s_h H, s_w W, s_d D)$ [S1].
*   **Intensity Values:** Scalar values $v \in \mathbb{R}$ [S1].

**Parameters:**
*   $K$: Number of sparse projection views. Typical value: $\le 10$ [S1].
*   $C$: Number of output feature channels in the U-Net encoder. Value: 128 [S1].
*   $N$: Number of points sampled per training iteration. Typical value: 10,000 [S1].
*   $s$: Scaling ratio for output resolution. Condition: $s > 1$ [S1].
*   Intensity Threshold: Value to distinguish foreground from background. Value: $10^{-5}$ [S1].
*   Optimizer: Stochastic Gradient Descent (SGD) with momentum 0.98 and initial learning rate 0.01 [S1].
*   Learning Rate Schedule: Decreased by a factor of $0.001^{1/400} \approx 0.9829$ per epoch [S1].
*   Batch Size: 4 [S1].
*   Training Epochs: 400 [S1].

**Step-by-Step Method:**

1.  **Feature Extraction:**
    For each projection $I_i$, extract feature maps $F_i$ using a shared 2D encoder [S1]. The encoder is a U-Net [S1].
    $$ F_i = \text{Encoder}(I_i), \quad F_i \in \mathbb{R}^{C \times H \times W} $$

2.  **View-Specific Querying:**
    For a 3D point $p \in \mathbb{R}^3$ and view $i$ with angle $\alpha_i$ and parameters $\beta$:
    a. Compute 2D projection coordinates $p'_i \in \mathbb{R}^2$ using the projection function $\phi$:
    $$ p'_i = \phi(p, \alpha_i, \beta) $$
    The projection function $\phi$ transforms $p$ from the world coordinate system to the scanner coordinate system via rotation matrix $R(\alpha_i) \in \mathbb{R}^{4 \times 4}$, projects onto the 2D imaging panel via projection matrix $A(\beta) \in \mathbb{R}^{3 \times 4}$, and applies homogeneous division $H: \mathbb{R}^3 \rightarrow \mathbb{R}^2$ [S1]:
    $$ \phi(p, \alpha_i, \beta) = H \left( A(\beta) R(\alpha_i) \begin{bmatrix} p \\ 1 \end{bmatrix} \right) $$
    b. Query the view-specific feature $f_i \in \mathbb{R}^C$ from feature map $F_i$ via bilinear interpolation $\pi$:
    $$ f_i = \pi(F_i, p'_i) $$

3.  **Cross-View Fusion:**
    Aggregate the list of $K$ view-specific features $F(p) = \{f_1, \dots, f_K\}$ into a single vector $\bar{f} \in \mathbb{R}^C$ using a set function $\delta(\cdot)$ [S1].
    *   **Implementation (Uniform Angles):** If training and test angles are uniformly sampled (e.g., $0^\circ$ to $180^\circ$), $F(p)$ is treated as an ordered list [S1]. $\delta(\cdot)$ is implemented as a 2-layer MLP:
        $$ \bar{f} = \text{MLP}_{\text{fusion}}([f_1, \dots, f_K]) $$
        Architecture: $K \times C \rightarrow \lfloor K/2 \rfloor \times C \rightarrow 1 \times C$ (The source describes the MLP structure as $K \rightarrow \lfloor K/2 \rfloor \rightarrow 1$, implying the reduction happens on the view dimension, resulting in a vector of size $C$) [S1].
    *   **Alternative (Non-Uniform Angles):** If view angles are inconsistent, use max pooling or average pooling [S1].

4.  **Intensity Regression:**
    Apply a 4-layer MLP to the fused feature $\bar{f}$ to regress the intensity value $v \in \mathbb{R}$:
    $$ v = \text{MLP}_{\text{reg}}(\bar{f}) $$
    Architecture: $C \rightarrow 2C \rightarrow \lfloor C/2 \rfloor \rightarrow \lfloor C/8 \rfloor \rightarrow 1$ [S1].

5.  **Training Sampling:**
    To handle class imbalance (background air ~62%, foreground bones/organs ~38%):
    a. Identify foreground and background areas using an intensity threshold of $10^{-5}$ via binary classification on ground truth [S1].
    b. Randomly sample $N$ points (default 10,000) from the world coordinate range $(0,0,0)$ to $(s_h H, s_w W, s_d D)$ [S1].
    c. Ensure balanced sampling: $N/2$ points from foreground and $N/2$ points from background [S1].

6.  **Loss Calculation:**
    Compute ground-truth intensity values $\hat{V} = \{\hat{v}_1, \dots, \hat{v}_N\}$ for the sampled points using trilinear interpolation from the ground-truth CT volume [S1].
    Calculate the Mean-Square-Error (MSE) loss:
    $$ L(V, \hat{V}) = \frac{1}{N} \sum_{i=1}^{N} (v_i - \hat{v}_i)^2 $$

7.  **Inference/Reconstruction:**
    a. Uniformly sample a dense point set covering all voxels [S1]. For a target resolution $H \times W \times D$, sample $H \times W \times D$ points from $(0,0,0)$ to $(s_h H, s_w W, s_d D)$ [S1].
    b. For scalable resolutions, sample $\lfloor H/s \rfloor \times \lfloor W/s \rfloor \times \lfloor D/s \rfloor$ points to generate a coarse image (speed) or $\lfloor sH \rfloor \times \lfloor sW \rfloor \times \lfloor sD \rfloor$ points for higher resolution, where $s > 1$ [S1].
    c. Input projections and points to DIF-Net to generate intensity values, reconstructing the CT volume [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DIFNet(nn.Module):
    def __init__(self, K, C=128, H=256, W=256):
        super(DIFNet, self).__init__()
        self.K = K
        self.C = C
        # Shared 2D U-Net encoder [S1]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, C, 3, padding=1), nn.ReLU(),
            nn.Conv2d(C, C, 3, padding=1), nn.ReLU()
        )
        
        # Cross-View Fusion MLP [S1]
        # Architecture: (K*C) -> (K//2)*C -> C
        fusion_hidden = (K // 2) * C
        self.fusion_mlp = nn.Sequential(
            nn.Linear(K * C, fusion_hidden), nn.ReLU(),
            nn.Linear(fusion_hidden, C)
        )
        
        # Intensity Regression MLP [S1]
        # Architecture: C -> 2C -> C//2 -> C//8 -> 1
        self.reg_mlp = nn.Sequential(
            nn.Linear(C, 2 * C), nn.ReLU(),
            nn.Linear(2 * C, C // 2), nn.ReLU(),
            nn.Linear(C // 2, C // 8), nn.ReLU(),
            nn.Linear(C // 8, 1)
        )

    def forward(self, projections, points, angles, params):
        """
        projections: Tensor of shape (K, 1, H, W)
        points: Tensor of shape (N, 3) in world coordinates
        angles: Tensor of shape (K,) containing alpha_i
        params: Tensor of shape (K, ...) containing beta (distance, spacing, etc.)
        """
        # Step 1: Feature Extraction [S1]
        features = self.encoder(projections)  # Shape: (K, C, H, W)
        
        # Step 2: View-Specific Querying [S1]
        projected_coords = []
        for i in range(self.K):
            # Compute projection coordinates p'_i for all N points [S1]
            # phi(p, alpha, beta) = H(A(beta) * R(alpha) * [p; 1])
            p_homo = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)  # (N, 4)
            R = self._get_rotation_matrix(angles[i])  # (4, 4)
            A = self._get_projection_matrix(params[i])  # (3, 4)
            panel_homo = torch.matmul(torch.matmul(p_homo, R.t()), A.t())  # (N, 3)
            # Homogeneous division H [S1]
            x = panel_homo[:, 0] / panel_homo[:, 2]
            y = panel_homo[:, 1] / panel_homo[:, 2]
            projected_coords.append(torch.stack([x, y], dim=1))  # (N, 2)
            
        # Query features using bilinear interpolation [S1]
        view_specific_features = []
        for i in range(self.K):
            # Normalize coordinates to [-1, 1] for grid_sample
            grid_x = (projected_coords[i][:, 0] / (W - 1)) * 2 - 1
            grid_y = (projected_coords[i][:, 1] / (H - 1)) * 2 - 1
            grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(1).unsqueeze(1)  # (N, 1, 1, 2)
            feat_map = features[i].unsqueeze(0)  # (1, C, H, W)
            sampled = F.grid_sample(feat_map, grid, align_corners=True)  # (1, C, 1, 1)
            f_i = sampled.squeeze()  # (C,)
            view_specific_features.append(f_i)
            
        # Stack to (N, K, C) and reshape for MLP [S1]
        view_specific_features = torch.stack(view_specific_features, dim=1)  # (N, K, C)
        view_specific_features_flat = view_specific_features.view(-1, self.K * self.C)
        
        # Step 3: Cross-View Fusion [S1]
        fused_features = self.fusion_mlp(view_specific_features_flat)  # (N, C)
        
        # Step 4: Intensity Regression [S1]
        intensities = self.reg_mlp(fused_features).squeeze(-1)  # (N,)
        
        return intensities

    def _get_rotation_matrix(self, angle):
        # Standard 3D rotation matrix extended to 4x4 homogeneous [G]
        rad = torch.tensor(angle)
        c, s = torch.cos(rad), torch.sin(rad)
        R = torch.eye(4)
        R[0, 0], R[0, 2] = c, -s
        R[2, 0], R[2, 2] = s, c
        return R

    def _get_projection_matrix(self, params):
        # Standard perspective projection matrix [G]
        # Assumes params contains focal length and principal point
        return torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=torch.float32)
```

**Edge Cases and Pitfalls:**
*   **Class Imbalance:** Uniform sampling leads to imbalanced prediction because background (air) occupies more space than foreground (bones/organs) [S1]. Using an intensity threshold of $10^{-5}$ to balance foreground and background sampling is critical [S1].
*   **Point Count:** Using fewer points (e.g., 5,000) may destabilize the loss and gradient during training, leading to performance degradation [S1]. 10,000 points are sufficient for best performance [S1].
*   **View Angle Consistency:** The MLP fusion assumes uniformly sampled angles [S1]. If view angles are inconsistent across training/test data, max pooling is a more general solution [S1].
*   **Encoder Choice:** Using a pre-trained ResNet18 encoder instead of U-Net does not bring improvement (PSNR/SSIM: 29.2/0.92 vs 29.3/0.92), indicating U-Net is powerful enough for feature extraction in this task [S1].

## Operating characteristics
*   **Time Complexity:** Reconstruction time is ultrafast, approximately 1.6 seconds for a 256³ resolution volume with 10 views (batch size 1) [S1]. This is significantly faster than iterative methods like SART (106s) and NeRF-based methods like NAF (738s) [S1].
*   **Memory Complexity:** Training memory cost is 7,617 MB for DIF-Net (10-view, 256³ resolution, batch size 1) [S1]. This is higher than NAF (3,095 MB) but lower than SART (3,273 MB) and FDK (339 MB) when comparing the specific metrics reported in the evaluation table [S1].
*   **Image Quality:** On a knee CBCT dataset, DIF-Net achieves PSNR 29.3 dB and SSIM 0.92 [S1]. This outperforms FDK (16.9/0.23), SART (26.7/0.86), NAF (24.3/0.75), and FBPConvNet (26.7/0.84) [S1].
*   **Scalability:** Enables scalable output resolutions without model retraining by sampling different point densities (coarse or high-res) [S1].
*   **Strengths:** Ultrafast reconstruction, high image quality from extremely sparse views, no per-patient optimization, scalable resolution [S1].
*   **Limitations:** Requires a large dataset for training (supervised), relies on accurate projection geometry parameters [S1].

## Background
DIF-Net was introduced by Yiqun Lin, Zhongjin Luo, Wei Zhao, and Xiaomeng Li in 2023 [S1]. It is the first method to introduce a continuous intensity field for supervised CBCT reconstruction [S1]. It addresses the limitations of voxel-based methods (high memory, fixed resolution) and NeRF-based methods (per-patient optimization, slower inference) [S1]. The method is implemented using PyTorch on a single NVIDIA RTX 3090 GPU [S1].

## Sources
[S1] Learning Deep Intensity Field for Extremely Sparse-View CBCT Reconstruction, https://doi.org/10.48550/arXiv.2303.06681, fetched 2026-10-27

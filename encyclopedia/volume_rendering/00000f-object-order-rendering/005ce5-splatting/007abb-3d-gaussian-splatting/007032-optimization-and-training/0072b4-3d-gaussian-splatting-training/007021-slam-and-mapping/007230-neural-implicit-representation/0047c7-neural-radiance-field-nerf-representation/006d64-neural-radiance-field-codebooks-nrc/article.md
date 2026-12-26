# Neural Radiance Field Codebooks (NRC)
## Overview
Neural Radiance Field Codebooks (NRC) is a scalable method for learning object-centric representations through novel view reconstruction, enabling the discovery of reoccurring visual and geometric patterns across scenes [S1, unofficial]. It differs from standard NeRF by mapping continuous spatial features to a discrete, finite codebook of object categories, which allows for constant rendering compute regardless of object count and supports an unbounded number of objects per scene [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Input image $I_h \in \mathbb{R}^{3 \times H \times W}$, novel view image $I'_h \in \mathbb{R}^{3 \times H \times W}$, relative camera pose between input and novel view [S1, unofficial].
*   **Outputs:** Rendered novel view image, object codes $L$, encoder parameters $\theta$, variation module parameters [S1, unofficial].

**Data Structures:**
*   **Codebook $L$:** A set of $k$ categorical object codes $l_i \in \mathbb{R}^d$ [S1, unofficial].
*   **Spatial Feature Map $f_h$:** Output of encoder $F_\theta$, shape $\mathbb{R}^{d \times H/k \times W/k}$ [S1, unofficial].
*   **Variation Module:** A convolutional network that transforms categorical codes and feature vectors into fine-grained instance codes [S1, unofficial].

**Parameters:**
*   $k$: Codebook size (number of codes). Depends on scene complexity and is dynamically added [S1, unofficial].
*   $\lambda$: Scaling hyperparameter for adding new codes [S1, unofficial].
*   $\theta$: Encoder parameters [S1, unofficial].

**Steps:**
1.  **Encoding:** Process input image $I_h$ through convolutional network $F_\theta$ to obtain spatial feature map $f_h \in \mathbb{R}^{d \times H/k \times W/k}$ [S1, unofficial].
2.  **Projection:** For each point $(x, y, z)$ in world coordinates of the novel view, project to camera coordinates $(x, y)$ in the input frame using the relative camera pose [S1, unofficial].
3.  **Feature Selection:** Select the spatial feature $f_{h_{x,y}} \in \mathbb{R}^d$ from the patch in $f_h$ that contains the projected coordinates $(x, y)$ [S1, unofficial].
4.  **Code Assignment (Inference):** Assign a code $l^*$ from the shared codebook $L$ to the feature $f_{h_{x,y}}$ using arg max 1-nearest-neighbors with Straight-Through Estimator (STE) [S1, unofficial].
5.  **Code Assignment (Backward Pass):** Use a softmax relaxation of nearest-neighbors during the backward pass in conjunction with STE to enable learning of the codebook elements [S1, unofficial].
6.  **Variation Encoding:** Pass the assigned categorical code $l^*$ and the original feature vector $f_{h_{x,y}}$ to the Variation Module to transform them into fine-grained instance codes [S1, unofficial].
7.  **Rendering:** Condition a volumetric renderer on the instance code, view direction, and positional encodings to render the scene region from the novel view [S1, unofficial].
8.  **Loss Calculation:** Compare the rendered image to the ground truth novel view using L2 pixel loss [S1, unofficial].
9.  **Optimization:** Learn the categorical codes, assignment mechanism, and volumetric renderer jointly in an end-to-end fashion [S1, unofficial].
10. **Dynamic Codebook Expansion:** Add new codes to $L$ using step functions with STE to handle scene complexity [S1, unofficial].

**Formulas:**
*   **Inference Assignment (STE):**
    $$l^*(x, y) \leftarrow \arg \max_{l_i; i \in [k]} \frac{e^{-\|l_i - f_{h_{x,y}}\|^2}}{\sum_{j=1}^k e^{-\|l_j - f_{h_{x,y}}\|^2}} \quad \text{(STE)} \quad [S1, \text{unofficial}, unofficial]$$
    The source labels this as arg max but provides a softmax-like numerator/denominator structure in Eq 1, applying STE [S1, unofficial].

*   **Backward Pass Assignment (Softmax Relaxation):**
    $$l_{back}(x, y) \leftarrow \frac{e^{-\|l_i - f_{h_{x,y}}\|^2}}{\sum_{j=1}^k e^{-\|l_j - f_{h_{x,y}}\|^2}} \quad [S1, \text{unofficial}, unofficial]$$
    The source uses $l_i$ in the numerator but implies the specific assigned code's contribution or the full softmax distribution for gradient flow [S1, unofficial].

*   **Dynamic Code Addition:**
    $$l_i \leftarrow T\left(\sigma(s - i / \lambda)\right) \cdot l_i; \quad T(a, t) := \begin{cases} 1, & a > t \\ 0, & a \le t \end{cases} \quad [S1, \text{unofficial}, unofficial]$$
    Where $T$ is a binarization function in the forward pass and lets gradients pass through using STE in the back pass. $\sigma(\cdot)$ is the sigmoid function, $\lambda$ is a scaling hyperparameter [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class STEAssign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, codes):
        dists = torch.cdist(features, codes)  # (N, k)
        probs = torch.softmax(-dists, dim=1) # Softmax relaxation for backward
        indices = torch.argmax(probs, dim=1) # Argmax for forward
        selected = codes[indices]            # Straight-through: forward uses hard assignment
        ctx.save_for_backward(probs)
        return selected, indices

    @staticmethod
    def backward(ctx, grad_selected, grad_indices):
        probs, = ctx.saved_tensors
        # Gradients flow through the softmax relaxation
        return probs @ grad_selected, None

def project_to_camera(world_pts, cam_pose):
    """Projects world coordinates (N,3) to camera 2D coordinates (N,2) using relative pose."""
    ones = torch.ones(world_pts.size(0), 1, device=world_pts.device)
    homo_pts = torch.cat([world_pts, ones], dim=1)  # (N, 4)
    cam_pts = (cam_pose @ homo_pts.T).T              # (N, 4)
    return cam_pts[:, :2] / cam_pts[:, 3:4]          # (N, 2) normalized coordinates

def sample_features(feature_map, cam_coords):
    """Samples features from spatial map at normalized camera coordinates (N,2)."""
    # Normalize to [-1, 1] for grid_sample
    norm_coords = 2.0 * cam_coords - 1.0
    norm_coords = norm_coords.unsqueeze(1).unsqueeze(1)  # (N, 1, 1, 2)
    # feature_map: (B, d, H/k, W/k)
    sampled = F.grid_sample(feature_map, norm_coords, align_corners=True)
    return sampled.squeeze(-1).squeeze(-1).permute(0, 2, 1)  # (B, N, d)

class NRC:
    def __init__(self, encoder, variation_module, renderer, codebook_size=10, lambda_param=1.0, d=64):
        self.encoder = encoder
        self.variation_module = variation_module
        self.renderer = renderer
        self.codebook_size = codebook_size
        self.lambda_param = lambda_param
        self.d = d
        self.codes = nn.Parameter(torch.randn(codebook_size, d))
        self.step_counter = 0

    def encode(self, image):
        return self.encoder(image)

    def assign_codes(self, features, codes):
        return STEAssign.apply(features, codes)

    def add_code(self, s):
        """Dynamically adds/gates codes using step functions with STE."""
        indices = torch.arange(self.codes.size(0), device=self.codes.device)
        gate = torch.sigmoid(s - indices / self.lambda_param)
        # Forward: binarize, backward: pass gradient through sigmoid
        gate_hard = (gate > 0.5).float()
        self.codes = gate_hard.unsqueeze(1) * self.codes
        return self.codes

    def render(self, instance_codes, view_dirs, positions):
        return self.renderer(instance_codes, view_dirs, positions)

    def train_step(self, input_image, novel_view_image, camera_pose, novel_view_points):
        # 1. Encode
        f_h = self.encode(input_image)
        
        # 2. Project
        cam_coords = project_to_camera(novel_view_points, camera_pose)
        
        # 3. Select features
        features = sample_features(f_h, cam_coords)
        
        # 4. Assign codes (Inference forward pass)
        selected_codes, indices = self.assign_codes(features, self.codes)
        
        # 5. Variation Module
        instance_codes = self.variation_module(selected_codes, features)
        
        # 6. Render
        view_dirs = novel_view_points  # Simplified: using positions as view directions for illustration
        rendered_image = self.render(instance_codes, view_dirs, novel_view_points)
        
        # 7. Loss
        loss = F.mse_loss(rendered_image, novel_view_image)
        
        # 8. Backward pass uses softmax relaxation via STEAssign
        loss.backward()
        
        return loss
```

**Edge Cases and Pitfalls:**
*   **Non-differentiable Assignment:** The nearest-neighbor assignment used during inference is non-differentiable, preventing gradient propagation to the encoder and codebook [S1, unofficial]. This is mitigated by using STE and softmax relaxation during the backward pass [S1, unofficial].
*   **Dynamic Codebook:** Learning when to add new codes is non-trivial because the number and selection of codes is discrete and non-differentiable [S1, unofficial]. This is addressed using step functions with STE [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Constant rendering compute, whereas other methods' computational cost grows linearly with the number of objects [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Enables constant rendering compute; allows an unbounded number of objects per scene; discovers reoccurring visual and geometric patterns across scenes; transfers well to object navigation and unsupervised segmentation [S1, unofficial].
*   **Limitations:** Dynamic codebook addition is complex due to discrete nature; requires joint optimization of encoder, codebook, and renderer [S1, unofficial].
*   **When to use:** When object-centric representation is needed, especially for scenes with many objects or varying complexity, and when transferability to downstream tasks like navigation or segmentation is desired [S1, unofficial].
*   **When not to use:** When scene complexity is low and constant compute is not a priority, or when a fixed number of objects is sufficient and known a priori [S1, unofficial].

## Background
NRC was introduced in 2023 by authors associated with ICLR 2023 [S1, unofficial]. It builds on Neural Radiance Fields (NeRF) [S1, unofficial]. It addresses limitations of current 3D object-centric methods, such as fixed hyper-parameters for object count and scaling computational cost with object number [S1, unofficial]. It is evaluated on unsupervised segmentation, object navigation, and depth ordering tasks on synthetic (THOR/ProcTHOR) and real (NYU Depth) scenes [S1, unofficial].

## Sources
[S1] Neural Radiance Field Codebooks, https://doi.org/10.48550/arXiv.2301.04101, fetched 2026-10-29 (unofficial)

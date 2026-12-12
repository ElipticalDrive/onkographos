# Large Reconstruction Model (LRM)
## Overview
Large Reconstruction Model (LRM) is a feedforward neural network that maps a single input image (or a set of views) directly to a 3D representation in one transformer pass, eliminating the need for per-scene optimization [S1, unofficial][S3, unofficial]. It solves the latency bottleneck of iterative 3D reconstruction by predicting a triplane neural representation, which is then rendered via a differentiable renderer [S1, unofficial][S2]. It is distinguished from its siblings by its foundational role as a triplane-based predictor trained on large-scale datasets like Objaverse, whereas variants like GS-LRM predict Gaussian primitives and InstantMesh predicts meshes [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A single RGB image $I$ (or a viewset $V=\{I_i\}$) and corresponding camera parameters $\pi$ [S2].
- Output: A 3D representation $\theta$ (typically a triplane) [S1, unofficial][S2].

**Data Structures:**
- **Triplane:** A 3D representation consisting of three 2D feature planes (XY, YZ, XZ) that encode spatial information [S2].
- **Transformer Blocks:** The model processes features through a sequence of transformer blocks with Pre-Layer Normalization, Multi-Head Attention (16 heads), and an MLP with 4096 hidden units [G].
- **Splatter Layer:** A component that splats source view features into a new triplane, taking previous block outputs as prior shape encoding [S2].

**Steps:**
1. **Feature Extraction:** A backbone network extracts a pixel-wise feature map $\mathbf{v}=\psi(I_i)$ from each image $I_i$ in the input viewset [S2].
2. **Lifting (Splatter):** The feature maps are lifted into a 3D representation $\tilde{\theta}$ using the Splatter layer [S2].
3. **Transformer Processing:** The lifted representation $\tilde{\theta}$ is input to the model $\Phi$ to output the final 3D representation $\theta=\Phi_\theta(\tilde{\theta})$ [S2]. The architecture inserts a Splatter layer every 3 transformer blocks (i.e., 5 blocks in total), which splats source view features into a new triplane using previous block outputs as prior shape encoding [S2].
4. **Triplane Prediction:** The transformer output is decoded into a triplane representation $\theta$ [S1, unofficial].
5. **Rendering:** The triplane $\theta$ is rendered into novel view images $\hat{I} = R(\theta, \pi)$ using a differentiable renderer [S2].

**Formulas:**
- The model learns a mapping $\theta=\Phi(V, \pi)$ from the viewset and cameras to the 3D representation [S2].
- The training loss minimizes the difference between the rendered image $\hat{I}$ and the ground truth $I$: $L = \mathcal{L}(\hat{I}, I)$ [S2].

**Parameters:**
- Training Data: Objaverse and Objaverse-XL [S1, unofficial].
- Loss Functions: Photometric losses (e.g., LPIPS, SSIM) [S2].
- Architecture: 5 transformer blocks total with Pre-LN, MHA (16 heads), MLP (4096) [S2][G]. Splatter inserted after the 3rd block [S2].

**Edge Cases and Pitfalls:**
- Resolution limits: Performance may degrade on high-resolution inputs if the transformer context window or triplane resolution is insufficient [G].
- Memory efficiency: The renderer's memory efficiency enables LPIPS optimization without the added complexity of deferred backpropagation used in earlier LRM implementations [S2].
- Single-view inference: Predicting 3D structure from one or few views inherently constrains geometric completeness, requiring the model to rely on learned priors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class LRM(nn.Module):
    def __init__(self, num_views=1, triplane_res=256):
        super().__init__()
        self.num_views = num_views
        self.triplane_res = triplane_res
        # Feature extractor backbone [G]
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        # Transformer encoder: 5 blocks total, Pre-LN, MHA(16 heads), MLP(4096) [S2][G]
        self.transformer_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=512, nhead=16, dim_feedforward=4096, norm_first=True)
            for _ in range(5)
        ])
        # Triplane decoder [G]
        self.triplane_decoder = nn.Linear(512, 3 * triplane_res * triplane_res)
        # Splatter layer for lifting features to triplane [S2]
        self.splatter = nn.ConvTranspose2d(64, 512, kernel_size=8, stride=8)

    def forward(self, images: torch.Tensor, cameras: torch.Tensor) -> torch.Tensor:
        """
        images: [B, N, 3, H, W]
        cameras: [B, N, 16] # e.g., extrinsics + intrinsics
        """
        B, N, C, H, W = images.shape
        # 1. Extract pixel-wise feature maps v = psi(I_i) [S2]
        features = self.backbone(images.view(-1, C, H, W)) # [B*N, 64, 1, 1]
        features = features.view(B, N, -1) # [B, N, 64]

        # 2. Lift to 3D representation theta_tilde with Splatter [S2]
        features_2d = features.permute(0, 1, 2, 3, 4).squeeze(-1).squeeze(-1)
        theta_tilde = self.splatter(features_2d) # [B, N, 512, 1, 1]

        # 3. Process through transformer blocks, inserting Splatter every 3 blocks [S2]
        x = theta_tilde.view(B * N, -1, 1, 1) # [B*N, 512, 1, 1]
        for i, block in enumerate(self.transformer_blocks):
            x = block(x) # Standard Pre-LN transformer block [G]
            if (i + 1) % 3 == 0: # Insert Splatter after 3rd block
                prior = self.splatter(x)
                x = prior # Splat source view features into new triplane [S2]

        # 4. Decode to final 3D representation theta [S2]
        x = x.mean(dim=1) # [B, 512, 1, 1]
        theta = self.triplane_decoder(x) # [B, 3 * 256 * 256]
        return theta.view(B, 3, self.triplane_res, self.triplane_res)
```
## Subtopics

### [Large Gaussian Reconstruction Model (GRM)](5961-large-gaussian-reconstruction-model-grm.md)
The Large Gaussian Reconstruction Model (GRM) is a feedforward neural network for single-image or multi-view to 3D reconstruction that directly predicts Gaussian maps. It builds on [Large Reconstruction Model (LRM)](5959-large-reconstruction-model-lrm.md) by replacing its output format with Gaussian primitives, supporting both single and multi-view inputs.

## Operating characteristics
- **Time Complexity:** $O(1)$ per scene after training, as it is a feedforward model [S1, unofficial].
- **Memory Complexity:** Depends on the transformer size and triplane resolution. Typically requires significant VRAM for the model weights and intermediate activations [G].
- **Performance:** Enables real-time reconstruction on a single GPU and faster downstream rendering compared to iterative methods [S1, unofficial].
- **Strengths:** Real-time reconstruction, scalability to large datasets, no per-scene optimization required [S1, unofficial][S2].
- **Limitations:** Geometric accuracy is constrained by the training data distribution and single-view inference [S1, unofficial].
- **When to use:** When fast, approximate 3D reconstruction from single or few images is needed [S1, unofficial].
- **When not to use:** When high-fidelity, precise geometry is required, or when iterative optimization is feasible [G].
## Background
LRM was introduced as a feedforward model for single image to 3D reconstruction and published at ICLR 2024 [S3, unofficial]. It represents a shift from per-scene optimization to feedforward prediction, leveraging large-scale datasets like Objaverse and Objaverse-XL [S1, unofficial]. It is a foundational method in the field of feedforward 3D reconstruction, inspiring variants like GS-LRM and InstantMesh [S1, unofficial].
## Sources
[S1] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] Lightplane: Highly-Scalable Components for Neural 3D Fields, https://doi.org/10.1109/3dv66043.2025.00058, fetched 2026-10-29
[S3] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)

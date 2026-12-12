# NeRF with Per-Image Embeddings

Also called: GLO (Global Lighting) Embeddings, GLO Model Variant, GLO Vectors, Global Lighting Embeddings, NeRF with Global Lighting Optimization Embeddings

## Overview
NeRF with Per-Image Embeddings (also known as GLO) learns a global, camera-specific feature vector for each input image to account for per-image photometric variations (such as lighting changes or white balance differences) [S1][S2, unofficial]. It sets itself apart from standard NeRF variants by injecting these learned embeddings into the color prediction MLP, effectively neutralizing photometric variation during training to produce a consistent, photometrically averaged reconstruction at test time [S1]. Unlike Stable View Synthesis (SVS), which modifies scene brightness to explain camera variation, GLO learns a dedicated embedding per image [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D position $\mathbf{x} \in \mathbb{R}^3$, view direction $\mathbf{d} \in \mathbb{R}^3$, and camera ID $c \in \{0, \dots, N-1\}$ [G].
*   **Outputs:** Color $\mathbf{c} \in \mathbb{R}^3$ (and optionally density $\sigma \in \mathbb{R}$, though GLO primarily affects color) [G].

**Data Structures:**
*   **GLO Embedding Table:** A learnable parameter tensor `glo_embeddings` of shape `(num_glo_embeddings, num_glo_features)` [S2, unofficial].
    *   `num_glo_embeddings`: Integer, upper bound on the maximum number of training images (default: 1000) [S2, unofficial].
    *   `num_glo_features`: Integer, dimensionality of the embedding vector (default: 0, which disables the feature) [S2, unofficial].

**Parameters:**
*   `num_glo_features`: Length of the GLO vector. If 0, GLO is disabled [S2, unofficial].
*   `num_glo_embeddings`: Size of the embedding table [S2, unofficial].

**Steps:**
1.  **Retrieve Embedding:** If `num_glo_features > 0` and `is_prop` is False, retrieve the embedding vector $\mathbf{e}_c$ for camera ID $c$ from the `glo_embeddings` table [S2, unofficial]. If disabled or `is_prop` is True, set $\mathbf{e}_c = \mathbf{0}$ [S1][S2, unofficial].
2.  **Feature Concatenation:** Concatenate the retrieved embedding $\mathbf{e}_c$ with the features passed to the color MLP [S1][S2, unofficial].
3.  **Color Prediction:** Pass the concatenated features through the color prediction MLP to predict the final color $\mathbf{c}$ [S1][S2, unofficial].
4.  **Test-Time Evaluation:** Set the embedding vector $\mathbf{e}_c$ to $\mathbf{0}$ for all rays to produce a reconstruction corresponding to the photometric average of all input cameras [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class NeRFWithGLO(nn.Module):
    def __init__(self, num_glo_features=0, num_glo_embeddings=1000):
        super().__init__()
        self.num_glo_features = num_glo_features
        self.num_glo_embeddings = num_glo_embeddings
        
        # Initialize embedding table
        if num_glo_features > 0:
            self.glo_embeddings = nn.Embedding(num_glo_embeddings, num_glo_features)
        else:
            self.glo_embeddings = None
            
        # [G] The color MLP is defined in the parent article [MLPRender_Fea].
        # A minimal linear projection is provided here for self-contained validity.
        self.color_mlp = nn.Linear(num_glo_features + 3, 3)

    def forward(self, positions, directions, camera_ids, is_prop=False):
        """
        Args:
            positions: (N, 3) Tensor of 3D positions
            directions: (N, 3) Tensor of view directions
            camera_ids: (N,) Tensor of integer camera IDs
            is_prop: Boolean, True if this is a proposal network pass
            
        Returns:
            colors: (N, 3) Tensor of predicted RGB colors
        """
        glo_vec = None
        
        # Step 1: Retrieve GLO embedding
        if self.glo_embeddings is not None and not is_prop:
            # Clamp camera IDs to ensure they are within bounds
            clamped_ids = torch.clamp(camera_ids, 0, self.num_glo_embeddings - 1)
            glo_vec = self.glo_embeddings(clamped_ids)
        else:
            # If disabled or proposal step, use zero vector
            if self.glo_embeddings is not None:
                glo_vec = torch.zeros(positions.shape[0], self.num_glo_features, device=positions.device)
            else:
                glo_vec = None
                
        # Step 2: Concatenate with other features
        # [G] Standard NeRF positional encoding is applied to view directions, not positions.
        if glo_vec is not None:
            features = torch.cat([directions, glo_vec], dim=-1)
        else:
            features = directions
            
        # Step 3: Predict color
        colors = self.color_mlp(features)
        
        return colors
```

**Edge Cases and Pitfalls:**
*   **Proposal Networks:** The GLO embedding must be disabled (set to zero) during proposal network stages (`is_prop=True`) to maintain consistency with the base NeRF architecture [S2, unofficial].
*   **Test-Time Evaluation:** Setting the embedding to zero at test time yields the "photometric average" reconstruction, while using trained embeddings renders specific camera lighting that may lower standard metrics on datasets with inconsistent lighting [S1].
*   **Dimensionality:** If `num_glo_features` is 0, the feature is disabled, requiring the downstream MLP input dimension to match the expected size when GLO is active versus inactive [S2, unofficial].

## Subtopics

### [Affine Generative Latent Optimization](3497-affine-generative-latent-optimization.md)
Affine Generative Latent Optimization (Affine GLO) modulates the internal representations of a neural radiance field to capture per-image appearance variations. It sets itself apart from standard [NeRF with Per-Image Embeddings](2484-nerf-with-per-image-embeddings.md) by learning a parametric mapping (an MLP) from a latent code to the affine parameters, rather than optimizing the embedding vectors directly, which results in faster training than the GLO baseline.

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Adds $O(N \cdot D)$ memory, where $N$ is the number of training images (`num_glo_embeddings`) and $D$ is the embedding dimension (`num_glo_features`) [S2, unofficial].
*   **Time:** Not given in the sources.

**Measured Performance:**
*   On the Tanks and Temples dataset with color-corrected metrics, the GLO model achieves PSNR scores of 23.95 (bicycle), 21.60 (flowers), 25.09 (Outdoor garden), 25.98 (stump), 21.99 (treehill), 28.24 (room), 28.40 (counter), 30.81 (Indoor kitchen), and 30.27 (bonsai) [S1].

**Strengths and Limitations:**
*   **Strengths:** Neutralizes photometric variation during training, yielding consistent global brightness and color across views [S1].
*   **Limitations:** Requires test-time embedding zeroing for average views, and may underperform standard metrics on datasets with inconsistent lighting because it does not attempt to explain away photometric variation [S1].

**When to Use:**
*   Input images exhibit significant per-camera photometric variations (lighting, white balance) [S1].
*   The goal is consistent, averaged view synthesis rather than reproducing specific camera lighting [S1].

**When Not to Use:**
*   Lighting is consistent across all views [G].
*   The goal is to preserve specific per-camera lighting conditions [G].

## Background
The method was introduced in Mip-NeRF 360 to address photometric variation in unbounded scenes [S1]. It is implemented in the `multinerf` repository by Google Research [S2, unofficial]. The approach is distinct from Stable View Synthesis (SVS), which modifies scene brightness to explain camera variation, whereas GLO learns a per-image embedding to neutralize such variation [S1].

## Sources
[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)

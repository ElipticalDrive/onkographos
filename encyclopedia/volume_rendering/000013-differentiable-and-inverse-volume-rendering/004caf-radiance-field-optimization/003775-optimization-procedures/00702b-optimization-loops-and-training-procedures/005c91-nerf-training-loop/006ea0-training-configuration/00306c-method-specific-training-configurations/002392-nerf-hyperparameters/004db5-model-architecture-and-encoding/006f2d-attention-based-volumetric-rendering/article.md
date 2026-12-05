# Attention-Based Volumetric Rendering

Also called: AB Transformer, ABLE-NeRF, Attention-Based Rendering With Learnable Embeddings for Neural Radiance Field, Attention-based Neural Radiance Fields

## Overview
Attention-Based Volumetric Rendering (ABLE-NeRF) replaces the physics-based volumetric rendering (VR) equation with a self-attention mechanism to handle view-dependent effects, glossy surfaces, and translucent objects [S1]. It differs from standard NeRF variants like Ref-NeRF, which rely on normal prediction and regularization to exclude back-facing points, by using a transformer to model the rendering process directly without assuming precise physical meanings for interior points [S1]. Unlike other transformer-based methods (e.g., IBRNet, NeRF-in-detail) that use transformers for feature aggregation or point proposal before using VR, ABLE-NeRF applies transformers to model the volumetric accumulation itself [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the view direction [S1].
*   **Output:** Predicted RGB color $\mathbf{y}$ for the ray [S1].

**Data Structures:**
1.  **Volume Embeddings ($v_i$):** A sequence of vectors representing sampled conic frustums along the ray, where each $v_i \in \mathbb{R}^D$ [S1].
2.  **Ray Token ($R$):** A learnable vector $R \in \mathbb{R}^D$, prepended to the sequence of volume embeddings [S1].
3.  **Learnable Embeddings (LE):** A set of static memory tokens $LE = \{l_1, \dots, l_K\}$, where $l_k \in \mathbb{R}^D$, used to store scene lighting information [S1][S2, unofficial].
4.  **View Token ($V$):** A vector derived from the camera pose, used to decode view-dependent effects from LE [S2, unofficial].

**Parameters:**
*   $N$: Number of conic frustum volumes sampled along the ray. Typical value: 96 per network (coarse/fine) [S1].
*   $L$: Number of transformer layers. Typical values: 2 for coarse network, 6 for fine network [S1].
*   $D$: Latent dimension size of volume embeddings, ray token, and LE. Typical value: 192 [S1].
*   $K$: Number of Learnable Embeddings. Typical value: 32 (or 16 for simpler scenes like Shiny Blender) [S1].

**Steps:**

1.  **Ray Casting and Sampling:**
    Cast a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ into the scene [S1]. Sample $N$ conic frustum volumes along the ray between near and far boundaries [S1]. Encode each volume using Integrated Positional Encoding (IPE) from mip-NeRF [S1][S2, unofficial].

2.  **Volume Embedding:**
    Pass each conic volume through a Volume Embedding block consisting of four MLP layers (each with 192 hidden units and ReLU activations) to generate a volume embedding $v_i$ [S1]. The index $i$ denotes the position of the volume along the ray starting from the camera ($i=1$ is closest) [S1].

3.  **Sequence Construction:**
    Prepend a Ray Token $R$ to the sequence of volume embeddings to form the input sequence $Z_0$ for the first transformer layer:
    $$ Z_0 = \{R, v_1, v_2, \dots, v_N\} $$
    [S1]

4.  **Attention-Based Rendering (AB) Transformer:**
    Process the sequence $Z_0$ through $L$ layers of self-attention [S1].
    *   **Masked Self-Attention:** For volume embeddings $v_i$, apply a causal mask [S1]. $v_i$ can only attend to itself, the Ray Token $R$, and other volume embeddings $v_j$ where $j < i$ (lying in front of it) [S1]. This mimics the front-to-back accumulation of VR [S1].
    *   **Implementation:** Set scaled-dot product attention scores to $-\infty$ for illegal connections (rear points) before the softmax operation [S1].
    *   **Ray Token Attention:** Do not apply masking to the Ray Token $R$, allowing it to attend to all volume embeddings [S1].
    
    The update equations for layer $l$ are:
    $$ v_i^l = \text{Att}(Z^{l-1} \setminus \{v_{i+1}^{l-1}, \dots, v_N^{l-1}\}) $$
    $$ R^l = \text{Att}(Z^{l-1}) $$
    where $\text{Att}(\cdot)$ denotes the self-attention operation [S1].

5.  **Learnable Embeddings (LE) Transformer:**
    After the AB Transformer, incorporate Learnable Embeddings to capture view-dependent effects and indirect lighting [S2, unofficial].
    *   **Cross-Attention:** Use cross-attention where the LE tokens attend to the embedded volumes (specifically the final ray token or volume embeddings from the AB stage) to memorize scene information [S1][S2, unofficial].
    *   **View Token:** Create a View Token $V$ by linearly mapping the camera pose encoded with 16-band Fourier features to the LE dimension $D$ [S2, unofficial].
    *   **Decoding:** The View Token $V$ queries the LE to decode view-dependent lighting information [S1][S2, unofficial].

6.  **Color Prediction:**
    Attach a single MLP classification head to the final Ray Token $R_L$ (output of the last AB Transformer layer) to predict the ray color [S1]:
    $$ y = \text{MLP}(R_L) $$
    [S1]
    The outputs from the AB Transformer (direct lighting) and LE Transformer (view-dependent lighting) are combined, and a fixed mapping function is applied to convert the result to sRGB for the final output [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V)

class AttentionBasedVolumetricRendering:
    def __init__(self, N=96, D=192, L_coarse=2, L_fine=6, K=32):
        self.N = N
        self.D = D
        self.L_coarse = L_coarse
        self.L_fine = L_fine
        self.K = K
        
        # Volume Embedding Block: 4 MLP layers, D hidden units, ReLU
        self.volume_embedder = nn.Sequential(
            nn.Linear(D, D), nn.ReLU(),
            nn.Linear(D, D), nn.ReLU(),
            nn.Linear(D, D), nn.ReLU(),
            nn.Linear(D, D)
        )
        
        # Ray Token R
        self.R = nn.Parameter(torch.randn(1, D))
        
        # Learnable Embeddings LE
        self.LE = nn.Parameter(torch.randn(K, D))
        
        # View Token Projection (Camera pose -> D dim)
        # Camera pose is encoded with 16-band Fourier features first
        self.view_proj = nn.Linear(2 * 3 * 16, D)
        
        # MLP for final color prediction
        self.color_head = nn.Sequential(
            nn.Linear(D * 2, D), nn.ReLU(),
            nn.Linear(D, 3) # Output RGB
        )
        
    def get_fourier_features(self, pose, num_bands=16):
        """Encode camera pose with 16-band Fourier features."""
        pose = pose.unsqueeze(0) if pose.dim() == 1 else pose
        freq_bands = torch.linspace(1, num_bands, num_bands, device=pose.device)
        scaled_inputs = pose.unsqueeze(-1) * freq_bands * torch.pi
        features = torch.cat([torch.sin(scaled_inputs), torch.cos(scaled_inputs)], dim=-1)
        return features.view(features.size(0), -1)
    
    def create_attention_mask(self, N):
        """Create causal mask for [R, v_1, ..., v_N]. R attends to all, v_i attends to 0..i."""
        mask = torch.zeros(N + 1, N + 1, dtype=torch.bool)
        mask[0, :] = True  # R attends to all
        for i in range(1, N + 1):
            mask[i, :i] = True  # v_i attends to R and preceding volumes
        return mask
    
    def forward(self, ray_samples, camera_pose):
        """
        ray_samples: Tensor of shape (N, D) representing conic frustums
        camera_pose: Tensor of shape (3,) representing camera origin/direction
        """
        # 1. Volume Embedding
        v = self.volume_embedder(ray_samples)  # (N, D)
        
        # 2. Sequence Construction
        R = self.R.expand(v.size(0), -1)  # (N, D)
        Z = torch.cat([R, v], dim=0)  # (N+1, D)
        
        # 3. AB Transformer
        mask = self.create_attention_mask(self.N)
        current_Z = Z
        for _ in range(self.L_coarse):
            current_Z = scaled_dot_product_attention(current_Z, current_Z, current_Z, mask)
            
        R_final = current_Z[0]  # (D,)
        
        # 4. LE Transformer
        # Cross-attention: LE attends to R_final
        LE_Q = self.LE  # (K, D)
        R_KV = R_final.unsqueeze(0).expand(self.K, -1)  # (K, D)
        LE_attended = scaled_dot_product_attention(LE_Q, R_KV, R_KV)  # (K, D)
        
        # View Token generation
        pose_features = self.get_fourier_features(camera_pose)
        V_token = self.view_proj(pose_features)  # (D,)
        
        # View token queries LE
        V_Q = V_token.unsqueeze(0)  # (1, D)
        LE_KV = LE_attended  # (K, D)
        view_output = scaled_dot_product_attention(V_Q, LE_KV, LE_KV)  # (1, D)
        
        # 5. Color Prediction
        # Combine AB output (direct lighting) and LE output (view-dependent lighting)
        combined = torch.cat([R_final, view_output.squeeze(0)], dim=-1)
        color = self.color_head(combined)
        return color
```

## Subtopics

### [Slot-guided Feature Lifting](21730-slot-guided-feature-lifting.md)
Slot-guided Feature Lifting is a method for learning object-centric radiance fields that encodes scene representations from source views using Slot-Attention, lifts 2D features to 3D to capture fine-grained details, and uses a point-slot mapping to decode 3D representations for rendering color and segmentation masks. It differs from sibling methods like uORF, uOCF, and sVORF by computing only a single radiance field rather than $K$ fields (one per slot), which significantly reduces training time and memory overhead.

### GRF
GRF uses a similar framework to PixelNeRF with an additional attention module that reasons about the visibility of the 3D point in the different sampled input images [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** High computational cost due to repeated Attention calculations for both the AB Transformer and LE Transformer for each ray [S2, unofficial].
*   **Memory Complexity:** Requires storing Learnable Embeddings (LE) for the entire scene, which are shared across coarse and fine networks [S1].
*   **Measured Performance:** On A100 GPU (x8 for training, x1 for rendering), training time is approximately 25 hours per scene [S2, unofficial]. Rendering time is approximately 59 seconds per image [S2, unofficial]. PSNR results on Blender dataset: 'mic' 36.84, 'drums' 26.87, 'materials' 35.46 [S2, unofficial].
*   **Strengths:** Significantly reduces 'blurry' glossy surfaces and produces realistic translucent surfaces compared to prior art [S1]. Surpasses Ref-NeRF in PSNR, SSIM, and LPIPS on the Blender dataset [S1].
*   **Limitations:** Long training times due to the complexity of the attention mechanisms [S2, unofficial].
*   **When to use:** When rendering glossy and translucent objects with complex view-dependent effects is critical [S1].
*   **When not to use:** When training time is a major constraint or when dealing with simple scenes without significant specular/translucent effects [S2, unofficial].

## Background
Attention-Based Volumetric Rendering, specifically implemented as ABLE-NeRF, was introduced by Zhe Jun Tang, Tat-Jen Cham, and Haiyu Zhao in the paper 'ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field' (arXiv:2303.13817v1, March 2023) [S1]. The method was developed to address the limitations of standard NeRF in rendering glossy and transparent surfaces, which often appear murky due to the physics-based volumetric rendering equation's inability to handle view-dependent effects adequately [S1]. It draws inspiration from modern game engines' use of Light Probes for caching indirect lighting [S1].

## Sources
[S1] ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field, https://doi.org/10.1109/cvpr52729.2023.01589, fetched 2026-10-26
[S2] CVPR2023で登場したNeRF論文を紹介, https://engineers.ntt.com/entry/2023/09/14/102624, fetched 2026-10-30 (unofficial)
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)

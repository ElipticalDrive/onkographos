# Attention-Based Volumetric Rendering

Also called: AB Transformer, ABLE-NeRF, Attention-Based Rendering With Learnable Embeddings for Neural Radiance Field, Attention-based Neural Radiance Fields

## Overview
Attention-Based Volumetric Rendering replaces the physics-based volumetric rendering (VR) equation with a self-attention mechanism to handle view-dependent effects, glossy surfaces, and translucent objects [S1]. It differs from standard NeRF by using Transformer attention to determine point importance along a ray rather than fixed density-weighted alpha compositing, and from Ref-NeRF by avoiding explicit normal prediction [S1]. It builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by integrating a hierarchical positional encoding and dual-branch MLP structure, but substitutes the final rendering step with an attention-based framework [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera ray $r(t) = o + td$ (origin $o$, direction $d$), camera pose.
*   **Output:** RGB color $\mathbf{y}$ for the ray.

**Data Structures:**
1.  **Volume Embedding ($v_i$):** A vector of dimension $D$ representing the $i$-th conic frustum along the ray [S1].
2.  **Ray Token ($R$):** A learnable vector of dimension $D$, acting as a class token [S1].
3.  **Learnable Embeddings (LE):** A set of $K$ static memory tokens of dimension $D$, storing scene lighting information [S1].
4.  **View Token ($V$):** A vector of dimension $D$, derived from the camera pose [S2, unofficial].

**Parameters:**
*   $N$: Number of conic frustum volumes sampled per network. Typical value: 96 (192 total across coarse and fine networks) [S1].
*   $L$: Number of transformer layers. Typical value: 2 for coarse network, 6 for fine network [S1].
*   $D$: Latent dimension size. Typical value: 192 [S1].
*   $K$: Number of Learnable Embeddings. Typical value: 32 (standard Blender), 16 (Shiny Blender) [S1].
*   Camera pose encoding: 16-band Fourier features [S2, unofficial].

**Steps:**

1.  **Ray Sampling:** Cast a camera ray $r(t) = o + td$ into the scene [S1]. Sample $N$ conic frustum volumes along the ray using Integrated Positional Encoding (IPE) from mip-NeRF [S1].
2.  **Volume Embedding:** Pass each conic volume $i$ through a volume embedding block consisting of four MLP layers (each with $D$ hidden units and ReLU activation) to generate a volume embedding $v_i$ [S1]. The index $i$ denotes the position along the ray starting from the camera [S1].
3.  **Sequence Construction:** Prepend a Ray token $R$ to the sequence of volume embeddings to form the input sequence $Z_0$ for the first transformer layer [S1]:
    $$ Z_0 = \{R, v_1, v_2, \dots, v_N\} $$
4.  **Attention-Based Rendering (AB) Transformer:** Apply masked self-attention for $L$ layers [S1].
    *   **Masking Constraint:** A volume embedding $v_i$ can only attend to itself, the Ray token $R$, and other volume embeddings lying in front of it (indices $< i$) [S1]. Conic volumes behind $v_i$ are excluded.
    *   **Implementation:** Set scaled-dot product attention scores to $-\infty$ in the input of softmax for illegal connections (rear points), similar to decoder settings in Transformers [S1].
    *   **Ray Token:** No masking is applied to the Ray token $R$, allowing it to attend to all volume embeddings [S1].
    *   **Update Equations:** For layer $l > 0$:
        $$ v_i^l = \text{Att}(Z^{l-1} \setminus \{v^{l-1}_{i+1}, \dots, v^{l-1}_N\}) $$
        $$ R^l = \text{Att}(Z^{l-1}) $$
        where $\text{Att}(\cdot)$ denotes the self-attention operation [S1].
5.  **Learnable Embeddings (LE) Transformer:**
    *   **View Token Generation:** Encode the camera pose with 16-band Fourier features and map it linearly to dimension $D$ to create the View token $V$ [S2, unofficial].
    *   **Cross-Attention:** Append the $K$ Learnable Embeddings and the View token $V$ to the sequence. LE queries the volume embeddings (output from AB Transformer) via cross-attention to memorize static scene information [S1]. The View token queries the LE to decode view-dependent effects [S1].
    *   **Separation:** The output is separated into direct lighting (from AB Transformer) and view-dependent lighting (from LE Transformer) [S2, unofficial].
6.  **Color Prediction:** Attach a single MLP classification head to the final Ray token $R_L$ from the last transformer layer to predict the ray color [S1]:
    $$ y = \text{MLP}(R_L) $$
7.  **Output Mapping:** Apply a fixed mapping function to convert the output to sRGB [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def softmax(x):
    m = max(x)
    e = [math.exp(xi - m) for xi in x]
    s = sum(e)
    return [ei / s for ei in e]

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def matmul(A, B):
    return [[dot(row, col) for col in zip(*B)] for row in A]

def layer_norm(x):
    mu = sum(x) / len(x)
    var = sum((xi - mu)**2 for xi in x) / len(x)
    return [(xi - mu) / math.sqrt(var + 1e-5) for xi in x]

def relu(x):
    return [max(0.0, xi) for xi in x]

class AttentionBasedVolumetricRendering:
    def __init__(self, N=96, D=192, L_coarse=2, L_fine=6, K=32):
        self.N = N
        self.D = D
        self.K = K
        # Volume Embedding Block: 4 MLP layers, D hidden units, ReLU
        self.volume_embedder_weights = [
            [[0.0] * D for _ in range(D)],
            [[0.0] * D for _ in range(D)],
            [[0.0] * D for _ in range(D)],
            [[0.0] * D for _ in range(D)]
        ]
        # Ray Token
        self.R = [0.0] * D
        # AB Transformer Layers (Coarse and Fine)
        self.ab_coarse = [TransformerLayer(D, causal=True) for _ in range(L_coarse)]
        self.ab_fine = [TransformerLayer(D, causal=True) for _ in range(L_fine)]
        # Learnable Embeddings (LE)
        self.LE = [[0.0] * D for _ in range(K)]
        # View Token Projection
        self.view_proj_weight = [[0.0] * D for _ in range(64)]
        # Final MLP Head
        self.head_weights = [
            [[0.0] * D for _ in range(D)],
            [[0.0] * 3 for _ in range(D)]
        ]

    def forward(self, ray_origins, ray_directions, camera_poses):
        # 1. Sample N conic frustums along the ray
        positions, extents = sample_conic_frustums(ray_origins, ray_directions, self.N)
        # 2. Encode with IPE
        volume_inputs = integrated_positional_encoding(positions, extents)
        # 3. Generate Volume Embeddings
        v = volume_inputs
        for W in self.volume_embedder_weights:
            v = matmul(v, W)
            v = relu(v)

        # 4. Construct Sequence Z0 = {R, v1, ..., vN}
        Z = [self.R] + v

        # 5. AB Transformer (Coarse)
        for layer in self.ab_coarse:
            Z = layer(Z)

        # 6. AB Transformer (Fine)
        for layer in self.ab_fine:
            Z = layer(Z)

        # Extract final Ray Token R_L
        R_L = Z[0]

        # 7. LE Transformer
        # Generate View Token from Camera Pose
        view_token_raw = fourier_encode_camera_pose(camera_poses, bands=16)
        V = matmul([view_token_raw], self.view_proj_weight)[0]

        # Cross-Attention: LE queries volume embeddings (v)
        # V queries LE
        # [G] Simplified cross-attention implementation
        le_attended = [softmax([dot(q, k) for k in v]) for q in self.LE]
        v_attended = softmax([dot(V, le) for le in le_attended])

        # 8. Decode Color
        final_input = R_L + V
        color = matmul([final_input], self.head_weights[0])[0]
        color = relu(color)
        color = matmul([color], self.head_weights[1])[0]
        return color

class TransformerLayer:
    def __init__(self, dim, causal=False):
        self.dim = dim
        self.causal = causal
        self.attn_weight = [[0.0] * dim for _ in range(dim)]
        self.ff_weight1 = [[0.0] * (dim * 3) for _ in range(dim)]
        self.ff_weight2 = [[0.0] * dim for _ in range(dim * 3)]

    def forward(self, Z):
        # Self-Attention with causal mask
        N = len(Z)
        attn_scores = []
        for i in range(N):
            row_scores = []
            for j in range(N):
                score = dot(Z[i], Z[j])
                if self.causal and j > i:
                    score = float('-inf')
                row_scores.append(score)
            attn_scores.append(softmax(row_scores))

        # Update Z
        Z_new = []
        for i in range(N):
            new_z = [0.0] * self.dim
            for j in range(N):
                for k in range(self.dim):
                    new_z[k] += attn_scores[i][j] * Z[j][k]
            Z_new.append(new_z)

        # FFN
        Z_ffn = [matmul([z], self.ff_weight1)[0] for z in Z_new]
        Z_ffn = [relu(z) for z in Z_ffn]
        Z_ffn = [matmul([z], self.ff_weight2)[0] for z in Z_ffn]

        # Residual + LayerNorm
        Z_out = [layer_norm([Z_new[i][k] + Z_ffn[i][k] for k in range(self.dim)]) for i in range(N)]
        return Z_out

def sample_conic_frustums(ray_origins, ray_directions, N):
    # [G] Standard mip-NeRF conic frustum sampling logic
    pass

def integrated_positional_encoding(positions, extents):
    # [G] Standard mip-NeRF IPE logic
    pass

def fourier_encode_camera_pose(camera_poses, bands=16):
    # [G] Standard 16-band Fourier feature encoding for camera pose
    pass
```

**Pitfalls:**
*   Without masking, the ray is treated as bi-directional, causing the network difficulty in predicting correct surface appearance [S1].
*   High computational cost due to repeated Attention calculations for AB and LE Transformers, leading to long training times [S2, unofficial].

## Subtopics

### [Slot-guided Feature Lifting](21730-slot-guided-feature-lifting.md)
Slot-guided Feature Lifting is a method for learning object-centric radiance fields that encodes scene representations from source views using Slot-Attention, lifts 2D features to 3D to capture fine-grained details, and uses a point-slot mapping to decode 3D representations for rendering color and segmentation masks. It differs from sibling methods like uORF, uOCF, and sVORF by computing only a single radiance field rather than $K$ fields (one per slot), which significantly reduces training time and memory overhead.

### GRF
GRF uses a similar framework to PixelNeRF with an additional attention module that reasons about the visibility of the 3D point in the different sampled input images [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** High computational cost due to repeated Attention calculations for AB and LE Transformers, leading to long training times [S2, unofficial].
*   **Memory Complexity:** Requires storing volume embeddings for all sampled points along the ray and Learnable Embeddings for the scene [S1].
*   **Measured Performance:** On A100 GPU x8 (rendering on A100 x1): 'mic' train 25h, render 59s, PSNR 36.84; 'drums' train 25h, render 59s, PSNR 26.87; 'materials' train 25h, render 59s, PSNR 35.46 [S2, unofficial].
*   **Strengths:** Significantly reduces 'blurry' glossy surfaces and produces realistic translucent surfaces compared to Ref-NeRF and standard NeRF [S1]. Achieves SOTA results on the Blender dataset [S1].
*   **Limitations:** Long training times due to attention calculations [S2, unofficial]. Does not assume precise physical meanings or rely on normal prediction, which may limit physical interpretability [S1].
*   **When to use:** When rendering glossy and translucent objects with complex view-dependent effects is critical [S1].
*   **When not to use:** When training time is a major constraint or when physical interpretability of density/normal is required [S1].

## Background
Attention-Based Volumetric Rendering was introduced by Zhe Jun Tang, Tat-Jen Cham, and Haiyu Zhao in the paper 'ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field' (arXiv:2303.13817v1, March 2023) [S1]. It addresses the deficiency of standard NeRF in rendering glossy and transparent surfaces by replacing the physics-based VR equation with a self-attention mechanism [S1]. It draws inspiration from modern game engines' use of Light Probes to store local lighting, incorporating Learnable Embeddings to capture view-dependent effects [S1].

## Sources
[S1] ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field, https://doi.org/10.1109/cvpr52729.2023.01589, fetched 2026-10-26
[S2] CVPR2023で登場したNeRF論文を紹介, https://engineers.ntt.com/entry/2023/09/14/102624, fetched 2026-10-30 (unofficial)
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)

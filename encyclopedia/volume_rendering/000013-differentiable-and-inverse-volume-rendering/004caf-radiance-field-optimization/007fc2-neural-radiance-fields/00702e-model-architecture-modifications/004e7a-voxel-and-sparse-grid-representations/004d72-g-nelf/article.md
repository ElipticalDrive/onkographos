# G-NeLF

Also called: Grid-based Neural Light Field, Memory- and Data-Efficient Hybrid Neural Light Field

## Overview
G-NeLF is a grid-based Neural Light Field (NeLF) method for novel view synthesis that predicts ray color directly without point-wise volume density modeling [S1, unofficial]. It represents a ray as a sequence of spatial-aware features extracted from a hash-based multi-resolution tri-plane, which are decoded by an LSTM network to predict color [S1, unofficial]. Unlike standard NeRF methods that model density and color per point, G-NeLF bypasses volume rendering integration, relying on the sequential nature of ray propagation to infer color [S1, unofficial]. It distinguishes itself from sibling methods like R2L by using a spatial-aware feature sequence rather than direct concatenation of frequency-encoded coordinates, and from MLP-based decoders by leveraging temporal order information via recurrence [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), a set of training images with known poses [S1, unofficial].
*   **Outputs:** Predicted RGB color $(r, g, b)$ for each pixel's ray [S1, unofficial].

**Data Structures:**
1.  **Hash Table:** Maps integer coordinate pairs $(\lfloor x/s_i \rfloor, \lfloor y/s_i \rfloor)$ to feature vectors [S1, unofficial].
    *   Size $T$: $2^{14}$ for small/medium models, $2^{16}$ for large models [S1, unofficial].
    *   Mapping function: $\text{Index} = (x^a \oplus y^b) \mod T$, where $\oplus$ is bitwise XOR, $a=1$, $b=654435761$ [S1, unofficial].
2.  **Tri-Plane:** Three orthogonal feature planes $\{\pi_{xy}, \pi_{xz}, \pi_{yz}\}$ [S1, unofficial].
    *   Each plane has $N$ resolution levels [S1, unofficial].
    *   Small/Medium: $N=8$, resolutions from 16 to 1024 [S1, unofficial].
    *   Large: $N=16$, resolutions from 16 to 2048 [S1, unofficial].
3.  **Point Feature Vector $\mathbf{F}$:**
    *   For each resolution level $i \in \{1, \dots, N\}$ and each plane $\pi$, a feature vector of dimension 2 is retrieved [S1, unofficial].
    *   Total size: $3 \times N \times 2$ [S1, unofficial].

**Algorithm:**
1.  **Ray Emission:** For each pixel in the target image, emit a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ based on the camera model [S1, unofficial].
2.  **Bounding Box:** Determine the intersection of the ray with the scene's bounding box [S1, unofficial].
3.  **Sampling:** Sequentially sample $K$ points $\{\mathbf{x}_1, \dots, \mathbf{x}_K\}$ along the ray within the bounding box [S1, unofficial].
    *   $K=256$ for 360° scenes.
    *   $K=128$ for forward-facing scenes (using NDC coordinates) [S1, unofficial].
4.  **Feature Extraction (for each point $\mathbf{x}_k$):**
    *   Project $\mathbf{x}_k$ onto the three orthogonal planes $\pi \in \{\pi_{xy}, \pi_{xz}, \pi_{yz}\}$ to obtain 2D coordinates $\mathbf{x}_\pi$ [S1, unofficial].
    *   For each resolution level $i$ from $1$ to $N$:
        *   Let $s_i$ be the grid size for resolution $i$ [S1, unofficial].
        *   Compute integer grid indices for the four corners of the cell containing $\mathbf{x}_\pi$:
          $$
          \begin{aligned}
          \text{top-left} &= (\lfloor x_\pi[0] / s_i \rfloor, \lfloor x_\pi[1] / s_i \rfloor) \\
          \text{top-right} &= (\lfloor x_\pi[0] / s_i \rfloor, \lfloor x_\pi[1] / s_i \rfloor + 1) \\
          \text{bottom-left} &= (\lfloor x_\pi[0] / s_i \rfloor + 1, \lfloor x_\pi[1] / s_i \rfloor) \\
          \text{bottom-right} &= (\lfloor x_\pi[0] / s_i \rfloor + 1, \lfloor x_\pi[1] / s_i \rfloor + 1)
          \end{aligned}
          $$
        *   Retrieve feature vectors from the hash table for the four corner vertices of the grid cell, then compute their weighted sum (trilinear interpolation) [S1, unofficial].
    *   Concatenate the feature vectors from all $N$ resolutions for plane $\pi$ to form $\mathbf{F}_\pi$ [S1, unofficial].
    *   Concatenate $\mathbf{F}_{xy}, \mathbf{F}_{xz}, \mathbf{F}_{yz}$ to form the point feature vector $\mathbf{F}_k$ [S1, unofficial].
5.  **Sequence Assembly:** Assemble the feature vectors of all $K$ points into a ray feature sequence $\{\mathbf{F}_1, \dots, \mathbf{F}_K\}$ [S1, unofficial].
6.  **Direction Encoding:** Encode the ray's 3D normalized direction vector $\mathbf{d}$ using Spherical Harmonics [S1, unofficial].
7.  **LSTM Decoding:**
    *   Initialize hidden state $\mathbf{H}_0$ and cell state $\mathbf{C}_0$ to zero [G].
    *   For $i = 1$ to $K$:
      $$
      \mathbf{H}_i, \mathbf{C}_i = \text{LSTM}(\text{Concat}(\mathbf{F}_i, \mathbf{d}), \mathbf{H}_{i-1}, \mathbf{C}_{i-1})
      $$
      where $\text{LSTM}(\cdot)$ is the LSTM cell operation [S1, unofficial].
8.  **Color Prediction:**
  $$
  (r, g, b) = \text{MLP}(\mathbf{H}_K)
  $$
  where $\text{MLP}(\cdot)$ is a lightweight MLP network [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def get_hash_index(x, y, T, a=1, b=654435761):
    """Calculate hash index for a 2D coordinate."""
    return (x**a ^ y**b) % T

def get_point_features(x_3d, tri_plane, resolutions, hash_tables):
    """Extract feature vector for a 3D point from the tri-plane."""
    F_all = []
    for plane in tri_plane:
        F_plane = []
        if plane == 'xy':
            x_2d, y_2d = x_3d[0], x_3d[1]
        elif plane == 'xz':
            x_2d, y_2d = x_3d[0], x_3d[2]
        elif plane == 'yz':
            x_2d, y_2d = x_3d[1], x_3d[2]
            
        for i, s in enumerate(resolutions):
            h_table = hash_tables[plane][i]
            gx = int(x_2d // s)
            gy = int(y_2d // s)
            fx = (x_2d - gx * s) / s
            fy = (y_2d - gy * s) / s
            
            w_tl = (1 - fx) * (1 - fy)
            w_tr = fx * (1 - fy)
            w_bl = (1 - fx) * fy
            w_br = fx * fy
            
            idx_tl = get_hash_index(gx, gy, len(h_table))
            idx_tr = get_hash_index(gx, gy + 1, len(h_table))
            idx_bl = get_hash_index(gx + 1, gy, len(h_table))
            idx_br = get_hash_index(gx + 1, gy + 1, len(h_table))
            
            f_tl = h_table[idx_tl]
            f_tr = h_table[idx_tr]
            f_bl = h_table[idx_bl]
            f_br = h_table[idx_br]
            
            f_interp = [
                w_tl * f_tl[0] + w_tr * f_tr[0] + w_bl * f_bl[0] + w_br * f_br[0],
                w_tl * f_tl[1] + w_tr * f_tr[1] + w_bl * f_bl[1] + w_br * f_br[1]
            ]
            F_plane.append(f_interp)
            
        F_plane_flat = []
        for f in F_plane:
            F_plane_flat.extend(f)
        F_all.extend(F_plane_flat)
    return F_all

def spherical_harmonics_encode(direction, degree=4):
    """Encode 3D direction vector using Spherical Harmonics [G]."""
    x, y, z = direction
    return [
        0.282095,
        -0.488603 * y, 0.488603 * z, -0.488603 * x,
        1.092548 * x * y, -1.092548 * y * z, 0.315392 * (3 * z**2 - 1),
        -1.092548 * x * z, 0.546274 * (x**2 - y**2),
        0.546274 * x * y * z, -0.546274 * y * (x**2 - y**2),
        -0.590044 * x * (3 * y**2 - x**2), 0.590044 * y * (3 * x**2 - y**2),
        -0.590044 * z * (x**2 - y**2), 0.590044 * x * y * z,
        0.282095 * (5 * z**2 - 1)
    ]

def lstm_step(input_vec, h_prev, c_prev, W, U, b):
    """Standard LSTM forward pass [G].
    W: list of 4 matrices [W_i, W_f, W_c, W_o], each shape (hidden_size, input_size)
    U: list of 4 matrices [U_i, U_f, U_c, U_o], each shape (hidden_size, hidden_size)
    b: list of 4 bias vectors
    """
    h_size = len(h_prev)
    i_gate = [1.0 / (1.0 + math.exp(-sum(W[0][j][k]*input_vec[k] for k in range(len(input_vec))) + sum(U[0][j][k]*h_prev[k] for k in range(h_size)) + b[0][j])) for j in range(h_size)]
    f_gate = [1.0 / (1.0 + math.exp(-sum(W[1][j][k]*input_vec[k] for k in range(len(input_vec))) + sum(U[1][j][k]*h_prev[k] for k in range(h_size)) + b[1][j])) for j in range(h_size)]
    c_tilde = [math.tanh(sum(W[2][j][k]*input_vec[k] for k in range(len(input_vec))) + sum(U[2][j][k]*h_prev[k] for k in range(h_size)) + b[2][j])) for j in range(h_size)]
    o_gate = [1.0 / (1.0 + math.exp(-sum(W[3][j][k]*input_vec[k] for k in range(len(input_vec))) + sum(U[3][j][k]*h_prev[k] for k in range(h_size)) + b[3][j])) for j in range(h_size)]
    c_new = [f_gate[j]*c_prev[j] + i_gate[j]*c_tilde[j] for j in range(h_size)]
    h_new = [o_gate[j]*math.tanh(c_new[j]) for j in range(h_size)]
    return h_new, c_new

def mlp_predict(h, W1, b1, W2, b2):
    """2-layer MLP forward pass [G]."""
    x = [math.tanh(sum(W1[j][k]*h[k] for k in range(len(h))) + b1[j]) for j in range(len(W1))]
    out = [sum(W2[j][k]*x[k] for k in range(len(x))) + b2[j] for j in range(len(W2))]
    return out

def gnerf_render(ray_origin, ray_direction, tri_plane, resolutions, hash_tables, lstm_weights, mlp_weights):
    """Render a single ray using G-NeLF."""
    K = 256
    points = [ray_origin + (k / (K - 1)) * ray_direction for k in range(K)]
    feature_sequence = [get_point_features(p, tri_plane, resolutions, hash_tables) for p in points]
    d_encoded = spherical_harmonics_encode(ray_direction)
    h = [0.0] * 128
    c = [0.0] * 128
    for F_k in feature_sequence:
        input_vec = F_k + d_encoded
        h, c = lstm_step(input_vec, h, c, lstm_weights['W'], lstm_weights['U'], lstm_weights['b'])
    color = mlp_predict(h, mlp_weights['W1'], mlp_weights['b1'], mlp_weights['W2'], mlp_weights['b2'])
    return color
```

**Parameters:**
*   **Hash Table Size ($T$):** $2^{14}$ (small/medium), $2^{16}$ (large) [S1, unofficial].
*   **Resolutions:** 8 levels (16 to 1024) for small/medium; 16 levels (16 to 2048) for large [S1, unofficial].
*   **Feature Dimension per Level:** 2 [S1, unofficial].
*   **LSTM Hidden Size:** 32 (small), 128 (medium), 128 (large, 3 layers) [S1, unofficial].
*   **Sequence Length ($K$):** 256 (360°), 128 (forward-facing) [S1, unofficial].
*   **Model Size:** 0.95 MB (small, 474,432 parameters), 1.41 MB (medium) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** At the highest resolution, approximately 100,000 spatial positions map to a single hash entry [S1, unofficial]. This is not detrimental because points far from the visible surface have low volume rendering weights and thus do not significantly influence the color features during training [S1, unofficial]. The features at high resolutions adaptively concentrate on capturing appearance features of the visible surface [S1, unofficial].
*   **Decoder Choice:** Using an MLP or Transformer for decoding is inefficient [S1, unofficial]. MLPs ignore temporal order, and Transformers are permutation-invariant, losing the sequential information of ray propagation [S1, unofficial].

## Operating characteristics
*   **Model Size:** Extremely compact. 0.95 MB for the small model, 1.41 MB for the medium configuration [S1, unofficial]. This is approximately one-tenth the parameters of Instant-NGP (64.1 MB) and TensoRF (71.8 MB) [S1, unofficial].
*   **Training Data:** Requires only 100 or fewer original views [S1, unofficial]. Does not require synthesizing pseudo-views [S1, unofficial].
*   **Performance:** Surpasses R2L by 0.04 dB PSNR on Realistic Synthetic 360° dataset with only 100 views and 0.95 MB model size [S1, unofficial]. Surpasses VQRF by 0.79 dB PSNR at comparable model size (1.4 MB) [S1, unofficial]. Achieves comparable rendering quality to standard NeRF methods [S1, unofficial].
*   **Hardware:** Experiments conducted on a single RTX 3090 GPU using float16 accuracy [S1, unofficial].
*   **Strengths:** Low memory footprint, fast training due to small model size and lack of pseudo-view synthesis, effective use of spatial-aware features [S1, unofficial].
*   **Limitations:** Does not model volume density explicitly, which may limit its applicability to tasks requiring volumetric analysis (e.g., relighting, occlusion reasoning) compared to NeRF-based methods [S1, unofficial].

## Background
G-NeLF was introduced in the paper "G-NeLF: Memory- and Data-Efficient Hybrid Neural Light Field for Novel View Synthesis" [S1, unofficial]. It addresses the challenges of Neural Light Field (NeLF) training, which typically requires training a NeRF model first and synthesizing over 10K views to train the NeLF, leading to high storage and computational costs [S1, unofficial]. G-NeLF overcomes these difficulties by using a spatial-aware feature sequence derived from a hash-based multi-resolution tri-plane and an LSTM decoder, allowing it to be trained directly from original views with minimal storage overhead [S1, unofficial].

## Sources
[S1] G-NeLF: Memory- and Data-Efficient Hybrid Neural Light Field for Novel View Synthesis, https://arxiv.org/abs/2409.05617v1, fetched 2026-10-27 (unofficial)

# DeepSDF Neural Network

Also called: DeepSDF Network Architecture, Neural Implicit Surface Representation, SDF Model

## Overview
DeepSDF is a neural network architecture that learns a continuous signed distance field (SDF) representation for 3D shapes by mapping a shape-specific latent code and 3D coordinates to a signed distance value [S4, unofficial][S6, unofficial]. It solves the problem of implicit surface reconstruction from sparse or unstructured data by learning a continuous implicit function parameterized as a multi-layer perceptron [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A latent code vector $z \in \mathbb{R}^{d_z}$ representing the shape, and a 3D query point $p \in \mathbb{R}^3$ [S4, unofficial].
*   **Output:** A scalar signed distance value $s \in \mathbb{R}$ [S5].

**Data Structures:**
The model is a multi-layer perceptron (MLP) [S3, unofficial]. Architectures vary by implementation:
1.  **Minimal Implementation:** Input dimension $d_z + 3$. Hidden Layer 1: Linear($d_z + 3$, 256) with ReLU activation. Output Layer: Linear(256, 1) [S4, unofficial].
2.  **Detailed Implementation:** Input preparation concatenates $z$ and $p$ along the feature dimension [S6, unofficial]. Layer sequence: Linear(515, 1024)+ReLU $\rightarrow$ Linear(1024, 1024)+ReLU $\rightarrow$ Linear(1024, 1024)+ReLU $\rightarrow$ Linear(2042, 1024)+ReLU (skip connection) $\rightarrow$ Linear(1024, 1024)+ReLU $\rightarrow$ Linear(1024, 1024)+ReLU $\rightarrow$ Linear(2042, 1024)+ReLU (skip connection) $\rightarrow$ Linear(1024, 1)+Tanh activation [S6, unofficial]. Dropout(0.2) is applied after each hidden layer except the final layer [S6, unofficial].

**Numbered Steps:**
1.  **Latent Code Expansion:** Expand the single shape-specific latent code $z$ to match the batch size $B$, resulting in $Z \in \mathbb{R}^{B \times d_z}$ [S4, unofficial].
2.  **Input Concatenation:** For each query point $p_i \in \mathbb{R}^3$, concatenate $z_i$ and $p_i$ to form the input vector $x_i = [z_i; p_i] \in \mathbb{R}^{d_z+3}$ [S4, unofficial].
3.  **Forward Pass:** Pass $x_i$ through the MLP layers. For layers $i$ where skip connections are active, concatenate the original input $x_i$ to the current hidden representation before applying the linear transformation [S6, unofficial].
4.  **Regularization:** Apply Dropout(0.2) after the output of each hidden layer, excluding the final layer [S6, unofficial].
5.  **Output Activation:** The final layer applies a Tanh activation function [S6, unofficial].
6.  **Reshape:** Reshape the output tensor to $(-1, 1)$ to return the SDF values for the batch [S6, unofficial].

**Formulas:**
*   **Surface Definition:** The surface $S$ is defined as $\{x \in \mathbb{R}^3 \mid f(x) = 0\}$, with $f(x) < 0$ for points inside and $f(x) > 0$ for points outside [S2].
*   **Input Vector:** $x = \text{concat}(z, p)$ [S4, unofficial].
*   **Skip Connection Input:** $x_{skip} = \text{concat}(h_{prev}, x)$ for specific layers [S6, unofficial].
*   **Output:** $s = \tanh(\text{Linear}_{last}(h_{last}))$ [S6, unofficial].

**Parameters:**
*   **latent_dim ($d_z$):** Dimensionality of the latent code. Default 16 [S4, unofficial], default 512 [S6, unofficial].
*   **hidden_dim:** Width of hidden layers. Default 1024 [S6, unofficial].
*   **num_hidden_layers:** Number of hidden MLP layers. Default 8 [S6, unofficial].
*   **skip_layers:** Indices of layers receiving skip connections. Default [3, 7] per notes, or [1, 3] per code implementation [S6, unofficial].
*   **lr:** Learning rate for Adam optimizer. Default 0.001 [S4, unofficial].
*   **batch_size:** Number of samples per batch. Default 128 [S4, unofficial].
*   **num_epochs:** Number of training epochs. Default 10 [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The network outputs values in $[-1, 1]$ due to Tanh; input geometry must be normalized to fit within this range, otherwise SDF values will be clipped [G].
*   **Boundary:** The latent code is category-specific. Querying with a latent code from one category on geometry from another yields undefined results [G].
*   **Degenerate Input:** If the latent code is all zeros or noise, the network outputs a default shape determined by the training distribution [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def deepsdf_forward(latent_code, points, layer_weights, layer_biases, skip_layers):
    # latent_code: list of floats, dim d_z
    # points: list of floats, dim 3
    # layer_weights: list of lists, W[i][j][k] connects j to k
    # layer_biases: list of lists, b[i][k]
    # skip_layers: set of layer indices (0-based)
    
    # 1. Concatenate latent code and 3D point
    x = latent_code + points
    h = x
    
    # 2. Iterate through layers
    for i, (W, b) in enumerate(zip(layer_weights, layer_biases)):
        # 3. Apply skip connection if active
        if i in skip_layers:
            h = h + x
        # 4. Linear transformation
        h = [sum(h[j] * W[j][k] for j in range(len(h))) + b[k] for k in range(len(W[0]))]
        # 5. Activation (ReLU for hidden, Tanh for output)
        if i < len(layer_weights) - 1:
            h = [max(0.0, val) for val in h]
        else:
            h = [math.tanh(val) for val in h]
            
    # 6. Reshape output to (-1, 1) conceptually (returns list here)
    return h
```

## Subtopics

### Vox2SDF
Vox2SDF is a neural network pipeline that encodes a 3D voxel grid into a latent vector, then decodes it with a position-conditional MLP to predict signed distance function (SDF) values at arbitrary 3D points [S1, unofficial]. It solves the problem of evaluating implicit surfaces for shapes represented by voxel grids, enabling differentiable rendering and optimization in neural implicit reconstruction pipelines [S1, unofficial].

### [DeepSDF Training Loop](4738-deepsdf-training-loop.md)
The DeepSDF Training Loop optimizes a neural network to predict signed distance function (SDF) values for 3D points, conditioned on a shape-specific latent code. It solves the problem of learning a continuous implicit surface representation for a dataset of shapes by jointly optimizing the network weights and the latent codes.

### DeepSDF Training with Image Latents
Jointly trains a ResNet-18 encoder and DeepSDF to learn an implicit surface per image from a training set [S7]. It encodes the rendering of each shape into a latent vector using ResNet-18, concatenates this latent vector with a query point, and learns the SDF for that point using DeepSDF [S7]. Query points are sampled close to the surface (400,000 points) [S7]. It is trained for 2,000 epochs per category using the ADAM optimizer [S7].

### Learnable Signed Distance Encoding
Uses a learnable sign indicator to compute interpolated signed distances for spatial query points to provide spatial distinguishability perpendicular to the surface, avoiding issues with non-watertight meshes where physical SDF sign might reverse [S8]. It differs from physically computed signed distance (Liu et al. [21]) which fails on general object meshes that are not watertight or have predefined skinning weights, causing ray-to-mesh intersection counting confusion and unexpected sign reversal [S8]. It differs from relative position encoding (PointNet [38]) which concatenates codes and relative coordinate offsets encoded by a shallow MLP (2 hidden layers, 64 hidden sizes) and uses inverse distance weighting. Learnable signed distance shows better performance (PSNR 27.254 vs 26.308 on Lego, 27.881 vs 27.270 on DTU 69) [S8].

### Independent SDF Prediction
Uses two independent SDF networks for deformable and non-deformable entities to learn semantically separable geometry in canonical space [S9]. It assigns a semantic label weight $\omega_j$ to each 3D point based on distance to the nearest 3D joint in the per-entity canonical skeleton $J_{j p0}$: $\omega_j = \exp(-\text{dist}^2 / \sigma^2)$ [S9]. It assigns background weight $\omega_{bg}$ for points far from skeletons: $\omega_{bg} = 1.0 - \text{clamp}(\sum_j \omega_j, 1.0)$ [S9]. It concatenates semantic label (dim 3), canonical point, and pose input (total dim $3+3+n_b$) and passes through the SDF prediction network [S9]. The network $F_{c \to \Omega}^j$ takes input dimension $\mathbb{R}^{3+3+n_b}$ and outputs dimension $\mathbb{R}^{1+256}$ (SDF scalar + 256-dim global feature) [S9].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Inference is $O(L \cdot H)$ per query point, where $L$ is the number of layers and $H$ is the hidden dimension [G]. Training time depends on the number of epochs and batch size [S4, unofficial].
*   **Memory:** Memory usage is dominated by the latent code storage ($O(N \cdot d_z)$ for $N$ shapes) and the MLP weights ($O(L \cdot H^2)$) [G].

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Continuous representation allows for high-quality shape representation, interpolation, and completion from partial and noisy 3D input data [S1, unofficial].
*   **Limitations:** Not given in the sources.

**When to Use:**
*   Use when a continuous, differentiable representation of 3D shapes is needed for tasks like rendering, editing, or interpolation [S1, unofficial].

**When Not to Use:**
*   Not given in the sources.

## Background
DeepSDF was introduced as a method for learning continuous signed distance fields [S1, unofficial][S2]. It builds on the idea of using neural networks to represent implicit surfaces, allowing for the learning of shape priors from large datasets of 3D models [S1, unofficial]. The method has been extended to various tasks, including single-view reconstruction [S7], texture editing [S8], and dynamic scene reconstruction [S9].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
[S3] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S4] Kulakov-Nikita/RayMarchingAI, https://github.com/Kulakov-Nikita/RayMarchingAI, fetched 2026-10-26 (unofficial)
[S5] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
[S6] TurtleJayWang/VC-SDFGen, https://github.com/TurtleJayWang/VC-SDFGen, fetched 2026-10-28 (unofficial)
[S7] Self-Supervised Dual Contouring, https://doi.org/10.1109/cvpr52733.2024.00448, fetched 2026-10-26
[S8] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26
[S9] TFS-NeRF: Template-Free NeRF for Semantic 3D Reconstruction of Dynamic Scene, https://arxiv.org/abs/2409.17459v4, fetched 2026-10-26
[S10] I 2 -SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs, https://doi.org/10.1109/cvpr52729.2023.01202, fetched 2026-11-01

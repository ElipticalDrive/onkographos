# Scene Representation Networks (SRN)

Also called: Implicit Neural Scene Representations, SRN (Scene Representation Networks), Semantic Ray Neural Networks

## Overview
Scene Representation Networks (SRN) represent a continuous 3D scene as an opaque surface implicitly defined by a multi-layer perceptron (MLP) that maps 3D world coordinates to a feature vector [S1, S5]. Unlike voxel-based methods, SRN uses a differentiable ray-marching algorithm to find the closest point of intersection with the learned implicit surface and an additional MLP to regress color, enabling end-to-end training from multiple posed 2D images without depth or shape supervision [S4, unofficial][S5]. It sets itself apart from its sibling [NeRF MLP Architecture](910-nerf-mlp-architecture.md) by modeling the scene as a single opaque surface with view-independent color (or simple view-dependent via feature mapping) rather than a volumetric density field, and from [SIREN Neural Field](1250-siren-neural-field.md) by utilizing a specific recurrent ray-marching strategy to determine surface depth [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ posed 2D images $\{I_i\}$ with known camera intrinsics and extrinsics [S5]. Optionally, a low-dimensional latent embedding vector $\mathbf{z}$ for scene instance optimization [S2, unofficial][S5].
*   **Output:** A rendered 2D image matching the input view, and a continuous 3D scene representation encoded in network weights [S5].

**Data Structures:**
1.  **SRN Network ($F_{SRN}$):** A fully connected MLP [S5].
    *   Input: 3D world coordinate $\mathbf{x} \in \mathbb{R}^3$.
    *   Output: Feature vector $\mathbf{v} \in \mathbb{R}^n$ [S5].
    *   Weights: $\mathbf{w} \in \mathbb{R}^l$ [S5].
2.  **RGB Renderer ($F_{RGB}$):** A fully connected MLP [S5].
    *   Input: Feature vector $\mathbf{v}$.
    *   Output: RGB color $\mathbf{c} \in \mathbb{R}^3$ [S5].
3.  **Hypernetwork ($H_N$):** (Optional, for multi-instance/generalization) Maps latent codes to SRN weights [S5].
    *   Input: Embedding vector $\mathbf{z}_j \in \mathbb{R}^k$ ($k < l$).
    *   Output: SRN weights $\mathbf{w}_j \in \mathbb{R}^l$ [S5].
4.  **Ray Marcher:** A recurrent neural network (RNN) or iterative module that determines step sizes along the ray [S1].

**Algorithm Steps:**

1.  **Scene Representation Definition:**
    The scene is defined by the function:
    $$ SRN: \mathbb{R}^3 \rightarrow \mathbb{R}^n, \quad \mathbf{x} \mapsto SRN(\mathbf{x}) = \mathbf{v} $$
    where $\mathbf{x}$ is a world coordinate and $\mathbf{v}$ is the feature representation of local scene properties [S5].

2.  **Hypernetwork Mapping (Optional):**
    If generalizing across instances, map the embedding $\mathbf{z}_j$ to weights $\mathbf{w}_j$:
    $$ HN: \mathbb{R}^k \rightarrow \mathbb{R}^l, \quad \mathbf{z}_j \mapsto HN(\mathbf{z}_j) = \mathbf{w}_j $$
    The SRN is then instantiated with weights $\mathbf{w}_j$ [S5].

3.  **Ray Marching (Surface Intersection):**
    For a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$:
    *   The marcher starts at the camera origin $\mathbf{o}$ and iteratively updates position along direction $\mathbf{d}$ [S5].
    *   At each step $m$, it queries the SRN at the current world coordinate $\mathbf{x}_m$ to obtain the feature vector $\mathbf{v}_m = SRN(\mathbf{x}_m)$ [S5].
    *   It uses a recurrent neural network (or iterative predictor) to predict the next step size $\Delta t_m$ based on $\mathbf{v}_m$ [S1].
    *   The position updates as $\mathbf{x}_{m+1} = \mathbf{x}_m + \Delta t_m \mathbf{d}$ [S1].
    *   Iteration continues until a stopping criterion is met, targeting the closest point of intersection with the learned implicit surface [S4, unofficial].

4.  **Color Regression:**
    *   The SRN is queried a final time at the regressed intersection point $\mathbf{x}_{final}$ to obtain $\mathbf{v}_{final}$ [S5].
    *   The feature vector is mapped to RGB color via the RGB Renderer: $\mathbf{c} = F_{RGB}(\mathbf{v}_{final})$ [S5].

5.  **Rendering:**
    *   The color $\mathbf{c}$ is assigned to the corresponding pixel [S5]. Since SRN models an opaque surface, only the color at the intersection point is rendered, without volumetric alpha compositing [S1, S5].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu(x):
    return max(0.0, x)

def mlp_forward(x, weights, biases, hidden_dim, num_layers):
    """
    Forward pass for a standard MLP neural field.
    x: list of floats representing input coordinates [x, y, z]
    weights: list of 2D lists, where weights[i] is the weight matrix for layer i
    biases: list of 1D lists, where biases[i] is the bias vector for layer i
    hidden_dim: integer, width of hidden layers
    num_layers: integer, total number of linear layers (including output)
    Returns: list of floats representing the output signal vector
    """
    h = list(x)
    for i in range(num_layers):
        out_dim = len(biases[i])
        new_h = [0.0] * out_dim
        for j in range(out_dim):
            val = biases[i][j]
            for k in range(len(h)):
                val += weights[i][j][k] * h[k]
            new_h[j] = val
        h = new_h
        if i < num_layers - 1:
            h = [relu(v) for v in h]
    return h

def predict_step_size(feature_vector, rnn_weights, rnn_biases):
    """
    Predicts the next step size along the ray using the feature vector [S1].
    Uses a linear transformation followed by an exponential to ensure positivity.
    """
    out = 0.0
    for j in range(len(rnn_biases)):
        val = rnn_biases[j]
        for k in range(len(feature_vector)):
            val += rnn_weights[j][k] * feature_vector[k]
        out = val
    return math.exp(out)

def ray_march(origin, direction, srn_weights, srn_biases, srn_hidden_dim, srn_num_layers,
              rnn_weights, rnn_biases, max_steps=100, max_dist=10.0, step_epsilon=1e-4):
    """
    Marches along a ray to find the surface intersection [S1, S5].
    Returns the feature vector and final position at intersection.
    """
    x = list(origin)
    v = [0.0] * len(srn_biases[-1])
    for m in range(max_steps):
        v = mlp_forward(x, srn_weights, srn_biases, srn_hidden_dim, srn_num_layers)
        delta_t = predict_step_size(v, rnn_weights, rnn_biases)
        x = [x[i] + delta_t * direction[i] for i in range(3)]
        if math.sqrt(sum((x[i] - origin[i])**2 for i in range(3))) > max_dist:
            break
        # Stopping criterion not specified in sources; uses step size convergence [G].
        if delta_t < step_epsilon:
            break
    return v, x

def render_pixel(origin, direction, srn_weights, srn_biases, srn_hidden_dim, srn_num_layers,
                 rnn_weights, rnn_biases, rgb_weights, rgb_biases, rgb_hidden_dim, rgb_num_layers):
    """
    Renders a single pixel by marching a ray and regressing color [S5].
    """
    v, final_x = ray_march(origin, direction, srn_weights, srn_biases, srn_hidden_dim, srn_num_layers,
                           rnn_weights, rnn_biases)
    v_final = mlp_forward(final_x, srn_weights, srn_biases, srn_hidden_dim, srn_num_layers)
    color = mlp_forward(v_final, rgb_weights, rgb_biases, rgb_hidden_dim, rgb_num_layers)
    return color

def generate_rays(image_shape, camera_pose, intrinsics):
    """
    Generates camera rays from image coordinates and camera parameters [G].
    """
    h, w = image_shape[:2]
    origins = []
    directions = []
    fx = intrinsics['fx']
    fy = intrinsics['fy']
    cx = intrinsics['cx']
    cy = intrinsics['cy']
    rot = [[camera_pose[i][j] for j in range(3)] for i in range(3)]
    trans = [camera_pose[3][j] for j in range(3)]
    for y in range(h):
        for x in range(w):
            u = (x - cx) / fx
            v = (y - cy) / fy
            ray_dir = [u, v, 1.0]
            ray_dir = [sum(rot[i][j] * ray_dir[j] for j in range(3)) for i in range(3)]
            norm = math.sqrt(sum(c*c for c in ray_dir))
            ray_dir = [c / norm for c in ray_dir]
            origins.append(list(trans))
            directions.append(ray_dir)
    return origins, directions
```

**Parameters:**
*   $n$: Dimension of feature vector $\mathbf{v}$. Not given in the sources.
*   $l$: Dimension of SRN weights $\mathbf{w}$. Not given in the sources.
*   $k$: Dimension of embedding vector $\mathbf{z}$. Not given in the sources.
*   $w \in \mathbb{R}^l$: Weights of the SRN [S5].
*   $z_j \in \mathbb{R}^k$: Embedding vector for object instance $j$ [S5].

**Edge Cases and Pitfalls:**
*   **Smoothed Geometry:** SRN produces heavily smoothed geometry and texture, unable to reproduce fine detail [S1].
*   **Single Depth/Color:** The method is limited by selecting only a single depth and color per camera ray, making it unsuitable for transparent or multi-layered scenes [S1].

## Subtopics

### [Adaptively Placed Multi-Grid Scene Representation Network (APMGSRN)](11125-adaptively-placed-multi-grid-scene-representation-network-ap.md)
A variant using multiple spatially adaptive feature grids and learnable transformation matrices to migrate grid positions, avoiding octree structures while maintaining accuracy for sparse scientific data.

### [Multi-Decoder Scene Representation Network (MDSRN)](18687-multi-decoder-scene-representation-network-mdsrn.md)
A parameter-efficient ensemble that shares a single feature grid encoder among multiple member networks with separate MLP decoders, allowing for uncertainty quantification without prohibitive parameter costs.

### [SRN+Linear](21186-srn-linear.md)
A semi-supervised semantic segmentation method that extracts pre-trained features from the SRN and maps them to class probabilities using a linear transformation, enabling 3D-structure-aware predictions from unlabeled RGB data.

### Signed Surface Approximation Network (SSAN)
SSAN is a module that creates a truncated signed distance field (TSDF) from NeRFs to enable the extraction of a unique and accurate surface and appearance [S6]. It is optimized from pretrained NeRFs, harnessing the rough 3D approximation of scene geometry and useful priors such as rendered depths [S6]. SSAN is a neural network $\phi: \mathbb{R}^3 \rightarrow (\mathbb{R}, S^2, \mathbb{R}^8)$ that takes a 3D coordinate $\mathbf{x}$ as input and predicts: truncated signed distance approximation $\hat{t} \in [-0.1, 0.1]$, normal $\hat{n} \in S^2$, and 8-dimensional appearance feature $\hat{f} \in [0, 1]$ via $[\hat{t}, \hat{n}, \hat{f}] = \phi(\mathbf{x})$ [S6]. An appearance network $\eta: (\mathbb{R}^8, S^2, S^2) \rightarrow \mathbb{R}^3$ takes the outgoing features $\hat{f}$, normals $\hat{n}$, and viewing direction $\mathbf{d} \in S^2$ to produce the view-dependent RGB color $\hat{c} \in [0, 1]$ according to $\hat{c} = \eta(\hat{f}, \hat{n}, \mathbf{d})$ [S6].

## Operating characteristics
*   **Time Complexity:** Rendering requires iterative ray marching [S1]. The number of steps depends on the scene complexity and the RNN's step-size prediction [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** SRN captures low-frequency geometry and color variation but is unable to reproduce fine detail [S1]. It produces heavily smoothed geometry and texture [S1].
*   **Strengths:** Continuous representation, infinite resolution, end-to-end training from 2D images only, no depth/shape supervision needed [S5].
*   **Limitations:** Smoothed geometry, limited to opaque surfaces (single depth/color per ray), unable to capture fine details [S1].
*   **When to use:** When a continuous, smooth representation of a scene is required, and fine geometric detail is not critical. Suitable for forward-facing scenes with low-frequency variation [S1].
*   **When not to use:** For scenes requiring fine detail, transparency, or complex occlusions that require volumetric rendering [S1].

## Background
Scene Representation Networks (SRN) were introduced by Sitzmann et al. in 2019 [S4, unofficial][S5]. They are a follow-up to DeepVoxels [S1] and are similar in architecture to DeepSDF [S4, unofficial]. SRN enables the reconstruction of 3D appearance and geometry from 2D images and camera poses without depth or shape supervision [S5]. The method uses a differentiable neural renderer consisting of a differentiable ray marcher and an RGB Renderer [S5].

## Sources
[S1] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S5] Semantic Implicit Neural Scene Representations With Semi-Supervised Training, https://doi.org/10.1109/3dv50981.2020.00052, fetched 2026-10-26
[S6] NeRFMeshing: Distilling Neural Radiance Fields into Geometrically-Accurate 3D Meshes, https://doi.org/10.1109/3dv62453.2024.00093, fetched 2026-10-29

# UE4-NeRF
## Overview
UE4-NeRF is a neural rendering system designed for the real-time interactive rendering of large-scale 3D scenes by partitioning environments into sub-NeRFs represented as textured polygonal meshes [S1]. It solves the limitations of standard NeRFs and existing real-time variants regarding training speed, handling of tilted surfaces, and support for semi-transparent materials [S1]. Unlike its siblings, UE4-NeRF integrates a learned neural shader directly into the Unreal Engine 4 (UE4) rasterization pipeline, utilizing a Level of Detail (LOD) hierarchy to maintain high frame rates at 4K resolution [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of posed images (typically from drones) with GPS metadata; camera intrinsics and extrinsics [S1].
*   **Outputs:** A real-time rendered image stream within UE4; pre-rendered polygonal meshes with associated texture atlases containing feature vectors and opacity [S1].

**Data Structures:**
1.  **Scene Partitioning:** The large-scale scene is divided into overlapping blocks [S1]. Each training area is slightly larger than the corresponding scene area to create overlapping borders with neighboring blocks for smooth transitions [S1].
2.  **Mesh Representation:** Each block is represented by a textured polygonal mesh initialized from regular octahedra [S1]. The mesh consists of vertices whose positions are optimized during training [S1].
3.  **Texture Atlas:** Stores two types of data per vertex/face: an 8-dimensional feature vector ($M_i$) and opacity ($\alpha_i$) [S1].
4.  **Neural Shader (HLSL):** Implemented as a fragment shader in UE4 [S1]. It takes the feature vectors from the texture atlas as input and outputs the final RGB color [S1].
5.  **LOD Hierarchy:** Multiple levels of mesh detail are generated [S1]. Coarser meshes are used for higher observation heights to ensure performance [S1].

**Numbered Steps:**
1.  **Coordinate Transformation:** Convert GPS-captured drone imagery coordinates to the UE4 coordinate system [S1]. The UE4 coordinate system has the X-axis pointing East, the Y-axis pointing South, and the Z-axis pointing Up [S1]. Apply a 100:1 scale conversion (UE4 units to real-world units) [S1].
2.  **Block Partitioning:** Partition the large scene into multiple blocks [S1]. Train a coarse model for sub-region segmentation to capture overall terrain and building outlines [S1]. Filter images associated with sub-regions and use a mask to exclude pixels outside the scene area [S1].
3.  **Mesh Initialization:** Initialize a $128 \times 128 \times 128$ grid for each block [S1]. Select the center point of each grid along with its six neighboring grids (front, back, left, right, top, bottom) to create polygonal meshes [S1]. Use regular octahedra with 20 faces (8 exterior, 12 interior) instead of the Mobile-NeRF approach to address slow/unstable convergence on tilted surfaces [S1].
4.  **Training (Optimization):** For each ray $r(t) = o + td$ (where $d = (\theta, \phi)$ is the viewing direction), calculate the intersection with the polygonal meshes [S1]. The intersection point serves as the sampling point [S1]. Optimize vertex positions continuously during training [S1]. Train the Encoder-Decoder network using the following loss function (implied by standard NeRF training, though specific loss formula not detailed in source, the optimization targets are opacity and color) [S1]. The encoder predicts $\alpha_i$ and $M_i$ for the sampled point [S1]. The decoder predicts $c_i$ given $M_i$ and a 9-dimensional direction encoding [S1]. Training hardware: 1 Nvidia RTX 3090 GPU [S1]. Training iterations: 80,000 epochs per block [S1]. Implementation: Use CUDA for computationally intensive portions to utilize GPU parallel computing [S1].
5.  **Shading Mesh Extraction:** Extract coarse polygonal meshes without textures during training [S1]. Apply vertex optimization [S1]. Encode texture maps (feature vectors and opacity) in network outputs [S1].
6.  **Rendering in UE4:** Import the pre-rendered polygonal meshes into UE4 [S1]. Deploy the neural shader (HLSL fragment shader) in UE4 [S1]. The shader takes the feature vectors from the texture atlas as input [S1]. The shader outputs the colors, which are rasterized by the UE4 pipeline [S1]. Implement LOD: Use coarser meshes for higher observation heights [S1].

**Formulas:**
*   Ray parameterization: $r(t) = o + td$, where $d = (\theta, \phi)$ is the viewing direction [S1].
*   Encoder network: $E(p_i; \theta_E) \to (M_i, \alpha_i)$, where $p_i$ is the positional information encoded via multi-resolution hash encoding, $M_i$ is the 8-dimensional feature vector, and $\alpha_i$ is the opacity [S1].
*   Decoder network: $D(M_i, v_i; \theta_D) \to c_i$, where $v_i$ is a 9-dimensional encoding of the viewing direction, and their concatenation forms the 17-dimensional input to the 3-layer MLP [S1].

**Parameters:**
*   Grid initialization size: $128 \times 128 \times 128$ [S1].
*   Octahedron face count: 20 faces (8 exterior, 12 interior) [S1].
*   Encoder MLP dimensions: $32 \times 64, 64 \times 64, 64 \times 64, 64 \times 8$ [S1].
*   Decoder MLP dimensions: $17 \times 16, 16 \times 16, 16 \times 3$ [S1].
*   Training hardware: 1 Nvidia RTX 3090 GPU [S1].
*   Training iterations: 80,000 epochs per block [S1].
*   Coordinate system: X-axis East, Y-axis South, Z-axis Up [S1].
*   World scale: 100:1 [S1].
*   Evaluation metrics: PSNR, SSIM, LPIPS [S1].

**Edge Cases and Pitfalls:**
*   **Tilted Surfaces:** Mobile-NeRF suffers from slow/unstable convergence on tilted surfaces [S1]. UE4-NeRF addresses this by using regular octahedra [S1].
*   **Semi-transparent Objects:** Mobile-NeRF cannot handle transparent/semi-transparent objects (water, glass, plastic) due to opacity binarization [S1]. UE4-NeRF stores opacity in texture maps to mitigate this [S1]. However, semi-transparent objects (e.g., vegetation) increase computational overhead, reducing frame rates [S1].
*   **Pre-rendering Gaps:** Pre-rendering cannot capture rays from all viewing angles, resulting in gaps or holes in the final rendered scene [S1].
*   **Exposure Matching:** Consistent exposure matching with original images is difficult in UE4, causing evaluation metrics (PSNR/SSIM) to underestimate actual reconstruction quality [S1].
*   **Memory Overhead:** Rendering large scenes (square kilometers) incurs significant memory overhead [S1]. Increasing accuracy further amplifies memory consumption [S1].
*   **Hardware Dependency:** Requires CUDA and NVIDIA GPUs [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def relu(x):
    return [max(0.0, v) for v in x]

def matmul_add(x, W, b):
    return [sum(x[j] * W[j][i] for j in range(len(x))) + b[i] for i in range(len(b))]

def hash_encode(position):
    # Multi-resolution hash encoding from Instant-NGP [G].
    # Sources do not specify the exact hash grid construction or interpolation.
    return [0.0] * 32

def encode_direction(direction):
    # 9-dimensional direction encoding concatenated with 8-dimensional features [S1].
    # Sources do not specify the exact encoding function.
    return [0.0] * 9

def mse_loss(pred, target):
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)

class UE4NeRF:
    def __init__(self):
        self.grid_size = 128
        self.num_epochs = 80000
        self.scale_factor = 100
        # Encoder weights: 32->64, 64->64, 64->64, 64->8
        self.enc_W = [
            [[0.0] * 32 for _ in range(64)],
            [[0.0] * 64 for _ in range(64)],
            [[0.0] * 64 for _ in range(64)],
            [[0.0] * 64 for _ in range(8)]
        ]
        self.enc_b = [
            [0.0] * 64, [0.0] * 64, [0.0] * 64, [0.0] * 8
        ]
        # Decoder weights: 17->16, 16->16, 16->3
        self.dec_W = [
            [[0.0] * 17 for _ in range(16)],
            [[0.0] * 16 for _ in range(16)],
            [[0.0] * 16 for _ in range(3)]
        ]
        self.dec_b = [
            [0.0] * 16, [0.0] * 16, [0.0] * 3
        ]

    def encoder_forward(self, pos_encoded):
        h = pos_encoded
        for i in range(4):
            h = matmul_add(h, self.enc_W[i], self.enc_b[i])
            if i < 3:
                h = relu(h)
        # Last layer outputs 8 values for features and opacity combined [S1].
        # Exact split between features and opacity is implementation-specific.
        return h

    def decoder_forward(self, feature_vector, dir_encoding):
        x = feature_vector + dir_encoding  # 8 + 9 = 17
        h = matmul_add(x, self.dec_W[0], self.dec_b[0])
        h = relu(h)
        h = matmul_add(h, self.dec_W[1], self.dec_b[1])
        h = relu(h)
        color = matmul_add(h, self.dec_W[2], self.dec_b[2])
        return color

    def sgd_step(self, params, grads, lr=0.001):
        # Standard gradient descent update [G].
        for p, g in zip(params, grads):
            for i in range(len(p)):
                if isinstance(p[i], list):
                    for j in range(len(p[i])):
                        p[i][j] -= lr * g[i][j]
                else:
                    p[i] -= lr * g[i]

    def train_block(self, block, meshes):
        # Initialize weights (not shown)
        for epoch in range(self.num_epochs):
            for image in block.images:
                for ray in self.cast_rays(image.camera, image.resolution):
                    intersection = self.ray_mesh_intersection(ray, meshes)
                    if intersection is not None:
                        pos_encoded = hash_encode(intersection)
                        network_output = self.encoder_forward(pos_encoded)
                        # Split 8 outputs into features and opacity [S1]
                        feature_vector = network_output[:-1]
                        opacity = network_output[-1]
                        dir_encoding = encode_direction(ray.direction)
                        color = self.decoder_forward(feature_vector, dir_encoding)
                        gt_color = image.get_pixel_color(ray.pixel_coords)
                        loss = mse_loss(color, gt_color)
                        # Compute gradients and update network weights [G]
                        grads = self.compute_gradients(loss, self.enc_W, self.enc_b, self.dec_W, self.dec_b)
                        self.sgd_step(self.enc_W, grads[0])
                        self.sgd_step(self.enc_b, grads[1])
                        self.sgd_step(self.dec_W, grads[2])
                        self.sgd_step(self.dec_b, grads[3])
                        # Vertex position optimization step [S1]
                        self.update_mesh_vertices(meshes, ray, intersection)

    def render_in_ue4(self, meshes, texture_atlas):
        for mesh in meshes:
            for vertex in mesh.vertices:
                texture_atlas.set_data(vertex.id, vertex.feature_vector, vertex.opacity)
        return meshes, texture_atlas
```

## Operating characteristics
*   **Training Speed:** 1000× faster than Mobile-NeRF [S1].
    *   Time per block: 40 minutes on 1×RTX 3090 [S1].
    *   Time for full scene (n blocks): 1 hour + (40 minutes × n/4) on 1×RTX 3090 [S1].
    *   Comparison: Mobile-NeRF takes 48h/block on 4×3090; Mega-NeRF takes 36h/block on 1×3090 [S1].
*   **Rendering Performance:**
    *   Real-time rendering at 4K resolution with up to 43 FPS [S1].
    *   50 FPS on full scene at 2K resolution [S1].
    *   ≥70 FPS on individual blocks at 2K resolution [S1].
*   **Memory:** Significant memory overhead for large scenes (square kilometers) [S1].
*   **Strengths:**
    *   Real-time interactive rendering of large-scale scenes [S1].
    *   Handles tilted surfaces and semi-transparent objects better than Mobile-NeRF [S1].
    *   Scene editing capabilities via UE4 integration (importing .obj/.fbx) [S1].
    *   High fidelity on natural scenes and small objects (e.g., power lines) compared to Mip-NeRF [S1].
*   **Limitations:**
    *   Requires NVIDIA GPUs and CUDA [S1].
    *   Pre-rendering gaps/holes due to limited viewing angles [S1].
    *   Semi-transparent objects reduce frame rates [S1].
    *   Evaluation metrics may underestimate quality due to exposure mismatch in UE4 [S1].

## Background
UE4-NeRF was introduced in the paper "UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene" [S1]. It was developed to address the limitations of NeRF in real-time rendering of large-scale scenes, specifically targeting applications in virtual reality, computer games, and the Metaverse [S1]. The method combines NeRF with the Unreal Engine 4 (UE4) rasterization pipeline, leveraging LOD techniques and multi-resolution hash encoding (from Instant-NGP) for acceleration [S1]. It is used for drone-captured large-scale scenes (Farmland, Construction site, Industrial parks) and evaluated on the Mega-NeRF public dataset [S1].

## Sources
[S1] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29

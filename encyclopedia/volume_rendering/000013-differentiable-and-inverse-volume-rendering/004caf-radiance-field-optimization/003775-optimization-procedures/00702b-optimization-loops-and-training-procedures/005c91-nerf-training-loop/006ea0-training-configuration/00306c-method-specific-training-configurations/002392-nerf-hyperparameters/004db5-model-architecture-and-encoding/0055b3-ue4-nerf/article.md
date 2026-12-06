# UE4-NeRF
## Overview
UE4-NeRF is a neural rendering system designed for the real-time interactive rendering of large-scale 3D scenes by partitioning environments into sub-NeRFs represented by textured polygonal meshes [S1]. Unlike standard NeRFs that render volumetrically per-pixel, UE4-NeRF integrates a neural shader into the Unreal Engine 4 (UE4) rasterization pipeline, leveraging Level of Detail (LOD) hierarchies to achieve real-time frame rates at 4K resolution [S1]. It distinguishes itself from prior real-time methods like Mobile-NeRF and Mega-NeRF by using regular octahedra for mesh initialization to handle tilted surfaces and storing opacity in texture maps to support semi-transparent materials, while achieving significantly faster training times [S1].

## How it works
UE4-NeRF operates in three main phases: block partitioning and coarse modeling, mesh initialization and neural network training, and LOD-based rasterization in UE4 [S1].

### Inputs and Outputs
*   **Inputs:** Posed camera images (typically from drones) with GPS metadata; coarse segmentation masks for sub-regions [S1].
*   **Outputs:** Textured polygonal meshes (octahedra) with embedded feature vectors and opacity maps; a neural shader (HLSL) deployed in UE4; final rendered video frames [S1].

### Data Structures and Layouts

**1. Scene Partitioning**
The large-scale scene is divided into overlapping blocks [S1]. Each training area is slightly larger than the corresponding scene area to ensure smooth transitions at boundaries [S1].

**2. Mesh Geometry (Regular Octahedron)**
UE4-NeRF initializes a $128 \times 128 \times 128$ grid [S1]. For each grid cell, a regular octahedron is constructed using the center point and its six neighbors (front, back, left, right, top, bottom) [S1].
*   **Faces:** 20 faces total (8 exterior, 12 interior) [S1].
*   **Vertices:** Continuously optimized during training to fit the geometry [S1].

**3. Neural Network Architecture**
The method employs an Encoder-Decoder MLP structure, implemented as a fragment shader in UE4 [S1].

*   **Encoder Network ($E$):**
    *   **Input:** Positional information $p_i$ encoded via multi-resolution hash encoding (from Instant-NGP) [S1].
    *   **Architecture:** 4-layer MLP.
        *   Layer 1: $32 \to 64$ (ReLU)
        *   Layer 2: $64 \to 64$ (ReLU)
        *   Layer 3: $64 \to 64$ (ReLU)
        *   Layer 4: $64 \to 8$
    *   **Output:** Opacity $\alpha_i$ and an 8-dimensional feature vector $M_i$ [S1].

*   **Decoder Network ($D$):**
    *   **Input:** Feature vector $M_i$ (8 dims) concatenated with view direction encoding (9 dims), resulting in 17 dimensions [S1].
    *   **Architecture:** 3-layer MLP.
        *   Layer 1: $17 \to 16$ (ReLU)
        *   Layer 2: $16 \to 16$ (ReLU)
        *   Layer 3: $16 \to 3$
    *   **Output:** Final RGB color $c_i$ [S1].

**4. Texture Atlas**
The texture atlas stores the feature vectors ($M_i$) and opacity ($\alpha_i$) for each vertex or sample point, allowing the UE4 rasterizer to access neural features during rendering [S1].

### Numbered Steps

1.  **Coordinate Transformation:** Transform GPS-captured drone imagery coordinates to the UE4 coordinate system (X: East, Y: South, Z: Up) with a 100:1 scale conversion [S1].
2.  **Block Partitioning:** Partition the scene into blocks. Train a coarse model to capture overall terrain and building outlines. Filter images and apply masks to exclude pixels outside the specific sub-region [S1].
3.  **Mesh Initialization:** Initialize a $128 \times 128 \times 128$ grid. Create regular octahedra for each cell using the center and 6 neighbors [S1].
4.  **Training:**
    *   Define the ray $r(t) = o + td$, where $d = (\theta, \phi)$ is the viewing direction [S1].
    *   Calculate ray intersections with the polygonal meshes to determine sampling points [S1].
    *   Optimize the Encoder-Decoder network parameters ($\theta_E, \theta_D$) and the vertex positions of the meshes simultaneously [S1].
    *   Training runs for 80,000 epochs per block [S1].
5.  **LOD Generation:** Train meshes at varying levels of detail. Coarser meshes are generated for higher observation heights to maintain real-time performance [S1].
6.  **Rendering:**
    *   Extract pre-rendered polygonal meshes at different LODs [S1].
    *   Deploy the neural shader (HLSL fragment shader) in UE4.
    *   The shader takes feature vectors from the texture atlas as input and outputs colors [S1].
    *   UE4 rasterization pipeline handles occlusion; if a traditional 3D model occludes the NeRF background, the neural shader is skipped for those regions [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# UE4-NeRF Implementation Logic

def transform_gps_to_ue4(images):
    """Convert GPS coordinates to UE4 system: X=East, Y=South, Z=Up, Scale=100:1."""
    for img in images:
        img.pos = (img.gps_x * 100, img.gps_y * 100, img.gps_z * 100)
        img.dir = normalize(img.dir)
    return images

def train_coarse_segmentation(data, block):
    """Train a coarse model to capture overall terrain and building outlines for a block."""
    model = SimpleSegmentationNet()
    model.train(data, block)
    return model

def apply_mask(data, model, block):
    """Filter images and mask out pixels outside the specific sub-region."""
    masked = []
    for img in data:
        if block.contains(img.pos):
            img.mask = model.predict_mask(img)
            masked.append(img)
    return masked

def initialize_grid(size):
    """Initialize a 128x128x128 grid of cell centers."""
    return [[(i, j, k) for k in range(size)] for j in range(size)] for i in range(size)]

def create_octahedra_meshes(grid):
    """Create regular octahedra for each cell using center and 6 neighbors."""
    meshes = []
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            for k in range(len(grid[0][0])):
                center = grid[i][j][k]
                neighbors = [
                    (i+1, j, k), (i-1, j, k), (i, j+1, k), (i, j-1, k), (i, j, k+1), (i, j, k-1)
                ]
                meshes.append(Octahedron(center, neighbors))
    return meshes

class MLP:
    def __init__(self, layers, activation='relu'):
        self.layers = layers
        self.weights = [np.random.randn(layers[i], layers[i+1]) for i in range(len(layers)-1)]
    def forward(self, x):
        for w in self.weights[:-1]:
            x = relu(x @ w)
        return x @ self.weights[-1]

class Adam:
    def __init__(self, params, lr=0.001):
        self.params = params
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
    def step(self, grads):
        for i, p in enumerate(self.params):
            self.m[i] = 0.9 * self.m[i] + 0.1 * grads[i]
            self.v[i] = 0.999 * self.v[i] + 0.001 * (grads[i]**2)
            p -= self.lr * self.m[i] / (np.sqrt(self.v[i]) + 1e-8)

class SGD:
    def __init__(self, params, lr=0.001):
        self.params = params
        self.lr = lr
    def step(self, grads):
        for p, g in zip(self.params, grads):
            p -= self.lr * g

def generate_lod_hierarchy(meshes):
    """Generate meshes at varying levels of detail based on observation height."""
    lod_levels = []
    for level in range(4):
        coarse = [m.downsample(level) for m in meshes]
        lod_levels.append(coarse)
    return lod_levels

def export_texture_atlas(meshes, encoder, decoder):
    """Encode texture maps in network outputs and export for UE4."""
    atlas = {}
    for mesh in meshes:
        for v in mesh.vertices:
            feat, alpha = encoder(v.pos)
            atlas[v.id] = (feat, alpha)
    return atlas

def select_lod(meshes, height):
    """Select appropriate LOD mesh based on camera height."""
    if height > 100: return meshes[3]
    elif height > 50: return meshes[2]
    elif height > 10: return meshes[1]
    else: return meshes[0]

def rasterize(mesh, shader, camera):
    """Rasterize mesh using UE4 pipeline with neural shader."""
    frame = np.zeros((camera.res_y, camera.res_x, 3))
    for pixel in camera.rays:
        hit = mesh.intersect(pixel)
        if hit:
            color = shader.compute(hit.feat, hit.dir)
            frame[pixel.y, pixel.x] = color
    return frame

def train_ue4_nerf(scene_data, blocks):
    """Main training loop for UE4-NeRF."""
    transformed_data = transform_gps_to_ue4(scene_data)
    for block in blocks:
        coarse_model = train_coarse_segmentation(transformed_data, block)
        masked_images = apply_mask(transformed_data, coarse_model, block)
        grid = initialize_grid(128)
        meshes = create_octahedra_meshes(grid)
        encoder = MLP([32, 64, 64, 64, 8])
        decoder = MLP([17, 16, 16, 3])
        opt_enc = Adam(encoder.weights)
        opt_dec = Adam(decoder.weights)
        opt_vert = SGD(meshes.vertices, lr=0.01)
        for epoch in range(80000):
            for ray in sample_rays(masked_images):
                origin, direction = ray.origin, normalize(ray.dir)
                points = intersect_rays_with_meshes(origin, direction, meshes)
                if not points: continue
                for pt in points:
                    pos_hash = hash_encoding(pt.pos)
                    view_enc = encode_direction(direction)
                    feat, alpha = encoder.forward(pos_hash)
                    dec_in = np.concatenate([feat, view_enc])
                    color = decoder.forward(dec_in)
                    loss = mse(color, ray.gt_color)
                    grad_enc, grad_dec = compute_gradients(loss, encoder, decoder)
                    opt_enc.step(grad_enc)
                    opt_dec.step(grad_dec)
                    opt_vert.step(compute_vertex_gradients(loss, meshes))
        lod_meshes = generate_lod_hierarchy(meshes)
        export_texture_atlas(lod_meshes, encoder, decoder)
        export_hlsl_shader(encoder, decoder)
    return lod_meshes

def render_ue4(lod_meshes, shader, camera_pose):
    """Real-time rendering using UE4 Rasterization Pipeline."""
    selected_mesh = select_lod(lod_meshes, camera_pose.height)
    frame = rasterize(selected_mesh, shader, camera_pose)
    return frame
```

### Parameters and Typical Values
*   **Grid Size:** $128 \times 128 \times 128$ [S1].
*   **Octahedron Faces:** 20 (8 exterior, 12 interior) [S1].
*   **Encoder Layers:** 4 layers, dimensions $32 \to 64 \to 64 \to 64 \to 8$ [S1].
*   **Decoder Layers:** 3 layers, dimensions $17 \to 16 \to 16 \to 3$ [S1].
*   **Training Epochs:** 80,000 per block [S1].
*   **Hardware:** 1 Nvidia RTX 3090 GPU [S1].
*   **Training Time:** ~40 minutes per block [S1].
*   **Coordinate System:** X=East, Y=South, Z=Up; Scale 100:1 [S1].
*   **Encoding:** Multi-resolution hash encoding (Instant-NGP) for position; view direction encoding concatenated to 17 dimensions [S1].

### Edge Cases and Pitfalls
*   **Tilted Surfaces:** Mobile-NeRF suffers from slow/unstable convergence on tilted surfaces [S1]. UE4-NeRF mitigates this by using regular octahedra [S1].
*   **Transparency:** Mobile-NeRF uses opacity binarization, failing on semi-transparent objects (water, glass) [S1]. UE4-NeRF stores opacity in texture maps, supporting these materials [S1].
*   **Performance:** Semi-transparent objects (e.g., vegetation) increase computational overhead, reducing frame rates [S1].
*   **Pre-rendering Gaps:** Pre-rendering cannot capture rays from all viewing angles, potentially resulting in gaps or holes in the final scene [S1].
*   **Exposure Matching:** Consistent exposure matching with original images is difficult in UE4, causing evaluation metrics (PSNR/SSIM) to underestimate actual reconstruction quality [S1].
*   **Memory:** Rendering large scenes (square kilometers) incurs significant memory overhead, which increases with accuracy [S1].
*   **Hardware Dependency:** Requires CUDA and NVIDIA GPUs [S1].

## Operating characteristics
*   **Training Speed:** 1000× faster than Mobile-NeRF [S1].
    *   Time per block: 40 minutes on 1×RTX 3090 [S1].
    *   Time for full scene ($n$ blocks): $1 \text{ hour} + (40 \text{ minutes} \times n/4)$ on 1×RTX 3090 [S1].
    *   Comparison: Mobile-NeRF takes 48h/block (4×3090); Mega-NeRF takes 36h/block (1×3090) [S1].
*   **Rendering Performance:**
    *   Real-time at 4K resolution: Up to 43 FPS (Level-1 mesh hierarchy) [S1].
    *   Full scene at 2K resolution: 50 FPS [S1].
    *   Individual blocks at 2K resolution: $\ge 70$ FPS [S1].
    *   Comparison: Mobile-NeRF max 35 FPS at 2K (block); Mega-NeRF max 60 FPS at 800×800 (scene) but produces significant blur [S1].
*   **Memory:** Significant memory overhead for large scenes; increases with accuracy [S1].
*   **Strengths:** Real-time large-scale rendering; handles semi-transparent objects; supports scene editing (occlusion handling); fast training [S1].
*   **Limitations:** Requires NVIDIA GPUs; pre-rendering artifacts (gaps); exposure matching issues in UE4; semi-transparent objects reduce FPS [S1].

## Background
UE4-NeRF was introduced in the paper "UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene" [S1]. It addresses the limitations of NeRF in real-time interactive rendering for large-scale scenes, such as those captured by drones (farmlands, construction sites, industrial parks) [S1]. The method builds on techniques from Mobile-NeRF (mesh-based representation) and Instant-NGP (hash encoding) but adapts them for the UE4 rasterization pipeline [S1]. It is used for real-time interactive rendering and scene editing/manipulation within Unreal Engine 4 [S1].

## Sources
[S1] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29

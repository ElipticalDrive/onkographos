# NeRFifyMesh
## Overview
NeRFifyMesh is a pipeline for converting textured 3D mesh models into Neural Radiance Fields (NeRFs) by generating a ground-truth point-based radiance field directly from mesh geometry and texture [S1]. It solves the problem of rapid NeRF creation for robotics and simulation by eliminating the need for multi-view image rendering or camera pose supervision during training [S1]. It sets itself apart from [Neural Radiance Fields](4972-neural-radiance-fields.md) by training from mesh-derived samples without volume rendering optimization, resulting in lower PSNR but superior perceptual similarity (LPIPS) and explicit surface normal prediction [S1].

## How it works
**Inputs:** A textured 3D mesh model $\Omega$ with surface color $c_S$ and vertex normals [S1].
**Outputs:** A trained NeRFifyMesh representation consisting of three networks: color $f_\theta$, normal $f_\phi$, and opacity $\alpha$ (via feature decoder $f_\psi$ and density network $f_\zeta$), along with saved voxel indices $I$ [S1].

**Data Structures:**
1. **Surface Voxel Grids:** $N$ grids $G_1, \dots, G_N$. Grid $G_l$ has resolution $R=2^l$ [S1].
2. **Hash Tables:** $H_l$ for each grid level $l$. Stores trainable latent vectors $v_l[i,j,k]$ of dimension 2 [S1].
3. **Default Latent Vector:** $v_{l, \text{default}}$ for points outside the surface voxel grid [S1].
4. **Voxel Indices:** $I=[i,j,k]$ for occupied voxels in each $G_l$, saved with the model to allow reconstruction without the original mesh [S1].

**Numbered Steps:**

1. **Sampling and Ground Truth Generation:** Sample $M$ points (typically 2 million) within the bounding box of mesh $\Omega$. For each point $x=(x,y,z)$, calculate the Signed Distance Function (SDF) value [S1]. Find the nearest point on the mesh surface $S$, denoted $(x', y', z')$ [S1]. Assign ground truth color $c_{gt}$ and normal $\vec{n}_{gt}$ based on SDF [S1]:
   $$c_{gt} = \begin{cases} c_S(x', y', z') & \text{if } \text{SDF} < 0 \\ c_S(x, y, z) & \text{if } \text{SDF} = 0 \\ 0 & \text{if } \text{SDF} > 0 \end{cases}$$
   $$\vec{n}_{gt} = \begin{cases} \vec{n}_S(x', y', z') & \text{if } \text{SDF} < 0 \\ \vec{n}_S(x, y, z) & \text{if } \text{SDF} = 0 \\ 0 & \text{if } \text{SDF} > 0 \end{cases}$$
   Here, $c_S$ is from the texture image and $\vec{n}_S$ is from barycentric interpolation of vertex normals [S1]. Assign ground truth opacity $\alpha_{gt}$:
   $$\alpha_{gt}(x, y, z) = \begin{cases} 1 & \text{if } \text{SDF} \le 0 \\ 0 & \text{if } \text{SDF} > 0 \end{cases}$$
   [G] Ensure the mesh is watertight and texture coordinates are valid for barycentric interpolation.

2. **Importance Weighting:** Compute weights to modulate influence based on distance from the surface, using threshold parameter $\tau$ (typical value 0.1) [S1]:
   $$w_c(x,y,z) = w_{\vec{n}}(x,y,z) = \begin{cases} \exp(-|\text{SDF}|/\tau) & \text{if } \text{SDF} \le 0 \\ 0 & \text{if } \text{SDF} > 0 \end{cases}$$
   $$w_\alpha(x,y,z) = \begin{cases} \exp(-|\text{SDF}|/\tau) & \text{if } \text{SDF} \le 0 \\ 1 & \text{if } \text{SDF} > 0 \end{cases}$$
   This prioritizes interior points close to the surface and ignores external points for color/normal, while treating external points as definite empty space for opacity [S1].

3. **Network Initialization:** Initialize $f_\theta$ and $f_\phi$ as SIREN layers (sinusoidal activation) [S1]. Initialize $N$ surface voxel grids $G_l$ from mesh surface points. Assign trainable latent vectors $v_l[i,j,k]$ to grid vertices corresponding to occupied voxels. Set $v_{l, \text{default}}$ for empty regions [S1].

4. **Training Loop:** For each batch of $B$ samples (typical batch size 4096), compute losses and update parameters for 300,000 iterations [S1].
   a. **Color/Normal Prediction:** Apply positional encoding (sine/cosine) to input $x$. Compute $c_i = f_\theta(\text{PE}(x))$ and $\vec{n}_i = f_\phi(\text{PE}(x))$ [S1].
   b. **Opacity Prediction:** Query each grid $G_l$ for input $x$. Calculate indices by multiplying $x$ by grid resolution. If $x \in G_l$, use corner indices as hash keys to retrieve latent vectors from $H_l$. If $x \notin G_l$, use $v_{l, \text{default}}$. Perform trilinear interpolation to get $v'_l(x)$. Concatenate vectors: $V(x) = [v'_1(x), \dots, v'_N(x)]$. Decode features: $F(x) = f_\psi(V(x))$. Predict opacity: $\alpha_i = f_\zeta([F(x), x])$ [S1].
   c. **Loss Calculation:** Compute $L_c = \frac{1}{n} \sum_{i=1}^n w_{c,i} (c_i - c_{gt,i})^2$, $L_{\vec{n}} = \frac{1}{n} \sum_{i=1}^n w_{\vec{n},i} (1 - \cos \delta_i)^2$ where $\cos \delta_i = \vec{n}_{gt,i} \cdot \vec{n}_i$, and $L_\alpha = \lambda_1 L_{BCE} + \lambda_2 L_{reg}$ where $L_{BCE} = -\frac{1}{n} \sum_{i=1}^n w_{\alpha,i} [\alpha_{gt,i} \log \alpha_i + (1-\alpha_{gt,i}) \log(1-\alpha_i)]$ and $L_{reg} = \sum_{l=1}^N \|v_l\|^2$ [S1].
   d. **Optimization:** Update parameters using gradient descent [S1].

5. **Rendering:** For a camera ray $r$, sample points $\{t_i\}_{i=1}^M$ with interval $\delta_i = t_{i+1} - t_i$. Compute accumulated transmittance $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ and final pixel color $\hat{C}(r) \approx \sum_{i=1}^M T_i \alpha_i c_i$ [S1]. [G] Normals $\vec{n}_i$ can be used for view-dependent shading (e.g., Blinn-Phong) during rendering [S1].

6. **Model Saving:** Save the trained networks and the voxel indices $I$ for each grid level $G_l$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def positional_encoding(x, num_freqs=10):
    pe = []
    for i in range(num_freqs):
        scale = 2 ** i
        pe.append(math.sin(scale * x))
        pe.append(math.cos(scale * x))
    return pe

class SIREN:
    def __init__(self, in_dim, out_dim):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weights = [[random.uniform(-1/in_dim, 1/in_dim) * 3 for _ in range(out_dim)] for _ in range(in_dim)]
        self.bias = [0.0] * out_dim
    def forward(self, x):
        out = [0.0] * self.out_dim
        for j in range(self.out_dim):
            s = self.bias[j]
            for k in range(self.in_dim):
                s += x[k] * self.weights[k][j]
            out[j] = math.sin(s)
        return out

class OpacityNetwork:
    def __init__(self, num_levels, resolutions, default_dim=2):
        self.num_levels = num_levels
        self.resolutions = resolutions
        self.default_dim = default_dim
        self.grids = []
        self.hash_tables = []
        self.default_latents = []
        for l in range(num_levels):
            R = resolutions[l]
            self.grids.append([[[[0.0]*default_dim for _ in range(R)] for _ in range(R)] for _ in range(R)])
            self.hash_tables.append({})
            self.default_latents.append([0.0]*default_dim)
    def init_from_mesh(self, mesh_points):
        for l in range(self.num_levels):
            R = self.resolutions[l]
            for p in mesh_points:
                idx = tuple(int(c * R) for c in p)
                if all(0 <= i < R for i in idx):
                    self.grids[l][idx[0]][idx[1]][idx[2]] = [random.random() for _ in range(self.default_dim)]
                    self.hash_tables[l][idx] = idx
    def query(self, x):
        V = []
        for l in range(self.num_levels):
            R = self.resolutions[l]
            idx = tuple(int(c * R) for c in x)
            if all(0 <= i < R for i in idx) and idx in self.hash_tables[l]:
                vals = []
                for dx in [0, 1]:
                    for dy in [0, 1]:
                        for dz in [0, 1]:
                            ci, cj, ck = (idx[0]+dx)%R, (idx[1]+dy)%R, (idx[2]+dz)%R
                            vals.append(self.grids[l][ci][cj][ck])
                V.append([sum(v[d] for v in vals)/8.0 for d in range(self.default_dim)])
            else:
                V.append(self.default_latents[l])
        V_flat = [v for level in V for v in level]
        return 1.0 / (1.0 + math.exp(-sum(V_flat)))

def compute_sdf(x, mesh): ... # Not given in the sources.
def find_nearest_surface_point(x, mesh): ... # Not given in the sources.
def get_texture_color(pt): ... # Not given in the sources.
def get_barycentric_normal(pt): ... # Not given in the sources.

def train_nerfify_mesh(mesh, N=4, num_iterations=300000, batch_size=4096, tau=0.1, lambda1=1.0, lambda2=0.1):
    points = [random.random() for _ in range(2_000_000)] # Placeholder for sampling
    gt_colors, gt_normals, gt_opacities, sdf_values = [], [], [], []
    for x in points:
        sdf = compute_sdf(x, mesh)
        nearest = find_nearest_surface_point(x, mesh)
        if sdf < 0:
            c_gt, n_gt = get_texture_color(nearest), get_barycentric_normal(nearest)
        elif sdf == 0:
            c_gt, n_gt = get_texture_color(x), get_barycentric_normal(x)
        else:
            c_gt, n_gt = [0.0]*3, [0.0]*3
        alpha_gt = 1.0 if sdf <= 0 else 0.0
        gt_colors.append(c_gt); gt_normals.append(n_gt); gt_opacities.append(alpha_gt); sdf_values.append(sdf)

    weights_c = [math.exp(-abs(s)/tau) if s <= 0 else 0.0 for s in sdf_values]
    weights_n = weights_c.copy()
    weights_alpha = [math.exp(-abs(s)/tau) if s <= 0 else 1.0 for s in sdf_values]

    color_net = SIREN(3 + 20, 3)
    normal_net = SIREN(3 + 20, 3)
    opacity_net = OpacityNetwork(N, [2**l for l in range(N)])
    opacity_net.init_from_mesh(points)

    for iteration in range(num_iterations):
        idx = random.sample(range(len(points)), batch_size)
        x_batch = [points[i] for i in idx]
        c_gt_b = [gt_colors[i] for i in idx]
        n_gt_b = [gt_normals[i] for i in idx]
        a_gt_b = [gt_opacities[i] for i in idx]
        w_c_b = [weights_c[i] for i in idx]
        w_n_b = [weights_n[i] for i in idx]
        w_a_b = [weights_alpha[i] for i in idx]

        c_pred = [color_net.forward(positional_encoding(x)) for x in x_batch]
        n_pred = [normal_net.forward(positional_encoding(x)) for x in x_batch]
        a_pred = [opacity_net.query(x) for x in x_batch]

        loss_c = sum(w * sum((c - c_gt)**2 for c, c_gt in zip(cp, cg)) for w, cp, cg in zip(w_c_b, c_pred, c_gt_b)) / batch_size
        loss_n = sum(w * (1 - sum(n_gt * np for n_gt, np in zip(ng, np)) / (math.sqrt(sum(n_gt**2 for n_gt in ng))*math.sqrt(sum(np**2 for np in np))))**2 for w, ng, np in zip(w_n_b, n_gt_b, n_pred)) / batch_size
        loss_bce = -sum(w * (a_gt * math.log(a) + (1 - a_gt) * math.log(1 - a)) for w, a_gt, a in zip(w_a_b, a_gt_b, a_pred)) / batch_size
        loss_reg = sum(sum(v**2 for v in grid.flatten()) for grid in opacity_net.grids)
        loss_alpha = lambda1 * loss_bce + lambda2 * loss_reg
        total_loss = loss_c + loss_n + loss_alpha
        # optimizer.step() placeholder

    return color_net, normal_net, opacity_net

def render_nerfify_mesh(ray, color_net, normal_net, opacity_net, M=64):
    samples = [ray.origin + ray.direction * (t + i * ray.step) for i in range(M)]
    transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    for t in samples:
        alpha = opacity_net.query(t)
        color = color_net.forward(positional_encoding(t))
        accumulated_color = [accumulated_color[i] + transmittance * alpha * color[i] for i in range(3)]
        transmittance *= (1 - alpha)
    return accumulated_color
```

**Parameters:**
*   $\tau$: Threshold for weight decay (0.1) [S1].
*   $N$: Number of grid levels (Not given in the sources).
*   Training Iterations: 300,000 [S1].
*   Batch Size: 4096 [S1].
*   Samples per Mesh: 2 million [S1].
*   $\lambda_1, \lambda_2$: Loss weighting terms for opacity loss (Not given in the sources).

**Assumptions:**
1.  Mesh appearance is view-independent (view-direction parameters $\phi, \theta$ omitted) [S1].
2.  Meshes are opaque (binary opacity) [S1].

**Pitfalls:**
*   Internal mesh points must have defined colors to prevent unpredictable rendering if rays bypass the surface [S1].
*   External points have zero opacity; their color/normal weights are zero, but opacity weight is 1 to enforce empty space [S1].

## Subtopics

### NeRF Surface Structure Attachment to Mesh
A method to attach realistic surface structures modeled by NeRFs onto a 3D mesh by deforming a voxel grid and using a deformation field [S2]. It solves the problem of synthesizing complex lighting and surface details on arbitrary meshes by mapping a canonical scene to the mesh geometry [S2]. Unlike [NeRFifyMesh](11365-nerfifymesh.md), which generates a radiance field from scratch, this method synthesizes a scene on a plane and deforms the corresponding voxel grid to match the target mesh [S2]. It uses a shading map guider to synthesize a scene on a plane, then deforms the voxel grid to match the 3D mesh using a deformation field $\Psi: x \to \Delta x$ [S2]. The deformation field is fitted using a neural network trained with MSE loss on corresponding points collected via ARAP parametric mapping [S2].

## Operating characteristics
*   **Training time:** roughly 2 hours per model [S1].
*   **Memory Complexity:** Model size is 4.7 ± 0.2 MB on the Objaverse dataset, achieving a 14.4x compression ratio compared to the original mesh size of 67.3 ± 60.6 MB [S1].
*   **Performance:** On the Objaverse dataset, NeRFifyMesh achieves PSNR 31.70, LPIPS 0.037, SSIM 0.958 [S1]. This is lower PSNR than Instant-NGP (35.62) and NeRF (32.20), but superior LPIPS (0.037 vs 0.043 and 0.083) [S1].
*   **Accuracy:** Surface Normal RMSAE is 4.59 ± 1.84 degrees on Objaverse [S1].
*   **Strengths:** Eliminates need for multi-view images or camera poses [S1]; explicit normal prediction enables relighting [S1]; achieves high compression (14.4x) [S1]; yields strong perceptual quality (LPIPS) [S1].
*   **Limitations:** Lower photometric accuracy (PSNR) compared to image-based NeRFs; assumes view-independent appearance and opacity [S1].

## Background
NeRFifyMesh was introduced to address the need for tools to convert existing 3D mesh assets to NeRF representations for rapid algorithm development and testing in robotics [S1]. It builds on [Radiance-field optimization](44-radiance-field-optimization.md) principles but diverges by using mesh-derived ground truth instead of image-based photometric loss [S1].

## Sources
[S1] NeRFifyMesh: Optimizing Neural Radiance Fields from Textured Meshes for Robotics Scene Building, https://doi.org/10.48550/arxiv.2610.10387, fetched 2026-10-26
[S2] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26

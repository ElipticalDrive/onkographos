# DAVIGS

Also called: Decoupling Appearance Variations In GS

## Overview
DAVIGS is a plug-and-play appearance modeling method for Gaussian Splatting that decouples global view-dependent appearance variations (e.g., daylight, ISPs) from local spatial changes (e.g., street lamps) by transforming rendered images at the image level using 3D consistent features [S1]. It mitigates appearance variation-induced floaters and color distortions without compromising rendering speed, distinguishing itself from coupled methods that manipulate Gaussian properties and from simple decoupled methods that lack 3D consistency [S1].

## How it works
DAVIGS operates as a post-processing transformation on the output of a standard differentiable Gaussian rasterizer [S1]. It introduces an appearance module that computes a per-pixel affine transformation matrix based on 3D spatial features and a global view embedding [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Rendered image $I_r \in \mathbb{R}^{H \times W \times 3}$ from the base Gaussian Splatting rasterizer [S1].
    *   Depth map $D \in \mathbb{R}^{H \times W}$ from the base rasterizer (using mean depth) [S1].
    *   Ground truth image $I \in \mathbb{R}^{H \times W \times 3}$ [S1].
    *   Camera parameters for back-projection [S1].
    *   Global appearance embedding $l \in \mathbb{R}^A$ for the current view [S1].
*   **Outputs:**
    *   Transformed image $I_t \in \mathbb{R}^{H \times W \times 3}$ [S1].
    *   Gradients for optimizing the hash grid features, MLP weights, and the appearance embedding $l$ [S1].

### Data Structures
1.  **Multi-resolution Hash Grids $\{G_i\}_{i=0}^{L-1}$:**
    *   $L$ resolution levels [S1].
    *   Each grid $G_i$ stores features of size $F$ per voxel/cell [S1].
    *   Features are retrieved via linear interpolation of corner features at coordinate $x$ [S1].
2.  **Global Appearance Embedding (AE) $l$:**
    *   A vector $l \in \mathbb{R}^A$ shared globally for each view [S1].
3.  **MLP $f$:**
    *   Two hidden layers with widths 128 and 64, respectively [S1].
    *   Input dimension: $RLF + A$ [S1].
    *   Output dimension: 12 [S1].
4.  **Transformation Matrix $M(p)$:**
    *   A $3 \times 4$ matrix ($\mathbb{R}^{3 \times 4}$) representing an affine transformation for each pixel $p$ [S1].

### Numbered Steps
1.  **Render Base Scene:** Perform differentiable rasterization to obtain the rendered color image $I_r$ and the mean depth map $D$ [S1].
2.  **Cell-Based Query Setup:** Divide the image resolution $H \times W$ into non-overlapping cells of size $s \times s$ with step size $s$ [S1]. The default cell size is $s=8$ [S1].
3.  **Compute Cell Centers:** For each cell indexed by $(i, j)$, compute the 2D center position $o_{i,j}$:
    $$ o_{i,j} = \left( \frac{H}{s}i + \frac{s}{2}, \frac{W}{s}j + \frac{s}{2} \right) $$
    [S1]
4.  **Back-Project to 3D:** For each cell $(i, j)$, calculate the average depth $D_{i,j}$ within the cell [S1]. Use $D_{i,j}$ and the camera parameters to back-project $o_{i,j}$ to a 3D coordinate $x_{i,j} \in \mathbb{R}^3$ [S1].
5.  **Query Hash Grids:** For each $x_{i,j}$, query the multi-resolution hash grids $\{G_i\}$ to obtain positional features $\{f_i \in \mathbb{R}^F\}_{i=0}^{L-1}$ by linearly interpolating corner features [S1].
6.  **Concatenate Features:** Concatenate the positional features with the view-dependent appearance embedding $l$ to form the input vector $f$:
    $$ f = f_0 \oplus f_1 \oplus \cdots \oplus f_{L-1} \oplus l $$
    The resulting vector $f \in \mathbb{R}^{RLF + A}$ [S1].
7.  **Compute Transformation Matrix:** Pass $f$ through the MLP $f$ to get output vector $v \in \mathbb{R}^{12}$:
    $$ v = f(f) $$
    Reshape $v$ into an affine transformation matrix $M_{i,j} \in \mathbb{R}^{3 \times 4}$ for the cell [S1].
8.  **Interpolate Pixel Matrices:** For any pixel $p$ in the rendered image, bilinearly interpolate the affine transformation matrices of its neighboring cells to obtain $M(p)$ [S1].
9.  **Apply Affine Transformation:** Transform the original rendered color $I_r(p)$ using $M(p)$ to obtain the transformed color $I_t(p)$:
    $$ I_t(p) = I_r(p)M(p) $$
    where $I_r(p)$ is treated as a $1 \times 3$ row vector $[R, G, B]$ [S1].
10. **Compute Losses:**
    *   Compute L1 loss $L_1(I_t, I)$ and D-SSIM loss $L_{D-SSIM}(I_t, I)$ between the transformed image $I_t$ and the ground truth image $I$ [S1].
    *   Compute identity regularization loss $L_{ID}$ on $M(p)$ to constrain it close to the identity matrix $M_{ID}$:
        $$ L_{ID} = L_1(M_{ID}, M(p)) $$
        where $M_{ID} = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}$ [S1].
11. **Optimize:** Minimize the total loss $L$ with respect to the hash grid features, MLP weights, and the appearance embedding $l$ [S1]. The base 3DGS loss optimizes the Gaussian parameters separately [S1].

### Formulas
**Total Loss:**
$$ L = (1-\lambda_1)L_1(I_t, I) + \lambda_1 L_{D-SSIM}(I_t, I) + \lambda_2 L_{ID} $$
[S1]

**Identity Regularization:**
$$ L_{ID} = L_1(M_{ID}, M(p)) $$
[S1]

**Affine Transformation:**
$$ I_t(p) = I_r(p)M(p) $$
[S1]

### Parameters
*   $\lambda_1$: Balances L1 and D-SSIM losses. Default value is 0.2 [S1].
*   $\lambda_2$: Weight for identity regularization. Follows cosine annealing, warming up linearly from 0 to 0.3 in the first 5k iterations, then decaying to 0.2 [S1].
*   Cell size $s$: Default value is 8 [S1].
*   MLP Hidden Layer Widths: 128 and 64 [S1].
*   Hash Grid Levels $L$: Not given in the sources.
*   Feature Size $F$: Not given in the sources.
*   Appearance Embedding Size $A$: Not given in the sources.

### Edge Cases and Pitfalls
*   **Blotchy Surfaces:** Without the identity regularization term $L_{ID}$, Gaussian primitives tend to adjust their colors to fit appearance variations instead of allowing the appearance model to optimize, causing homogeneous surfaces to become blotchy [S1].
*   **Unpleasant Colors:** The regularization term $L_{ID}$ prevents unpleasant colors by constraining the transformation to be close to the identity transformation [S1].
*   **Optimization Time:** Querying the appearance model for every pixel is time-consuming, which is why the cell-based query approach is used to minimize this overhead [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DAVIGS:
    def __init__(self, num_levels, feature_dim, embedding_dim, cell_size=8):
        self.num_levels = num_levels
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.cell_size = cell_size
        
        # Multi-resolution hash grids
        self.hash_grids = nn.ModuleList([
            nn.Embedding(num_embeddings=2**20, embedding_dim=feature_dim) 
            for _ in range(num_levels)
        ])
        
        # Lightweight MLP: Input (RLF+A) -> 128 -> 64 -> 12
        input_dim = num_levels * feature_dim + embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 12)
        )
        
        self.lambda_1 = 0.2
        
    def query_hash_grids(self, x_3d, hash_grids):
        """
        Query multi-resolution hash grids at 3D coordinates x.
        Standard 3DGS hash grid mapping and linear interpolation [G].
        """
        features = []
        for grid in hash_grids:
            # Hash coordinates to grid indices and gather features [G]
            indices = self._hash_to_indices(x_3d)
            feat = grid(indices)
            features.append(feat)
        return torch.cat(features, dim=-1)

    def _hash_to_indices(self, x_3d):
        # Placeholder for standard hash grid mapping logic [G]
        # Returns integer indices into the embedding tables
        return torch.randint(0, 2**20, (x_3d.shape[0],))

    def get_cell_matrices(self, depth_map, camera_params, appearance_embedding):
        H, W = depth_map.shape
        s = self.cell_size
        C = H // s
        
        i_indices = torch.arange(C)
        j_indices = torch.arange(C)
        ii, jj = torch.meshgrid(i_indices, j_indices, indexing='ij')
        
        x_2d = (H / s * ii + s / 2).float()
        y_2d = (W / s * jj + s / 2).float()
        
        depth_reshaped = depth_map.view(C, s, C, s)
        avg_depth = depth_reshaped.mean(dim=(1, 3))
        
        x_3d = back_project(x_2d, y_2d, avg_depth, camera_params)
        
        x_3d_flat = x_3d.view(-1, 3)
        features = self.query_hash_grids(x_3d_flat, self.hash_grids)
        
        ae_expanded = appearance_embedding.unsqueeze(0).expand(C*C, -1)
        f = torch.cat([features, ae_expanded], dim=-1)
        
        v = self.mlp(f)
        matrices = v.view(C, C, 3, 4)
        
        return matrices

    def forward(self, I_r, D, I_gt, appearance_embedding, camera_params, iteration):
        H, W = I_r.shape[:2]
        s = self.cell_size
        C = H // s
        
        cell_matrices = self.get_cell_matrices(D, camera_params, appearance_embedding)
        
        cell_matrices_flat = cell_matrices.permute(2, 3, 0, 1).flatten(2)
        cell_matrices_flat = cell_matrices_flat.unsqueeze(0)
        
        grid_x = torch.linspace(-1, 1, W).unsqueeze(0).expand(H, -1)
        grid_y = torch.linspace(-1, 1, H).unsqueeze(1).expand(-1, W)
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).unsqueeze(0)
        
        pixel_matrices_flat = F.grid_sample(cell_matrices_flat, grid, align_corners=True)
        pixel_matrices = pixel_matrices_flat.squeeze(0).permute(1, 2, 0).view(H, W, 3, 4)
        
        I_r_expanded = I_r.unsqueeze(-1)
        ones = torch.ones(H, W, 1, 1).to(I_r.device)
        I_r_homogeneous = torch.cat([I_r_expanded, ones], dim=-1)
        
        I_t_homogeneous = torch.matmul(pixel_matrices, I_r_homogeneous)
        I_t = I_t_homogeneous.squeeze(-1)
        
        l1_loss = F.l1_loss(I_t, I_gt)
        dssim_loss = compute_dssim(I_t, I_gt)
        
        M_id = torch.tensor([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0]
        ], device=I_r.device).float()
        
        id_loss = F.l1_loss(pixel_matrices, M_id.unsqueeze(0).unsqueeze(0))
        
        lambda_2 = self.lambda_2_schedule(iteration)
        
        total_loss = (1 - self.lambda_1) * l1_loss + self.lambda_1 * dssim_loss + lambda_2 * id_loss
        
        return I_t, total_loss

    def lambda_2_schedule(self, step):
        warmup_steps = 5000
        start, end, final = 0.0, 0.3, 0.2
        if step < warmup_steps:
            return start + (end - start) * (step / warmup_steps)
        else:
            return final + (end - final) * 0.5 * (1 + torch.cos(torch.tensor(step - warmup_steps) / 10000 * torch.pi))

def back_project(x_2d, y_2d, depth, camera_params):
    fx, fy = camera_params['fx'], camera_params['fy']
    cx, cy = camera_params['cx'], camera_params['cy']
    X = (x_2d - cx) * depth / fx
    Y = (y_2d - cy) * depth / fy
    return torch.stack([X, Y, depth], dim=-1)

def compute_dssim(img1, img2):
    kernel_size = 11
    sigma = 1.5
    C1 = 0.01**2
    C2 = 0.03**2
    
    mu1 = F.avg_pool2d(img1.permute(0, 3, 1, 2), kernel_size, stride=1, padding=kernel_size//2)
    mu2 = F.avg_pool2d(img2.permute(0, 3, 1, 2), kernel_size, stride=1, padding=kernel_size//2)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(img1.permute(0, 3, 1, 2).pow(2), kernel_size, stride=1, padding=kernel_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2.permute(0, 3, 1, 2).pow(2), kernel_size, stride=1, padding=kernel_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(img1.permute(0, 3, 1, 2) * img2.permute(0, 3, 1, 2), kernel_size, stride=1, padding=kernel_size//2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return 1.0 - ssim_map.mean()
```

## Operating characteristics
*   **Time Complexity:** The cell-based query reduces optimization time by computing transformation matrices for cells rather than every pixel [S1].
*   **Memory Complexity:** Requires storing multi-resolution hash grids and an MLP, in addition to standard Gaussian parameters [S1].
*   **Rendering Speed:** Rendering speed is not compromised because the appearance module is discarded after optimization [S1].
*   **Strengths:**
    *   Mitigates floaters and color distortions caused by appearance variations [S1].
    *   Decouples global and local appearance variations [S1].
    *   Ensures 3D consistency across views [S1].
    *   Low optimization time and memory overhead compared to coupled methods [S1].
*   **Limitations:**
    *   Requires rendering a depth map alongside the color image [S1].

## Background
DAVIGS (Decoupling Appearance Variations In GS) was proposed to address the limitations of existing Gaussian Splatting appearance modeling methods, which are either tightly coupled with the rendering process (hindering real-time rendering) or only account for mild global variations (performing poorly in scenes with local light changes) [S1]. It builds on the 3D Gaussian Splatting representation and rendering pipeline [G]. The method was validated on several appearance-variant scenes, demonstrating state-of-the-art rendering quality with minimal training time and memory usage [S1].

## Sources
[S1] Decoupling Appearance Variations with 3D Consistent Features in Gaussian Splatting, https://doi.org/10.1609/aaai.v39i5.32556, fetched 2026-10-30

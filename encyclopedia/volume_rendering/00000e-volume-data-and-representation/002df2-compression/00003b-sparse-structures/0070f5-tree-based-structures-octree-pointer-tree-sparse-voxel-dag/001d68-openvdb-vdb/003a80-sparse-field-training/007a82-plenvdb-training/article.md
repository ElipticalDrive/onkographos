# PlenVDB Training
Also called: Coarse-to-fine VDB training, PlenVDB optimization

## Overview
PlenVDB Training is a sparse field training strategy that replaces the dense voxel grid of DVGO with an OpenVDB structure to represent radiance fields, enabling memory-efficient optimization and rendering [S1, unofficial]. It distinguishes itself from dense-grid methods by explicitly managing sparsity through voxel inactivation during fine training, while maintaining the coarse-to-fine optimization pipeline and trilinear interpolation capabilities of its predecessors [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of training images with known camera poses; initial coarse bounding box $[B_{min}^c, B_{max}^c]$ extracted from the training dataset [S1, unofficial].
*   **Output:** Optimized `DensityVDB`, `ColorVDB`, and associated optimizer state in `OptVDB` [S1, unofficial].

**Data Structures**
The method relies on three primary VDB structures, all initialized as dense grids within their respective bounding boxes:
1.  **DensityVDB:** Stores scalar density values $\sigma \in \mathbb{R}$ [S1, unofficial].
2.  **ColorVDB:** Stores color feature vectors $\mathbf{c} \in \mathbb{R}^{3 \times n}$ [S1, unofficial]. The feature dimension is $n=4$, resulting in a 12-dimensional vector per voxel [S1, unofficial].
3.  **GradVDB:** Stores gradients $\nabla$ for back-propagation, matching the size and layout of the data VDBs [S1, unofficial].
4.  **OptVDB:** Stores Adam optimizer state parameters (momentum and variance) for each voxel, matching the size of the data VDBs [S1, unofficial].

**Numbered Steps**

1.  **Initialization:**
    Create `DensityVDB` and `ColorVDB` with a large bounding box $[B_{min}^c, B_{max}^c]$ extracted from the training dataset [S1, unofficial]. Create `GradVDB` and `OptVDB` with identical dimensions [S1, unofficial]. Initialize all voxels in these VDBs as active (dense) [S1, unofficial].

2.  **Coarse Stage Setup:**
    Define the coarse bounding box $[B_{min}^c, B_{max}^c]$ [S1, unofficial]. This box is sufficiently large to encompass the entire scene of interest [S1, unofficial].

3.  **Coarse Training:**
    Iterate through epochs. For each epoch:
    a. Cast rays from camera positions and sample points within $[B_{min}^c, B_{max}^c]$ [S1, unofficial].
    b. Perform forward pass (see below).
    c. Perform backward pass (see below).
    d. After coarse training, extract a tighter bounding box $[B_{min}^f, B_{max}^f]$ based on the active voxels or scene extent identified during the coarse stage [S1, unofficial].

4.  **Fine Stage Setup:**
    Restrict the optimization domain to the tighter bounding box $[B_{min}^f, B_{max}^f]$ [S1, unofficial]. Voxels outside this box are effectively ignored or treated as background [S1, unofficial].

5.  **Fine Training:**
    Iterate through epochs within the fine bounding box [S1, unofficial].
    a. Cast rays and sample points within $[B_{min}^f, B_{max}^f]$ [S1, unofficial].
    b. Perform forward pass.
    c. Perform backward pass.
    d. **Sparsification:** During fine training, voxels with density $\sigma$ below the fine threshold $\tau_f$ are inactivated [S1, unofficial]. This gradually increases the sparsity of the volume [S1, unofficial].

6.  **Forward Pass:**
    Given a batch of $N$ coordinates $\{(x_i, y_i, z_i)\}_{i=1}^N$:
    a. Query `DensityVDB` and `ColorVDB` at each coordinate [S1, unofficial].
    b. Use trilinear interpolation to compute values from the eight neighboring voxels [S1, unofficial].
    c. If a coordinate lies outside the current bounding box, return background values: $\sigma = 0$ and $\mathbf{c} = \mathbf{0}$ [S1, unofficial].
    d. Perform volume rendering using the sampled $\sigma_i$ and $\mathbf{c}_i$ to compute rendered colors [S1, unofficial].
    e. Calculate the loss function (e.g., MSE against ground truth images) [S1, unofficial].

7.  **Backward Pass:**
    a. Compute gradients of the loss with respect to the VDB values [S1, unofficial].
    b. Store these gradients in `GradVDB` [S1, unofficial].
    c. Pass `GradVDB` to `OptVDB` [S1, unofficial]. The `OptVDB` maintains the Adam optimizer state (first and second moments) for each voxel [S1, unofficial].
    d. Update `DensityVDB` and `ColorVDB` using the optimizer parameters guided by `OptVDB` [S1, unofficial].

**Formulas**
*   **Trilinear Interpolation:** For a coordinate $\mathbf{x}$, the value $V(\mathbf{x})$ is computed from the 8 surrounding voxel values $V_{ijk}$ using standard trilinear weights based on the fractional part of $\mathbf{x}$ [G].
*   **Volume Rendering:** Standard differentiable volume rendering equation is applied to the sampled $\sigma$ and $\mathbf{c}$ along rays: $C = \sum_{i=1}^{N_{valid}} T_i \alpha_i \mathbf{c}_i$, where $\alpha_i = 1 - e^{-\sigma_i \Delta t}$ and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G].
*   **Adam Update:**
    $$ m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t $$
    $$ v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 $$
    $$ \hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} $$
    $$ \theta_{t+1} = \theta_t - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} $$
    Where $g_t$ is the gradient from `GradVDB`, $\theta$ is the value in `DensityVDB` or `ColorVDB`, and $\alpha$ is the learning rate [G].

**Parameters**
*   **Color feature dimension:** $n=4$ (12-dimensional color feature vector) [S1, unofficial].
*   **Density threshold ($\tau$):** $10^{-7}$ for coarse training; $10^{-4}$ for fine training [S1, unofficial].
*   **Step size ($\Delta t$):** Set to half of the voxel size to ensure the nearest neighbor of the next query changes, aiding in exploration [S1, unofficial].
*   **Adam Optimizer:** $\beta_1=0.9$, $\beta_2=0.99$, $\epsilon=10^{-8}$ [S1, unofficial].
*   **Learning Rates:** Base learning rate $\alpha = 0.1$ for all voxel grids; $\alpha = 10^{-3}$ for the shallow MLP [S1, unofficial].
*   **Batch Size:** 8,192 rays per batch for both coarse and fine training [S1, unofficial].
*   **MLP Architecture:** A shallow MLP with two hidden layers of 128 channels maps the 12-dimensional color feature vector to RGB output [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class VDBGrid:
    """Simple dense grid representation for pseudocode."""
    def __init__(self, min_coord, max_coord, voxel_size, channels=1):
        self.min_coord = min_coord
        self.max_coord = max_coord
        self.voxel_size = voxel_size
        self.channels = channels
        self.dim = tuple(math.ceil((max_coord[i] - min_coord[i]) / voxel_size) for i in range(3))
        self.data = [[[ [0.0]*channels for _ in range(self.dim[2]) ] for _ in range(self.dim[1]) ] for _ in range(self.dim[0])]
        self.active = [[[ True for _ in range(self.dim[2]) ] for _ in range(self.dim[1]) ] for _ in range(self.dim[0])]

    def _idx(self, x, y, z):
        return (int((x - self.min_coord[0]) / self.voxel_size),
                int((y - self.min_coord[1]) / self.voxel_size),
                int((z - self.min_coord[2]) / self.voxel_size))

    def is_in_bounds(self, x, y, z):
        ix, iy, iz = self._idx(x, y, z)
        return 0 <= ix < self.dim[0] and 0 <= iy < self.dim[1] and 0 <= iz < self.dim[2]

    def query(self, x, y, z):
        if not self.is_in_bounds(x, y, z):
            return [0.0] * self.channels
        ix, iy, iz = self._idx(x, y, z)
        fx = (x - self.min_coord[0]) / self.voxel_size - ix
        fy = (y - self.min_coord[1]) / self.voxel_size - iy
        fz = (z - self.min_coord[2]) / self.voxel_size - iz

        def get_val(dx, dy, dz):
            nx, ny, nz = ix + dx, iy + dy, iz + dz
            if 0 <= nx < self.dim[0] and 0 <= ny < self.dim[1] and 0 <= nz < self.dim[2]:
                return self.data[nx][ny][nz]
            return [0.0] * self.channels

        v000 = get_val(0, 0, 0)
        v100 = get_val(1, 0, 0)
        v010 = get_val(0, 1, 0)
        v110 = get_val(1, 1, 0)
        v001 = get_val(0, 0, 1)
        v101 = get_val(1, 0, 1)
        v011 = get_val(0, 1, 1)
        v111 = get_val(1, 1, 1)

        def lerp(a, b, t):
            return [a[c] + t * (b[c] - a[c]) for c in range(len(a))]

        c00 = lerp(v000, v100, fx)
        c10 = lerp(v010, v110, fx)
        c01 = lerp(v001, v101, fx)
        c11 = lerp(v011, v111, fx)
        c0 = lerp(c00, c10, fy)
        c1 = lerp(c01, c11, fy)
        return lerp(c0, c1, fz)

    def inactivate_below(self, threshold):
        for i in range(self.dim[0]):
            for j in range(self.dim[1]):
                for k in range(self.dim[2]):
                    if self.active[i][j][k] and self.data[i][j][k][0] < threshold:
                        self.active[i][j][k] = False

def volume_render(sigmas, colors, dt):
    alphas = [1.0 - math.exp(-s * dt) for s in sigmas]
    transmittances = []
    T = 1.0
    for a in alphas:
        transmittances.append(T)
        T *= (1.0 - a)
    rendered = [0.0, 0.0, 0.0]
    for i in range(len(sigmas)):
        for c in range(3):
            rendered[c] += transmittances[i] * alphas[i] * colors[i][c]
    return rendered

def train_plenvdb(training_data, coarse_box, fine_box, voxel_size, coarse_epochs, fine_epochs):
    # 1. Initialization
    density_vdb = VDBGrid(coarse_box.min, coarse_box.max, voxel_size, channels=1)
    color_vdb = VDBGrid(coarse_box.min, coarse_box.max, voxel_size, channels=12)
    grad_vdb = VDBGrid(coarse_box.min, coarse_box.max, voxel_size, channels=13)
    opt_vdb = VDBGrid(coarse_box.min, coarse_box.max, voxel_size, channels=2) # Stores [m, v] for Adam

    lr_voxel = 0.1
    beta1, beta2, eps = 0.9, 0.99, 1e-8
    opt_step = 0

    # 2. Coarse Stage
    for epoch in range(coarse_epochs):
        # Cast rays from camera positions and sample points within coarse_box [G]
        batch_coords = [] 
        sigmas, colors = [], []
        for x, y, z in batch_coords:
            sigmas.append(density_vdb.query(x, y, z)[0])
            colors.append(color_vdb.query(x, y, z))
        rendered = [volume_render([s], [c], voxel_size * 0.5) for s, c in zip(sigmas, colors)]
        loss = sum((r[i] - gt[i])**2 for r, gt in zip(rendered, training_data.ground_truth) for i in range(3))
        # Compute gradients of loss w.r.t. VDB values and store in grad_vdb [G]
        update_adam(density_vdb, color_vdb, grad_vdb, opt_vdb, lr_voxel, beta1, beta2, eps, opt_step)
        opt_step += 1
        density_vdb.inactivate_below(1e-7)

    # 3. Extract Fine Box
    # Extract tighter bounding box [B_min^f, B_max^f] based on active voxels [G]
    fine_box = None 

    # 4. Fine Stage
    for epoch in range(fine_epochs):
        # Cast rays and sample points within fine_box [G]
        batch_coords = []
        sigmas, colors = [], []
        for x, y, z in batch_coords:
            sigmas.append(density_vdb.query(x, y, z)[0])
            colors.append(color_vdb.query(x, y, z))
        rendered = [volume_render([s], [c], voxel_size * 0.5) for s, c in zip(sigmas, colors)]
        loss = sum((r[i] - gt[i])**2 for r, gt in zip(rendered, training_data.ground_truth) for i in range(3))
        # Compute gradients of loss w.r.t. VDB values and store in grad_vdb [G]
        update_adam(density_vdb, color_vdb, grad_vdb, opt_vdb, lr_voxel, beta1, beta2, eps, opt_step)
        opt_step += 1
        density_vdb.inactivate_below(1e-4)

def update_adam(density_vdb, color_vdb, grad_vdb, opt_vdb, lr, beta1, beta2, eps, t):
    for i in range(density_vdb.dim[0]):
        for j in range(density_vdb.dim[1]):
            for k in range(density_vdb.dim[2]):
                if not density_vdb.active[i][j][k]: continue
                # Update density
                g = grad_vdb.data[i][j][k][0]
                m = opt_vdb.data[i][j][k][0]
                v = opt_vdb.data[i][j][k][1]
                m = beta1 * m + (1 - beta1) * g
                v = beta2 * v + (1 - beta2) * g**2
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                new_val = density_vdb.data[i][j][k][0] - lr * m_hat / (math.sqrt(v_hat) + eps)
                density_vdb.data[i][j][k][0] = new_val
                opt_vdb.data[i][j][k][0] = m
                opt_vdb.data[i][j][k][1] = v
                # Update color (12 channels, identical Adam logic)
                for c in range(12):
                    g_c = grad_vdb.data[i][j][k][c+1]
                    m_c = opt_vdb.data[i][j][k][c+1]
                    v_c = opt_vdb.data[i][j][k][c+13]
                    m_c = beta1 * m_c + (1 - beta1) * g_c
                    v_c = beta2 * v_c + (1 - beta2) * g_c**2
                    m_hat_c = m_c / (1 - beta1**t)
                    v_hat_c = v_c / (1 - beta2**t)
                    new_val_c = color_vdb.data[i][j][k][c] - lr * m_hat_c / (math.sqrt(v_hat_c) + eps)
                    color_vdb.data[i][j][k][c] = new_val_c
                    opt_vdb.data[i][j][k][c+1] = m_c
                    opt_vdb.data[i][j][k][c+13] = v_c
```

**Edge Cases and Pitfalls**
*   **Out-of-Bounds Coordinates:** Coordinates outside the current bounding box must explicitly return zero values for density and color to prevent artifacts [S1, unofficial].
*   **Step Size:** The step size $\Delta t$ must be set to half the voxel size to ensure sufficient sampling variation between queries [S1, unofficial].
*   **Threshold Values:** The density threshold is strictly lower during coarse training ($10^{-7}$) than during fine training ($10^{-4}$), meaning sparsification is more aggressive in the fine stage [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Comparable to dense-grid methods like DVGO and Plenoxels per iteration, as the core operations (trilinear interpolation, volume rendering) remain similar [S1, unofficial].
*   **Memory Complexity:** Significantly reduced compared to dense grids due to sparsity. Voxels are inactivated during fine training, reducing memory footprint [S1, unofficial].
*   **Measured Performance:** On a single Tesla V100 GPU, PlenVDB achieves comparable training speed to DVGO and Plenoxels while offering better memory efficiency [S1, unofficial].
*   **Strengths:** Memory efficiency, fast training speed, compatibility with existing VDB infrastructure [S1, unofficial].
*   **Limitations:** Requires careful tuning of bounding boxes and thresholds [S1, unofficial].

## Background
PlenVDB was introduced in 2023 by Yan et al. as a memory-efficient alternative to dense-grid radiance fields like DVGO [S1, unofficial]. The method builds on the coarse-to-fine training strategy of DVGO but replaces the dense grid with a sparse VDB structure to exploit scene sparsity [S1, unofficial].

## Sources
[S1] PlenVDB: Memory Efficient VDB-Based Radiance Fields for Fast Training and Rendering, https://openaccess.thecvf.com/content/CVPR2023/html/Yan_PlenVDB_Memory_Efficient_VDB-Based_Radiance_Fields_for_Fast_Training_and_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)

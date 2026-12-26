# Optimal Transport Loss

Also called: OT Loss, Optimal Transport Loss for Differentiable Rendering, Optimal Transport based Loss Function, Sinkhorn Divergences Loss

## Overview
Optimal Transport Loss is a data consistency method that replaces pixel-wise losses (e.g., L1, L2) with a global transportation cost to capture long-range correspondences between a rendered image and a target image [S1, S2]. It combines 3D color and 2D position into a 5D space to find target paths for rendered and target images, addressing sparse gradients from color-only losses [S2].

## How it works
**Inputs:**
*   Rendered image $I$ (dimensions $H \times W$) [S1].
*   Target reference image $I_{ref}$ (dimensions $H \times W$) [S1].
*   Scene parameters $\theta$ (e.g., camera pose, geometry parameters) [S1].
*   Optional: Foreground mask for $I_{ref}$ [S1].

**Outputs:**
*   Scalar loss value $L$ [S1].
*   Gradients $\frac{\partial L}{\partial \theta}$ for backpropagation [S1].

**Data Structures:**
*   **Pixel List:** A list of $N$ pixels from $I$ and $M$ pixels from $I_{ref}$ [S1]. In the standard formulation, $N=M=H \times W$ [S1]. Each pixel $k$ is represented by a 5D feature vector combining its screen-space position and color:
    $$ f_k = [p_k, c_k] \in \mathbb{R}^5 $$
    where $p_k = (x_k, y_k)$ is the 2D screen coordinate and $c_k = (R_k, G_k, B_k)$ is the 3D color value [S1].
*   **Transportation Matrix $T$:** An $N \times M$ matrix where $T_{ij}$ represents the amount of mass transported from pixel $i$ in $I$ to pixel $j$ in $I_{ref}$ [S1].

**Steps:**
1.  **Feature Extraction:** For every pixel $i$ in the rendered image $I$ and $j$ in the target image $I_{ref}$, extract the 5D feature vectors $f_i$ and $f_j$ [S1, S2].
2.  **Cost Matrix Computation:** Compute the unit transportation cost $c(i,j)$ between pixel $i$ and pixel $j$ using a weighted combination of color distance and spatial distance [S1]:
    $$ c(i,j) = \lambda \| c_i - I_{ref}(p_j) \|_2^2 + (1 - \lambda) \| p_i - p_j \|_2^2 $$
    where:
    *   $c_i = I(p_i)$ is the color at pixel $i$ [S1].
    *   $I_{ref}(p_j)$ is the color at pixel $j$ in the target image [S1].
    *   $p_i, p_j$ are the 2D screen coordinates [S1].
    *   $\lambda$ is a balancing weight controlling the relative contributions between color and position (typical value: 0.5) [S1].
3.  **Optimal Transport Solution:** Solve for the transportation matrix $T$ that minimizes the total cost subject to marginal constraints [S1]:
    $$ \min_{T} \sum_{i,j=1}^{N,M} T_{ij} c(i,j) $$
    subject to:
    $$ \sum_{j=1}^M T_{ij} = x_i \quad \forall i $$
    $$ \sum_{i=1}^N T_{ij} = y_j \quad \forall j $$
    where $x_i$ and $y_j$ are the source and target masses [S1]. In the standard equal-pixel case, $x_i = 1$ and $y_j = 1$ for all $i,j$ [S1].
    *   **Approximation:** The exact solution is computationally expensive [S1]. Use the Sinkhorn divergence algorithm for an efficient, differentiable approximation [S1].
    *   **Parameter:** The Sinkhorn entropy regularization parameter $\epsilon$ controls accuracy [S1]. Smaller values of $\epsilon$ lead to higher accuracy [S1]. Typical value: $\epsilon = 0.01$ [S1].
4.  **Gradient Computation (Fixed Matching):** Once $T$ is computed, treat it as fixed for the backward pass to compute gradients with respect to the pixel features (color $c_k$ and position $p_k$) of the point proxies in the rendered image [S1]:
    $$ \frac{\partial L}{\partial c_k} = \sum_{j} T_{kj} \frac{\partial c(k,j)}{\partial c_k} $$
    $$ \frac{\partial L}{\partial p_k} = \sum_{j} T_{kj} \frac{\partial c(k,j)}{\partial p_k} $$
    The derivative of the cost term $\| c_i - I_{ref}(p_j) \|_2^2$ with respect to $c_i$ is $2(c_i - I_{ref}(p_j))$ [S1].
5.  **Chain Rule to Scene Parameters:** Propagate gradients from pixel features to scene parameters $\theta$ using the differentiable renderer's RGBXY derivatives [S1]:
    $$ \frac{\partial L}{\partial \theta} = \sum_{k=1}^N \left( \frac{\partial L}{\partial c_k} \frac{D c_k}{D \theta} + \frac{\partial L}{\partial p_k} \frac{\partial p_k}{\partial \theta} \right) $$
    Here, $\frac{D c_k}{D \theta}$ and $\frac{\partial p_k}{\partial \theta}$ are the standard differentiable rendering derivatives (RGB and XY) provided by the renderer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def optimal_transport_loss(rendered_image, target_image, lambda_weight=0.5, epsilon=0.01, max_iter=100):
    # Flatten images to pixel lists
    H, W = rendered_image.shape[:2]
    N = H * W
    colors_rendered = [list(rendered_image[y, x]) for y in range(H) for x in range(W)]
    colors_target = [list(target_image[y, x]) for y in range(H) for x in range(W)]

    # Generate screen coordinates
    positions_rendered = [[x, y] for y in range(H) for x in range(W)]
    positions_target = [[x, y] for y in range(H) for x in range(W)]

    # Compute cost matrix C [N, N]
    # c(i,j) = lambda * ||c_i - c_j||^2 + (1 - lambda) * ||p_i - p_j||^2
    cost_matrix = []
    for i in range(N):
        row = []
        for j in range(N):
            color_diff = [colors_rendered[i][k] - colors_target[j][k] for k in range(3)]
            color_dist_sq = sum(d*d for d in color_diff)
            pos_diff = [positions_rendered[i][k] - positions_target[j][k] for k in range(2)]
            pos_dist_sq = sum(d*d for d in pos_diff)
            row.append(lambda_weight * color_dist_sq + (1 - lambda_weight) * pos_dist_sq)
        cost_matrix.append(row)

    # Sinkhorn iteration to approximate optimal transport matrix T
    # Marginals are uniform with mass 1 per pixel: a = [1]*N, b = [1]*N
    a = [1.0] * N
    b = [1.0] * N
    # Kernel matrix K = exp(-C / epsilon)
    K = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            K[i][j] = math.exp(-cost_matrix[i][j] / epsilon)

    u = [1.0] * N
    for _ in range(max_iter):
        # v = b / (K^T @ u)
        v = [0.0] * N
        for j in range(N):
            s = 0.0
            for i in range(N):
                s += K[i][j] * u[i]
            v[j] = b[j] / s if s != 0 else 0.0
        # u = a / (K @ v)
        for i in range(N):
            s = 0.0
            for j in range(N):
                s += K[i][j] * v[j]
            u[i] = a[i] / s if s != 0 else 0.0

    # Coupling matrix T = diag(u) @ K @ diag(v)
    T = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            T[i][j] = u[i] * K[i][j] * v[j]

    # Compute loss L = sum(T * C)
    L = 0.0
    for i in range(N):
        for j in range(N):
            L += T[i][j] * cost_matrix[i][j]

    # Compute gradients w.r.t rendered colors and positions
    # dL/dc_i = sum_j T_ij * 2 * lambda * (c_i - c_j)
    # dL/dp_i = sum_j T_ij * 2 * (1 - lambda) * (p_i - p_j)
    grad_colors = [[0.0, 0.0, 0.0] for _ in range(N)]
    grad_positions = [[0.0, 0.0] for _ in range(N)]

    for i in range(N):
        sum_T_i = sum(T[i])
        weighted_c_target = [0.0, 0.0, 0.0]
        weighted_p_target = [0.0, 0.0]
        for j in range(N):
            weighted_c_target[0] += T[i][j] * colors_target[j][0]
            weighted_c_target[1] += T[i][j] * colors_target[j][1]
            weighted_c_target[2] += T[i][j] * colors_target[j][2]
            weighted_p_target[0] += T[i][j] * positions_target[j][0]
            weighted_p_target[1] += T[i][j] * positions_target[j][1]

        grad_colors[i][0] = 2 * lambda_weight * (sum_T_i * colors_rendered[i][0] - weighted_c_target[0])
        grad_colors[i][1] = 2 * lambda_weight * (sum_T_i * colors_rendered[i][1] - weighted_c_target[1])
        grad_colors[i][2] = 2 * lambda_weight * (sum_T_i * colors_rendered[i][2] - weighted_c_target[2])

        grad_positions[i][0] = 2 * (1 - lambda_weight) * (sum_T_i * positions_rendered[i][0] - weighted_p_target[0])
        grad_positions[i][1] = 2 * (1 - lambda_weight) * (sum_T_i * positions_rendered[i][1] - weighted_p_target[1])

    # Return loss and gradients for backpropagation through the differentiable renderer
    # The renderer provides D c_k / D theta and partial p_k / partial theta
    # which are combined with grad_colors and grad_positions via the chain rule [S1]
    return L, grad_colors, grad_positions
```

**Edge Cases and Pitfalls:**
*   **Background Pixels:** Pixels not covering any geometry (background) are not associated with point proxies [S1]. They do not contribute to final gradients because they have no scene parameters $\theta$ to update [S1]. If a foreground mask is provided, background pixels should be excluded from the OT computation to avoid wasting computation on irrelevant pixels [S1].
*   **Antialiased Pixels:** Pixels at object boundaries may be partially covered by multiple triangles [S1]. The method associates such pixels with a single underlying geometric point (the one hit by the pixel center) to avoid complexity [S1]. This works well because gradients are dominated by interior points rather than boundaries [S1].
*   **Precision:** The Sinkhorn approximation introduces error controlled by $\epsilon$ [S1]. Smaller values of $\epsilon$ lead to higher accuracy [S1].
*   **Memory:** The cost matrix is $N \times M$ [S1]. For high-resolution images, this can be memory-intensive [S1].

## Subtopics

### [Rendering as Optimal Transport](9655-rendering-as-optimal-transport.md)
This variant formulates volume rendering as an optimal transport problem in phase space, treating the renderer as a transport map that moves a source distribution of primitives to per-view pixel marginals. It sets itself apart from standard rasterization by defining rendering as a conditional expectation of a joint coupling measure, allowing the entire representation formation process to be viewed as minimizing a transport cost subject to a complexity constraint.

## Operating characteristics
*   **Time Complexity:** The time complexity of the approximated optimal transport algorithm (Sinkhorn) is $O(NM)$, where $N, M$ are the total pixel amounts in the two images [S1].
*   **Measured Performance:** On an NVIDIA RTX 3090 GPU:
    *   128x128 images: ~0.05 seconds [S1].
    *   256x256 images: 0.43 seconds [S1].
    *   512x512 images: 5.72 seconds [S1].
*   **Strengths:** Captures global and long-range correspondences, overcoming the sparse gradient problem of pixel-wise losses (L1/L2) when the rendered image is misaligned with the target [S1, S2]. Provides dense gradients for optimization [S2].
*   **Limitations:** Computationally more expensive than pixel-wise losses [S1]. Implemented on top of differentiable renderers to compute RGBXY derivatives [S1].
*   **When to Use:** Use when color-only losses yield sparse gradients due to misalignment, as it provides dense gradients by incorporating positional information [S1, S2]. Useful for geometry optimization where color-only losses provide insufficient gradient signals [S2].
*   **When Not to Use:** Use when computational resources are extremely limited and high resolution is required, or when the initial alignment is already very good and local photometric consistency is sufficient [S1].

## Background
The Optimal Transport Loss for differentiable rendering was introduced by Jiankai Xing, Fujun Luan, Ling-Qi Yan, Xuejun Hu, Houde Qian, and Kun Xu in their 2022 paper "Differentiable Rendering Using RGBXY Derivatives and Optimal Transport" [S1]. The method addresses the limitation of standard L1/L2 losses in differentiable rendering, which often result in sparse and local gradients that fail to guide optimization when the rendered image is significantly misaligned with the target [S1, S2]. The authors proposed combining 3D color and 2D position into a 5D space to find target paths for rendered and target images, thereby providing dense gradients for optimization [S2]. The implementation leverages the GPU-accelerated Sinkhorn divergence algorithm by Feydy et al. [2019] for efficient approximation [S1].

## Sources
[S1] Differentiable Rendering Using RGBXY Derivatives and Optimal Transport, https://doi.org/10.1145/3550454.3555479, fetched 2026-10-27
[S2] 基于物理的可微渲染综述, https://www.cjig.cn/zh/article/doi/10.11834/jig.230715/, fetched 2026-10-30

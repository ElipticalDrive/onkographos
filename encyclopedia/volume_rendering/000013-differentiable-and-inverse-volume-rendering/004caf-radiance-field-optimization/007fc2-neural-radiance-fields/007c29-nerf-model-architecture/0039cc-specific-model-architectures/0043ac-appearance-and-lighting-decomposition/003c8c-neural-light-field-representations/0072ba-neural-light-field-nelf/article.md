# Neural Light Field (NeLF)

Also called: Implicit Neural Light Field, LFN, Light Field Network with Local Ray Conditioning

## Overview
Neural Light Field (NeLF) is a scene representation method that maps camera rays directly to RGB color values, bypassing the volumetric density and alpha-composition steps required by Neural Radiance Fields (NeRF) [S1, S2, S5]. Unlike NeRF, which requires multiple forward passes per ray for volume rendering, NeLF achieves rendering with a single network evaluation per ray, enabling orders-of-magnitude faster inference [S1][S3, unofficial][S5]. This speed comes at the cost of multiview consistency, which is not inherent to the ray-parameterized representation and must be enforced through supervision or training data [S3, unofficial]. It differs from siblings like [Progressively-connected Light Field Network (ProLiF) Architecture](17211-progressively-connected-light-field-network-prolif-architect.md) by using a single deep residual MLP trained via distillation rather than progressive connections.

## How it works
NeLF replaces the 5D mapping of NeRF (spatial location $\mathbf{x} \in \mathbb{R}^3$ and viewing direction angles $(\theta, \phi)$) with a mapping from the oriented ray to the final pixel color [S5]. Two primary approaches exist in the literature: local ray conditioning with feature volumes [S1] and direct coordinate concatenation with distillation [S5].

### Inputs and Outputs
*   **Input:** A camera ray parameterized by its origin $\mathbf{o} = (x_o, y_o, z_o)$ and direction $\mathbf{d} = (x_d, y_d, z_d)$ [S5]. Theoretically, the network maps a 4D oriented ray to 3D RGB ($G_\phi: \mathbb{R}^4 \to \mathbb{R}^3$) [S5]. While the theoretical mapping is a 4D oriented ray to 3D RGB, the R2L implementation concatenates the spatial coordinates of $K$ sampled points along the ray into a $3K$-dimensional vector [S5].
*   **Output:** The final RGB color $\mathbf{c} = (r, g, b)$ for the pixel corresponding to that ray [S5].

### Data Structures
1.  **Ray Representation:**
    *   **Approach A (Local Conditioning):** Uses Plücker coordinates or a local conditioning vector $r_{u,v}$ to ensure unique ray encoding when the origin moves [S1]. The ray is associated with a feature vector $F_{u,v}$ derived from a convolutional feature volume [S1].
    *   **Approach B (Coordinate Concatenation):** Concatenates the spatial coordinates of $K$ sampled points along the ray to form a $3K$-dimensional input vector [S5]. $K=16$ is a typical value [S5].
2.  **Network Architecture:**
    *   A deep Multi-Layer Perceptron (MLP) $G_\phi$ [S5].
    *   Configurations include W256D88 (12M FLOPs) and W181D88 (6M FLOPs), where W is width and D is depth [S5].
    *   The network utilizes extensive residual blocks to enable training of the deep architecture [S5].
3.  **Feature Volume (Approach A only):**
    *   A convolutional feature volume with depth $D=32$ and channels $C=32$ [S1].
    *   Rendered at low resolution $H_V \times W_V$ and upsampled to final resolution $H \times W$ via two successive 2D convolutions and upsampling [S1].

### Algorithm Steps
The R2L variant uses knowledge distillation from a NeRF teacher [S5].

1.  **Teacher Generation (Distillation Setup):**
    *   Train a standard NeRF teacher model $F_{\Theta^*}$ on the input images [S5].
    *   Define a viewing bounding box inferred from training camera poses [S5].
    *   Sample ray origins $\mathbf{o}$ and directions $\mathbf{d}$ uniformly from this box:
        $$
        \begin{aligned}
        x_o &\sim U(x_{o,\min}, x_{o,\max}), & x_d &\sim U(x_{d,\min}, x_{d,\max}) \\
        y_o &\sim U(y_{o,\min}, y_{o,\max}), & y_d &\sim U(y_{d,\min}, y_{d,\max}) \\
        z_o &\sim U(z_{o,\min}, z_{o,\max}), & z_d &\sim U(z_{d,\min}, z_{d,\max})
        \end{aligned}
        $$
    *   Query the teacher NeRF to generate pseudo-target RGB values $(\hat{r}, \hat{g}, \hat{b})$ [S5].

2.  **Ray Sampling for Input Representation:**
    *   For each ray, sample $K$ points (e.g., $K=16$) [S5].
    *   **Training:** Use stratified sampling along the ray to prevent overfitting to specific point locations [S5].
    *   **Inference:** Use evenly spaced points along the ray [S5].
    *   Concatenate the 3D coordinates of these $K$ points to form the input vector $\mathbf{x}_{in} \in \mathbb{R}^{3K}$ [S5].

3.  **NeLF Training:**
    *   Optimize the NeLF network $G_\phi$ using Mean Squared Error (MSE) loss between the network output and the teacher's pseudo-target:
        $$
        L = \text{MSE}(G_\phi(\mathbf{x}_{in}), (\hat{r}, \hat{g}, \hat{b}))
        $$
    *   **Hard Example Mining:** Maintain a pool of hard examples (rays with high loss) [S5]. In each iteration, sort batch losses, add the top $r$% (e.g., $r=0.2$) to the pool, and randomly sample $r$% from the pool to augment the batch [S5].
    *   **Optimization:** Use Adam optimizer. Typical learning rate: $5 \times 10^{-4}$ (decayed) [S5]. Batch size: 98,304 rays [S5]. Iterations: 1,000k [S5].

4.  **Rendering (Inference):**
    *   For each pixel, construct the ray from the camera pose [S5].
    *   Sample $K$ points along the ray (evenly spaced) [S5].
    *   Concatenate coordinates to form input $\mathbf{x}_{in}$ [S5].
    *   Pass the $3K$-dimensional coordinate vector through $G_\phi$ to get RGB color directly [S5].
    *   No volume rendering integration is performed [S5].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_stratified(k_points, batch_size):
    """Generate stratified samples in [0, 1] for training."""
    samples = []
    for _ in range(batch_size):
        segment = []
        for i in range(k_points):
            jitter = random.random() / k_points
            segment.append(jitter + i / k_points)
        samples.append(segment)
    return samples

def sample_linear(k_points):
    """Generate evenly spaced samples in [0, 1] for inference."""
    return [[i / (k_points - 1) for i in range(k_points)]]

def interpolate_points(ray_origins, ray_directions, t_values, near, far):
    """Compute 3D points along rays given normalized t in [0, 1]."""
    points = []
    for o, d in zip(ray_origins, ray_directions):
        segment_points = []
        for t in t_values:
            scale = t * (far - near)
            segment_points.append([
                o[0] + d[0] * scale,
                o[1] + d[1] * scale,
                o[2] + d[2] * scale
            ])
        points.append(segment_points)
    return points

class ResidualBlock:
    def __init__(self, width):
        self.width = width
        self.weights1 = [[random.gauss(0, 1/math.sqrt(width)) for _ in range(width)] for _ in range(width)]
        self.bias1 = [0.0] * width
        self.weights2 = [[random.gauss(0, 1/math.sqrt(width)) for _ in range(width)] for _ in range(width)]
        self.bias2 = [0.0] * width

    def forward(self, x):
        h = [sum(a*b for a,b in zip(x, w)) + b for w, b in zip(self.weights1, self.bias1)]
        h = [max(0.0, v) for v in h]
        out = [sum(a*b for a,b in zip(h, w)) + b for w, b in zip(self.weights2, self.bias2)]
        return [a + b for a, b in zip(out, x)]

class NeLF:
    def __init__(self, width=256, depth=88, k_points=16):
        self.k_points = k_points
        self.width = width
        self.depth = depth
        self.input_proj = [[random.gauss(0, 1/math.sqrt(3*k_points)) for _ in range(3*k_points)] for _ in range(width)]
        self.input_bias = [0.0] * width
        self.residuals = [ResidualBlock(width) for _ in range(depth)]
        self.output_proj = [[random.gauss(0, 1/math.sqrt(width)) for _ in range(width)] for _ in range(3)]
        self.output_bias = [0.0] * 3

    def forward(self, ray_origins, ray_directions, near, far, train_mode=False):
        t_values = sample_stratified(self.k_points, len(ray_origins)) if train_mode else sample_linear(self.k_points)
        points = interpolate_points(ray_origins, ray_directions, t_values, near, far)
        input_vec = [coord for point in points for coord in point]
        input_vec = input_vec[:len(ray_origins) * 3 * self.k_points]
        
        h = [sum(a*b for a,b in zip(input_vec[i*3*self.k_points:(i+1)*3*self.k_points], w)) + b 
             for i, w, b in enumerate(self.input_proj, 0) for b in [self.input_bias[0]]]
        h = [max(0.0, v) for v in h]
        
        for block in self.residuals:
            h = block.forward(h)
            
        out = [sum(a*b for a,b in zip(h, w)) + b for w, b in zip(self.output_proj, self.output_bias)]
        return out
```

### Parameters
*   **Network Width/Depth:** W256D88 (12M FLOPs) or W181D88 (6M FLOPs) [S5].
*   **K (Sample Points):** 16 [S5].
*   **Learning Rate:** $5 \times 10^{-4}$ (initial), decayed [S5].
*   **Batch Size:** 98,304 rays [S5].
*   **Hard Example Ratio (r):** 0.2 [S5].
*   **Pseudo Data Volume:** 10k images synthesized from teacher [S5].

### Edge Cases and Pitfalls
*   **Training Difficulty:** NeLF is more challenging to train than NeRF due to the lack of explicit density guidance [S4, unofficial].
*   **Depth Requirement:** Shallow networks fail to capture complex scenes; extensive residual connections are critical for deep networks [S5].
*   **Multiview Consistency:** The ray-parameterized representation does not guarantee multiview consistency; this must be enforced via supervision (e.g., distillation from a consistent NeRF) or large datasets [S3, unofficial].
*   **High-Frequency Details:** May lack high-frequency details compared to NeRF-based counterparts [S1].
*   **Reflective Surfaces:** Outperforms depth-based methods (like DONeRF) on reflective surfaces because it does not rely on ground-truth depth which fails on reflective geometry [S5].

## Subtopics

### [Point-based Neural Light Field](17252-point-based-neural-light-field.md)
A variant that samples points along the ray and predicts density/color for each point, accumulating via volume rendering in a single pass. It differs from standard NeLF by avoiding direct ray-to-color mapping, addressing the 3D geometry-agnostic nature, though it introduces coordinate entanglement. Choose this when explicit geometric consistency is prioritized over the absolute fastest single-evaluation rendering.

## Operating characteristics
*   **Speed:** Renders in a single forward pass per ray [S5]. Achieves 28–31× wall-time speedup over NeRF on synthetic scenes [S5]. On DTU dataset, rendering time is 0.25 seconds vs 27.01 seconds for PixelNeRF [S1].
*   **Efficiency:** 26–35× FLOPs reduction per ray compared to NeRF [S5].
*   **Quality:** On synthetic scenes, achieves 1.4–2.8 dB average PSNR improvement over NeRF [S5]. On DTU (3 views, no test-time opt), PSNR 19.86, SSIM 0.657 [S1].
*   **Memory:** Reduced memory usage compared to volumetric queries [S2].
*   **Limitations:** Requires a pre-trained NeRF teacher for distillation (R2L variant) [S4, unofficial][S5]. Lacks inherent multiview consistency [S3, unofficial].

## Background
Neural Light Fields were introduced to address the computational bottleneck of NeRF's volume rendering [S4, unofficial][S5]. The concept of mapping rays directly to radiance was explored in Light Field Networks (LFNs) [S2]. The R2L method (Wang et al.) demonstrated that a deep residual MLP, trained via distillation from a NeRF teacher, could effectively learn this mapping, achieving significant speedups while maintaining or improving quality [S5]. Other works, such as those using local ray conditioning, explored generalizable NeLFs from few images [S1].

## Sources
[S1] Learning Generalizable Light Field Networks from Few Images, https://doi.org/10.1109/icassp49357.2023.10096979, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S5] R2L: Distilling Neural Radiance Field to Neural Light Field for Efficient Novel View Synthesis, https://doi.org/10.1007/978-3-031-19821-2_35, fetched 2026-10-26

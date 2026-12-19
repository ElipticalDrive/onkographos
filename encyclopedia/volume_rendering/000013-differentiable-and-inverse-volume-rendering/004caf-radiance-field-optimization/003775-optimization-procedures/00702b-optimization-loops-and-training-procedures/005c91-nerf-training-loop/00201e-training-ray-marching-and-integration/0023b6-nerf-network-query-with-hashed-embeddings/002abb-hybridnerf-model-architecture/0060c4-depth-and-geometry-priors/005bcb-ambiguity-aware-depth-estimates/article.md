# Ambiguity-Aware Depth Estimates

Also called: Multimodal Depth Prior, cIMLE-based Depth Estimation

## Overview
Ambiguity-Aware Depth Estimates is a technique for learning a multimodal distribution of depth estimates conditioned on a single input image, using an implicit generative model to capture inherent ambiguities in monocular depth estimation such as non-opaque surfaces and albedo-shading confusion [S1]. Unlike GANs which optimize for similarity to a single ground truth, this method uses conditional Implicit Maximum Likelihood Estimation (cIMLE) to prevent mode collapse by enforcing that all ground truth points are explained by at least one generated sample [S1].

## How it works
**Inputs:** A set of input images $\{I_1, I_2, ..., I_n\}$, each with a corresponding ground truth depth map $D_i$ [S1].
**Outputs:** Network parameters $\phi$ for the conditional distribution $G_\phi(I, z)$ and per-image scale/shift variables [S1].

**Data Structures:**
*   $G_\phi$: Implicit generative network parameterized by $\phi$. Takes image $I$ and latent code $z$ as input [S1].
*   $z$: Latent code sampled from standard normal distribution $\mathcal{N}(0, I)$ [S1].
*   $M$: Number of samples drawn per image [S1].
*   $\delta_i$: Threshold radius for the neighborhood around ground truth depth $D_i$ [S1].
*   $w_i$: Weighting factor for training example $i$ [S1].

**Parameters:**
*   $\phi$: Network parameters for $G_\phi$ [S1].
*   $z \sim \mathcal{N}(0, I)$: Latent codes [S1].
*   $M = 20$: Typical number of samples [S1].
*   $\delta_i$: Dependent on training example $i$ [S1].
*   $w_i = 0$: In the specific implementation cited, weights are zero [S1].
*   Learning Rate: $1e-6$ for $\phi$ and scale/shift variables [S1].

**Steps:**
1.  **Initialization:** Initialize $\phi$ and a 2-dimensional scale/shift variable for each input image [S1]. The depth estimates are in relative scale, so these variables directly optimize the scale and shift for each input image [S1].
2.  **Sampling:** For each training image $I_i$, sample $M$ latent codes $z_j \sim \mathcal{N}(0, I)$ [S1]. Compute $M$ depth estimates $y_{i,j} = G_\phi(I_i, z_j)$ [S1].
3.  **Distance Calculation:** Compute the distance $d(y_{i,j}, D_i)$ between each sampled depth estimate $y_{i,j}$ and the ground truth depth map $D_i$ [S1].
4.  **Loss Computation:** The objective is derived from maximizing the likelihood induced by the model [S1]. The kernel derivative $\Phi'_{\delta}(t)$ is defined as:
    $$
    \Phi'_{\delta}(t) = \begin{cases} 
    1/\delta & \text{for } 0 \le t \le \delta \\
    0 & \text{for } t > \delta 
    \end{cases}
    $$
    Maximizing the likelihood is equivalent to minimizing the minimum distance across the $M$ samples for each image [S1]. In the cited implementation, $w_i = 0$ for all $i$, so the effective loss per image reduces to $\min_{j \in [M]} d(y_{i,j}, D_i)$ [S1].
5.  **Optimization:** The scale and shift variables are jointly optimized with the NeRF for the first 400,000 iterations with a learning rate of $1e-6$ [S1]. Then, they are kept frozen for the last 100,000 iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class SGD:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0
    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data = p.data - self.lr * p.grad

def sample_normal():
    u1, u2 = random.random(), random.random()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

def compute_l1(pred, gt):
    total = 0.0
    count = 0
    for p_row, g_row in zip(pred, gt):
        for p, g in zip(p_row, g_row):
            total += abs(p - g)
            count += 1
    return total / max(count, 1)

def train_ambiguity_aware_depth(images, gt_depths, phi_weights, scale_shift_vars, M=20, num_iters=500000, lr=1e-6):
    # phi_weights: list of tensors representing network parameters
    # scale_shift_vars: list of 2D vectors for per-image scale/shift
    params = phi_weights + scale_shift_vars
    optimizer = SGD(params=params, lr=lr)
    for iteration in range(num_iters):
        total_loss = 0.0
        for i, (I_i, D_i) in enumerate(zip(images, gt_depths)):
            s, sh = scale_shift_vars[i]
            z_samples = [sample_normal() for _ in range(M)]
            y_samples = [phi_weights(I_i, z) for z in z_samples]
            # Apply scale/shift to depth hypotheses as specified
            y_shifted = [[s * y + sh for y in row] for y in y_samples]
            distances = [compute_l1(y, D_i) for y in y_shifted]
            min_dist = min(distances)
            total_loss += min_dist
        total_loss.backward()
        optimizer.step()
```

**Edge Cases and Pitfalls:**
*   If $\delta_i$ is too small such that all sampled distances $d(y_{i,j}, D_i) > \delta_i$, the loss becomes constant ($\delta_i - \delta_i = 0$), resulting in no gradients for $\phi$ [S1].
*   The minimum viable $\delta_i$ is $\min_{j} d(y_{i,j}, D_i)$ [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples $M$ and the cost of the generator $G_\phi$ [S1]. For each image, $M$ forward passes are required [S1].
*   **Memory Complexity:** Stores the generator parameters $\phi$ and the latent codes during the forward pass [S1].
*   **Strengths:** Captures multimodal depth distributions, handling ambiguities like non-opaque surfaces (e.g., glass) and albedo-shading confusion [S1]. Prevents mode collapse compared to GANs [S1].
*   **Limitations:** Requires ground truth depth maps for training [S1].
*   **When to use:** When monocular depth estimation is inherently ambiguous and a single deterministic estimate is insufficient [S1].

## Background
Ambiguity-Aware Depth Estimates was introduced in the SCADE paper (CVPR 2023) [S1]. It builds on the concept of Implicit Maximum Likelihood Estimation (IMLE) [S1]. The method is used in the HybridNeRF model architecture to provide a multimodal depth prior [S1].

## Sources
[S1] SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates, https://doi.org/10.1109/cvpr52729.2023.01585, fetched 2026-10-29

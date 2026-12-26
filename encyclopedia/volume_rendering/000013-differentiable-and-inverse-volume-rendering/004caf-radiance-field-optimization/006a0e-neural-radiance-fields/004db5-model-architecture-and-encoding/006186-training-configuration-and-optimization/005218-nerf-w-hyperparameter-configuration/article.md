# NeRF-W Hyperparameter Configuration

Also called: NeRF-W Training Parameters

## Overview
NeRF-W hyperparameter configuration defines the specific training settings for decomposing unconstrained photo collections into static geometry and transient elements [S1]. It distinguishes itself from standard NeRF by employing a dual-MLP architecture (Static and Transient/Uncertainty) and specific latent embeddings to handle view-dependent artifacts [S1]. Unlike methods that rely solely on temporal consistency, NeRF-W uses a transient head to model view-dependent effects, though this requires careful regularization to prevent the transient network from dominating the static geometry [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Unordered, unconstrained image collection with known camera poses [S1].
*   **Output:** Static density/radiance field, transient density/radiance field, appearance embedding table, and transient object embedding table [S1].

**Data Structures:**
The model consists of three Multi-Layer Perceptrons (MLPs) and two embedding tables [S1].
1.  **Base MLP:** 8 layers, 512 hidden units per layer [S1].
2.  **Static MLP:** 4 layers, 128 hidden units per layer [S1].
3.  **Transient/Uncertainty MLP:** 4 layers, 128 hidden units per layer [S1].
4.  **Appearance Embedding Table:** Dimension $n(a) = 48$ [S1].
5.  **Transient Object Embedding Table:** Dimension $n(\tau) = 16$ [S1].

**Positional Encoding:**
*   Position input: 15 frequencies [S1].
*   Viewing direction input: 4 frequencies [S1].

**Sampling:**
*   **Training:** 512 points per ray for the coarse model and 512 points per ray for the fine model, totaling 1024 points per ray [S1].
*   **Evaluation:** 2048 points per ray (doubled from training) [S1].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Batch Size:** 2048 rays [S1].
*   **Initial Learning Rate:** $0.001$ [S1].
*   **Learning Rate Schedule:** Decays ten-fold every 150,000 iterations [S1].
*   **Total Iterations:** 300,000 [S1].
*   **L1 Regularizer Multiplier ($\lambda_u$):** $0.01$ [S1].
*   **Minimum Importance Threshold ($\beta_{min}$):** $0.03$ [S1].

**Pitfalls and Edge Cases:**
*   **Transient Dominance:** If the transient NeRF head is used directly without constraints, it converges faster than the geometry MLP. This causes the transient network to dominate the rendered color, forcing the geometry MLP to model scene structures as view-dependent transient effects rather than static geometry [S2].
*   **Hyperparameter Transferability:** The hyperparameters were optimized specifically for the Brandenburg Gate scene of the Phototourism dataset and reused for all other scenes in that dataset [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper: Multi-Layer Perceptron
class MLP:
    def __init__(self, layers, hidden_size):
        self.weights = [random_matrix(hidden_size, hidden_size) for _ in range(layers)]
        self.biases = [zeros(hidden_size) for _ in range(layers)]
    def forward(self, x):
        for w, b in zip(self.weights, self.biases):
            x = relu(dot(x, w) + b)
        return x

# Helper: Embedding Table
class EmbeddingTable:
    def __init__(self, dim):
        self.table = random_matrix(1000, dim)
    def __getitem__(self, idx):
        return self.table[idx]

# Helper: Adam Optimizer
class Adam:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
        self.m = [zeros_like(p) for p in params]
        self.v = [zeros_like(p) for p in params]
    def zero_grad(self):
        for p in self.params: p.grad = zeros_like(p)
    def step(self, grads):
        for p, g in zip(self.params, grads):
            self.m = 0.9 * self.m + 0.1 * g
            self.v = 0.999 * self.v + 0.001 * square(g)
            p = p - self.lr * self.m / (sqrt(self.v) + 1e-8)

# Helper: Ray sampling
def sample_rays(batch_size):
    return random_integers(0, num_images, batch_size)

# Helper: Stratified sampling
def stratified_sample(ray, num_samples):
    t = linspace(0, 1, num_samples + 1)[:-1] + uniform(0, 1/num_samples)
    return ray.origin + ray.direction * t

# Helper: Importance sampling
def importance_sample(ray, weights, num_samples):
    return ray.origin + ray.direction * resample(weights, num_samples)

# Helper: Volume rendering (standard alpha compositing) [G]
def volume_render(points, density, color, transient_density, transient_color):
    deltas = diff(points, axis=1)
    alpha = 1.0 - exp(-relu(density) * deltas)
    T = cumprod(1.0 - alpha + 1e-10, axis=1)[:, :-1]
    weights = alpha * T
    return sum(weights * (color + transient_color), axis=1)

# Helper: L1 loss
def L1(pred, target):
    return mean(abs(pred - target))

# Helper: Evaluate model
def evaluate_model(model, test_rays):
    pass

# Initialization
base_mlp = MLP(layers=8, hidden_size=512)
static_mlp = MLP(layers=4, hidden_size=128)
transient_mlp = MLP(layers=4, hidden_size=128)
appearance_embeddings = EmbeddingTable(dim=48)
transient_embeddings = EmbeddingTable(dim=16)

# Hyperparameters
num_iterations = 300000
batch_size = 2048
initial_lr = 0.001
decay_interval = 150000
decay_factor = 10
lambda_u = 0.01
beta_min = 0.03
samples_per_ray_coarse = 512
samples_per_ray_fine = 512

# Training Loop
optimizer = Adam(params=[base_mlp, static_mlp, transient_mlp, 
                         appearance_embeddings, transient_embeddings], 
                 lr=initial_lr)

for step in range(1, num_iterations + 1):
    current_lr = initial_lr * (decay_factor ** (step // decay_interval))
    for param_group in optimizer.param_groups:
        param_group['lr'] = current_lr

    ray_indices = sample_rays(batch_size)
    coarse_points = stratified_sample(ray_indices, samples_per_ray_coarse)
    coarse_density = base_mlp(coarse_points)
    coarse_weights = relu(coarse_density) + 1e-5
    fine_points = importance_sample(ray_indices, coarse_weights, samples_per_ray_fine)

    appearance_emb = appearance_embeddings[ray_indices]
    transient_emb = transient_embeddings[ray_indices]

    static_out = base_mlp(coarse_points)
    static_color = static_mlp(static_out, appearance_emb)
    transient_out = transient_mlp(coarse_points, transient_emb)
    transient_color = transient_out

    coarse_color = volume_render(coarse_points, static_out, static_color, 
                                 transient_out, transient_color)
    fine_color = volume_render(fine_points, static_out, static_color, 
                               transient_out, transient_color)

    loss_color = L1(fine_color, ray_indices.gt_color)
    loss_reg = lambda_u * L1(transient_out)
    total_loss = loss_color + loss_reg

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    if step % 1000 == 0:
        evaluate_model(None, ray_indices)
```

## Subtopics

### Transient Object Handling via Segmentation Masks
A method to handle dynamic objects in Internet photo collections by using segmentation masks to exclude rays belonging to dynamic objects during training [S2]. This approach avoids the issue where a transient NeRF head dominates rendered color, which occurs because the transient NeRF converges faster than the geometry MLP, causing scene structures to be modeled as view-dependent transient effects [S2]. This variant is chosen when high-quality segmentation masks for dynamic objects are available, providing a more robust separation of static and transient elements than the latent embedding approach alone [S2].

## Operating characteristics
*   **Time Complexity:** Training requires 300,000 iterations with a batch size of 2048 [S1].
*   **Memory Complexity:** Requires storage for two additional MLPs (Static and Transient) and two embedding tables (Appearance and Transient) compared to standard NeRF [S1].
*   **Performance:** Optimized for the Phototourism dataset. The configuration was found to generalize across scenes within this dataset after optimization on the Brandenburg Gate [S1].
*   **Strengths:** Effectively handles unconstrained photo collections with transient objects and varying lighting by separating static geometry from view-dependent artifacts [S1].
*   **Limitations:** Relies on the assumption that transient effects can be captured by a separate MLP and latent embeddings [S1]. If segmentation masks are not used, the transient head may dominate the output [S2].

## Background
The hyperparameter configuration was derived from a grid search on the Brandenburg Gate scene of the Phototourism dataset [S1]. It extends the original NeRF framework to handle unconstrained photo collections containing transient objects and varying lighting conditions [S1].

## Sources
[S1] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S2] Neural 3D Reconstruction in the Wild, https://doi.org/10.1145/3528233.3530718, fetched 2026-10-29

# Intrinsic Neural Fields Training Pipeline

Also called: Intrinsic Neural Fields, Laplace-Beltrami Eigenfunction Embedding

## Overview
The Intrinsic Neural Fields Training Pipeline learns functions on discrete 2-manifolds by embedding surface points into the first $d$ eigenfunctions of the Laplace-Beltrami operator and predicting properties (e.g., RGB color) via a neural network [S1]. It differs from [Fourier Positional Encoding](1267-fourier-positional-encoding.md) by embedding points into the eigenfunctions of the Laplace-Beltrami operator rather than fixed-frequency trigonometric functions, adapting to the manifold's intrinsic geometry [S1].

## How it works
**Inputs:**
- A discrete 2-manifold represented as a triangle mesh or point cloud [S1].
- Ground-truth data associated with surface points (e.g., RGB color values) [S1].
- A set of training rays sampled from the entire training split [S1].

**Outputs:**
- A trained neural network $F_\theta$ that maps intrinsic coordinates to output properties [S1].

**Data Structures:**
- **Eigenfunctions:** A matrix or set of vectors representing the first $d$ eigenfunctions of the Laplace-Beltrami operator [S1]. For a mesh with $V$ vertices, this is typically stored as a $V \times d$ matrix where each row corresponds to a vertex and each column to an eigenfunction [S1].
- **Mesh Topology:** Adjacency information (vertices, edges, faces) required for interpolation and Laplacian computation [S1].
- **Barycentric Coordinates:** Weights $(\lambda_1, \lambda_2, \lambda_3)$ used to interpolate eigenfunctions within a triangle face [S1].

**Steps:**

1.  **Precompute Eigenfunctions:**
    Solve the generalized eigenvalue problem for the first $d$ eigenvalues of the Laplace-Beltrami operator using the robust Laplacian formulation [S1].
    - If the input is a triangle mesh, compute the eigenfunctions directly on the mesh vertices [S1].
    - If the input is a point cloud, either create a local triangulation around each point to enable normal ray-mesh intersection or use the robust Laplacian which natively supports point clouds [S1].

2.  **Ray Sampling:**
    During training, randomly sample preprocessed rays from the entire training split [S1].

3.  **Point Embedding:**
    For each sampled point $p$ on the surface:
    - If $p$ is a mesh vertex, retrieve its precomputed eigenfunction values directly [S1].
    - If $p$ is not a vertex, identify the triangle face $(v_i, v_j, v_k)$ spanning $p$ [S1]. Compute the barycentric coordinates of $p$ with respect to this face [S1]. Linearly interpolate the eigenfunctions of the vertices $v_i, v_j, v_k$ using these barycentric coordinates to obtain the intrinsic embedding of $p$ [S1].

4.  **View Direction Encoding (Optional):**
    If the model is view-dependent, embed the unit viewing direction $\mathbf{d} \in \mathbb{R}^3$ using sine/cosine positional encoding [S1]. This step builds on [Fourier Positional Encoding](1267-fourier-positional-encoding.md).

5.  **Network Forward Pass:**
    Feed the intrinsic embedding of $p$ (and the encoded viewing direction $\mathbf{d}$ if applicable) into the neural network $F_\theta$ to predict the property value (e.g., RGB color) [S1].

6.  **Loss Computation:**
    Compute the mean L1 loss over the batch of sampled rays $\mathcal{B}$:
    $$
    L_1 = \frac{1}{|\mathcal{B}|} \sum_{p \in \mathcal{B}} \| F_\theta(p) - c_{gt}(p) \|_1
    $$
    where $F_\theta(p)$ is the predicted value, $c_{gt}(p)$ is the ground-truth RGB color, and $|\mathcal{B}|$ is the number of rays in the batch [S1].

7.  **Optimization:**
    Update the network parameters $\theta$ using the Adam optimizer [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        self.weight = np.random.randn(in_features, out_features) * 0.02
        self.bias = np.zeros(out_features)
    def forward(self, x):
        return x @ self.weight + self.bias

class MLP:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.fc1 = Linear(input_dim, hidden_dim)
        self.fc2 = Linear(hidden_dim, output_dim)
    def forward(self, x):
        x = np.maximum(0, x @ self.fc1.weight + self.fc1.bias)
        return x @ self.fc2.weight + self.fc2.bias

def adam_step(params, grads, lr, beta1, beta2, eps, m, v, t):
    for p, g in zip(params, grads):
        m[t] = beta1 * m[t] + (1 - beta1) * g
        v[t] = beta2 * v[t] + (1 - beta2) * g**2
        m_hat = m[t] / (1 - beta1**t)
        v_hat = v[t] / (1 - beta2**t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def precompute_eigenfunctions(mesh, d):
    # [G] Solves the generalized eigenvalue problem L * phi = lambda * M * phi
    # for the first d eigenvalues using the robust Laplacian by Sharp and Crane.
    # Returns an array of shape (num_vertices, d).
    pass

def interpolate_eigenfunctions(vertex_eigenfunctions, face_indices, barycentric_coords):
    v_i, v_j, v_k = face_indices
    lambda_1, lambda_2, lambda_3 = barycentric_coords
    phi_i = vertex_eigenfunctions[v_i]
    phi_j = vertex_eigenfunctions[v_j]
    phi_k = vertex_eigenfunctions[v_k]
    return lambda_1 * phi_i + lambda_2 * phi_j + lambda_3 * phi_k

def sine_cosine_encoding(v, num_frequencies=10):
    frequencies = 2.0 ** np.arange(num_frequencies)
    scaled_v = v * frequencies * np.pi
    return np.concatenate([np.sin(scaled_v), np.cos(scaled_v)])

def sample_rays(mesh, batch_size):
    # [G] Randomly samples preprocessed rays from the entire training split.
    # Returns a list of tuples: (point_p, face_indices, barycentric_coords, viewing_direction)
    pass

def train_intrinsic_neural_field(mesh, ground_truth_colors, num_epochs, d, batch_size, hidden_dim=256):
    vertex_eigenfunctions = precompute_eigenfunctions(mesh, d)
    F_theta = MLP(d, hidden_dim, 3)
    params = [F_theta.fc1.weight, F_theta.fc1.bias, F_theta.fc2.weight, F_theta.fc2.bias]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr = 0.001
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(num_epochs):
        rays = sample_rays(mesh, batch_size)
        total_loss = 0.0
        for t, ray in enumerate(rays, 1):
            p, face_indices, barycentric_coords, direction = ray
            intrinsic_embedding = interpolate_eigenfunctions(vertex_eigenfunctions, face_indices, barycentric_coords)
            encoded_direction = sine_cosine_encoding(direction)
            input_to_network = np.concatenate([intrinsic_embedding, encoded_direction])
            predicted_color = F_theta.forward(input_to_network)
            c_gt = ground_truth_colors.get_color(p)
            loss = np.mean(np.abs(predicted_color - c_gt))
            total_loss += loss

            # [G] Backward pass computes gradients of the L1 loss with respect to F_theta parameters.
            # grads = compute_gradients(F_theta, loss)
            # adam_step(params, grads, lr, beta1, beta2, eps, m, v, t)
        print(f"Epoch {epoch}, Loss: {total_loss / batch_size}")
```

**Parameters:**
- **$d$ (Number of eigenfunctions):** Not given in the sources.
- **Batch size:** 4096 rays per training step [S1].
- **Optimizer:** Adam with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ [S1].

**Edge Cases and Pitfalls:**
- **Non-vertex points:** Points sampled on the surface may not coincide with mesh vertices [S1]. Linear interpolation using barycentric coordinates is required to obtain the correct eigenfunction embedding [S1].
- **Point Clouds:** If the input is a point cloud, local triangulation must be created around each point to support ray-mesh intersection, or the robust Laplacian must be used which natively supports point clouds [S1].
- **UV Seams:** When exporting the learned field to a UV texture map, small seams may appear [S1]. These are artifacts of the inverse UV lookup conversion process and not discontinuities in the intrinsic neural field itself [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Adapts to the intrinsic geometry of the manifold [S1].
- **Limitations:** Requires precomputation of eigenfunctions [S1]. The method is specific to 2-manifolds [S1].
- **When to use:** High-resolution intrinsic neural texture fields on human models and other 2-manifolds for view-dependent rendering [S1].

## Background
The method was introduced in [S1]. It builds upon spectral geometry concepts for shape analysis, such as the Wave Kernel Signature [S1, Ref 1]. The approach combines this geometric prior with modern neural network architectures for rendering [S1].

## Sources
[S1] Intrinsic Neural Fields: Learning Functions on Manifolds, https://doi.org/10.1007/978-3-031-20086-1_36, fetched 2026-10-26

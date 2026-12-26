# SparseOcc

Also called: Uncertainty-based Occupancy Field extraction

## Overview
SparseOcc (referred to as RibPull in the source text and SparseOcc in the comparison table) is a method for learning neural implicit shape representations from point clouds using binary occupancy fields instead of Signed Distance Fields (SDFs) [S1]. It stabilizes training by avoiding the eikonal equation constraints required by SDFs, making it suitable for sparse or noisy data such as medical CT scans [S1]. It differs from SDF-based methods by optimizing the zero-crossings of a margin uncertainty function via Newton-Raphson iteration, and from other occupancy methods by introducing an entropy-based regularization to guide the field toward minimal entropy in free space and maximal entropy at the surface [S1].

## How it works
**Inputs:**
- A point cloud $P$ representing the target shape [S1].
- A neural network parameterized by $\theta$ that computes the margin uncertainty $U_\theta(x)$ for any query point $x \in \mathbb{R}^3$ [S1].

**Outputs:**
- A trained neural occupancy field $U_\theta(x)$ [S1].
- A reconstructed point cloud sampled from the zero-level set of $U_\theta(x)$ [S1].

**Data Structures:**
- The neural network takes a 3D coordinate $x$ as input and outputs the scalar margin uncertainty $U_\theta(x)$, defined as the difference between the probability of $x$ being outside and the probability of it being inside the shape [S1].

**Algorithm Steps:**

1.  **Define Margin Uncertainty:**
    For a query point $x$, compute the margin uncertainty $U_\theta(x)$ [S1].

2.  **Sample Surface Points:**
    Obtain samples from the surface of the occupancy function by finding the zeros of $U_\theta(x)$ using Newton-Raphson iteration [S1].
    
    The Newton-Raphson update for a query point $q$ to find a surface point $s$ is:
    $$ s = q - U_\theta(q) \frac{\nabla U_\theta(q)}{\|\nabla U_\theta(q)\|_2} $$
    where $\nabla U_\theta(q)$ is the gradient of the network output with respect to the input coordinates [S1].

3.  **Construct Training Pairs:**
    Create a set of pairs $Q = \{(q, p)\}$, where $q$ is a query point sampled around the input point cloud $P$, and $p$ is the closest point in $P$ to $q$ [S1].

4.  **Compute Sampling Loss:**
    Minimize the distance between the Newton-Raphson sampled points and the input point cloud using the loss $L_{samp}$ [S1]:
    $$ L_{samp} (\theta, Q) = \mathbb{E}_{(q,p)\sim Q} \left\| q - U_\theta(q) \frac{\nabla U_\theta(q)}{\|\nabla U_\theta(q)\|_2} - p \right\|_2^2 $$

5.  **Compute Entropy Regularization:**
    Introduce an entropy-based regularization loss $\lambda L_{entr}$ to stabilize training [S1]. This loss guides the occupancy field toward minimal entropy almost everywhere in space and maximizes entropy at the input point cloud [S1]. The specific formula for $L_{entr}$ is not provided in the sources [S1].

6.  **Optimize:**
    Minimize the total loss with respect to $\theta$ [S1]:
    $$ \min_\theta L_{samp} (\theta, Q) + \lambda L_{entr} (\theta, \Omega, P) $$
    where $\lambda$ is a weighting parameter and $\Omega$ represents the domain [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import random

def compute_gradient(network, x):
    # Computes gradient of network output w.r.t. input x using automatic differentiation
    x.requires_grad_(True)
    output = network(x)
    grad = torch.autograd.grad(output, x, grad_outputs=torch.ones_like(output), create_graph=True)[0]
    return grad

def newton_raphson_step(network, q, max_iter=10, tol=1e-6):
    x_curr = torch.tensor(q, dtype=torch.float32, requires_grad=False)
    for _ in range(max_iter):
        u_val = network(x_curr)
        grad = compute_gradient(network, x_curr)
        grad_norm = torch.norm(grad)
        if grad_norm < 1e-8:
            break
        step = u_val * (grad / grad_norm)
        x_new = x_curr - step
        if torch.norm(x_new - x_curr) < tol:
            break
        x_curr = x_new.detach()
    return x_curr.tolist()

def sample_around_point_cloud(point_cloud, num_samples, radius=1.0):
    # Samples points uniformly in a bounding box around the point cloud
    min_coords = [min(p[i] for p in point_cloud) - radius for i in range(3)]
    max_coords = [max(p[i] for p in point_cloud) + radius for i in range(3)]
    return [[random.uniform(min_coords[i], max_coords[i]) for i in range(3)] for _ in range(num_samples)]

def find_closest_points(query_points, point_cloud):
    # Finds the closest point in point_cloud for each query point
    closest = []
    for q in query_points:
        q_t = torch.tensor(q, dtype=torch.float32)
        p_t = torch.tensor(point_cloud, dtype=torch.float32)
        dists = torch.norm(p_t - q_t, dim=1)
        closest.append(point_cloud[torch.argmin(dists)])
    return closest

def train_sparseocc(point_cloud, network, num_samples, num_epochs, lambda_entr, lr=1e-3):
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    for epoch in range(num_epochs):
        q_samples = sample_around_point_cloud(point_cloud, num_samples)
        p_samples = find_closest_points(q_samples, point_cloud)
        surface_points = [newton_raphson_step(network, q) for q in q_samples]
        
        # Compute sampling loss
        loss_samp = 0.0
        for sp, p in zip(surface_points, p_samples):
            diff = torch.tensor(sp) - torch.tensor(p)
            loss_samp += torch.norm(diff)**2
        loss_samp /= num_samples
        
        # Entropy regularization formula not provided in sources [S1]
        loss_entr = 0.0 
        
        total_loss = loss_samp + lambda_entr * loss_entr
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
```

**Parameters:**
- $\lambda$: Weight for the entropy regularization term [S1]. Value not given in the sources [S1].
- Newton-Raphson iterations: Not specified, but implied to be iterative until convergence or max steps [S1].

**Edge Cases and Pitfalls:**
- Gradient vanishing: If $\|\nabla U_\theta(q)\|_2$ is near zero, the Newton-Raphson step becomes unstable [G]. A guard (e.g., clamping or fallback) is required [G].
- Boundary conditions: The method relies on sampling query points $q$ around the input point cloud $P$ [S1]. If $q$ is too far from the surface, convergence may fail [G].

## Operating characteristics
- **Performance:** On the RibSeg dataset (20 medical scans), the method achieved a Chamfer-L1 of $1.55 \pm 0.24$, Chamfer-L2 of $1.04 \pm 0.16$, and Hausdorff distance of $12.6 \pm 4.39$ [S1].
- **Comparison:** The method outperforms DiGS and NeuralPull in Chamfer-L1 and Chamfer-L2 metrics, while NeuralPull is superior in Hausdorff Distance [S1].
- **Strengths:** Stabilizes training without requiring dense ground-truth supervision or satisfying the eikonal equation [S1]. Robust to noise and sparsity inherent in medical imaging data [S1].
- **Limitations:** Performance in Hausdorff Distance is lower than NeuralPull [S1].

## Background
The method is introduced in [S1] as a methodology for implicit surface reconstruction from medical CT scans [S1]. It is the first approach to leverage occupancy fields for reconstructing complex anatomical structures like ribcages [S1]. The approach employs a neural pull-based optimization framework with minimax entropy regularization to handle thin structures characteristic of skeletal anatomy [S1].

## Sources
[S1] RibPull: Implicit Occupancy Fields and Medial Axis Extraction for CT Ribcage Scans, https://hal.science/hal-05395033v1, fetched 2026-10-26

# BARF (Bundle-Adjusting Neural Radiance Fields)
Also called: Bundle-Adjusting NeRF

## Overview
BARF reconstructs a Neural Radiance Field (NeRF) from multi-view images when the input camera poses contain significant errors [S1, unofficial]. It addresses NeRF's sensitivity to pose inaccuracies by employing a coarse-to-fine optimization strategy that gradually increases the high-frequency components of the positional encoding [S1, unofficial]. Unlike standard NeRF, which assumes precise poses, BARF jointly optimizes the network parameters and camera poses to prevent convergence to local minima caused by high-frequency details that cannot be resolved with incorrect geometry [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M$ images $\{I_m\}_{m=1}^M$ and their corresponding initial camera poses $\{P_m\}_{m=1}^M$ (which may contain errors) [G].
*   **Outputs:** Optimized NeRF parameters $\theta$ and refined camera poses $\{P'_m\}_{m=1}^M$ [G].

**Data Structures:**
*   **NeRF Model $\mathcal{F}_\theta$:** A multi-layer perceptron (MLP) mapping 3D coordinates and viewing directions to density $\sigma$ and color $\mathbf{c}$ [G].
*   **Positional Encoding (PE):** Standard sinusoidal feature map $\gamma(\mathbf{x})$ [G]. The method modifies this with a frequency cutoff [S1, unofficial].
*   **Camera Poses:** Parametrized as 6D vectors in Lie algebra $\mathfrak{se}(3)$ for optimization, exponentiated to $SE(3)$ matrices for rendering [G].

**Method Steps:**
1.  **Initialize:** Start with the initial (potentially erroneous) camera poses $P_m^{(0)}$ and random or pre-trained NeRF weights $\theta^{(0)}$ [G].
2.  **Define Frequency Schedule:** Define a schedule for the maximum frequency $K(t)$ of the positional encoding as a function of training step $t$. The schedule starts low (coarse) and increases to the full frequency (fine) [S1, unofficial].
3.  **Iterative Optimization:** For each training step $t$:
    a. **Update PE Cutoff:** Determine the current maximum frequency $K(t)$ based on the schedule [G].
    b. **Sample Rays:** For each image $m$, sample rays through the pixels [G].
    c. **Render:** Compute the rendered color $\hat{C}_m$ using the differentiable volume rendering equation [G]. The density $\sigma$ and color $\mathbf{c}$ are queried from $\mathcal{F}_\theta$ using the positional encoding $\gamma_K(\mathbf{x})$ which only includes frequencies up to $K(t)$ [S1, unofficial].
    d. **Compute Loss:** Calculate the Mean Squared Error (MSE) loss $\mathcal{L} = \frac{1}{N} \sum_{m=1}^M \| \hat{C}_m - I_m \|^2$ [G].
    e. **Backpropagate:** Compute gradients $\frac{\partial \mathcal{L}}{\partial \theta}$ and $\frac{\partial \mathcal{L}}{\partial P_m}$ via backpropagation through the renderer [G].
    f. **Update Parameters:** Update $\theta$ and $P_m$ using gradient descent [G].

**Frequency Schedule:**
The positional encoding $\gamma(\mathbf{x})$ typically uses frequencies $2^0, 2^1, \dots, 2^{L-1}$ [G]. BARF restricts this to $2^0, \dots, 2^{K(t)-1}$ [S1, unofficial]. The schedule gradually increases $K(t)$ from 1 to $L$ over training [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def barf_optimization(images, initial_poses, nerf_model, num_steps, max_freq, lr=1e-4):
    poses = initial_poses.clone().requires_grad_(True)
    
    for t in range(num_steps):
        current_max_freq = int(1 + (max_freq - 1) * (t / num_steps))
        
        # Zero gradients
        for p in nerf_model.parameters():
            p.grad = None
        poses.grad = None
        
        total_loss = 0.0
        for i, image in enumerate(images):
            rays_o, rays_d = sample_rays(image.shape)
            pose_mat = exp_se3(poses[i])
            tr_o, tr_d = transform_rays(rays_o, rays_d, pose_mat)
            
            # Sample points along rays
            z_vals = torch.linspace(0.2, 0.8, 128, device=tr_o.device)
            pts = tr_o.unsqueeze(1) + tr_d.unsqueeze(1) * z_vals.unsqueeze(2)
            
            # Restricted positional encoding
            pts_enc = positional_encoding(pts, current_max_freq)
            sigma, c = nerf_model(pts_enc, tr_d)
            
            # Differentiable volume rendering
            deltas = z_vals[1:] - z_vals[:-1]
            alpha = 1.0 - torch.exp(-sigma * deltas.unsqueeze(1))
            T = torch.cumprod(1.0 - alpha + 1e-10, dim=1)
            weights = alpha * T[:, :-1]
            rendered = torch.sum(weights.unsqueeze(-1) * c, dim=1)
            
            loss = torch.mean((rendered - image)**2)
            total_loss += loss
        
        total_loss.backward()
        
        # Update parameters (simplified SGD step)
        with torch.no_grad():
            for p in nerf_model.parameters():
                if p.grad is not None:
                    p -= lr * p.grad
            poses -= lr * poses.grad
            
    return nerf_model, poses

def positional_encoding(x, max_freq):
    freq_bands = 2.0 ** torch.arange(max_freq, device=x.device)
    x = x.unsqueeze(-1) * freq_bands
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

def exp_se3(v):
    w, t = v[:3], v[3:]
    theta = torch.norm(w)
    if theta < 1e-6:
        R = torch.eye(3, device=v.device)
    else:
        W = torch.tensor([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], device=v.device)
        R = torch.eye(3, device=v.device) + (torch.sin(theta)/theta)*W + ((1-torch.cos(theta))/(theta**2))*(W@W)
    M = torch.eye(4, device=v.device)
    M[:3, :3] = R
    M[:3, 3] = t
    return M

def transform_rays(rays_o, rays_d, pose_mat):
    R, t = pose_mat[:3, :3], pose_mat[:3, 3]
    return rays_o @ R.T + t, rays_d @ R.T

def sample_rays(shape):
    H, W = shape[:2]
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    rays_o = torch.zeros(H*W, 3)
    rays_d = torch.stack([x.flatten().float(), y.flatten().float(), torch.ones(H*W)], dim=-1)
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
    return rays_o, rays_d
```

**Edge Cases:**
Not given in the sources.

## Subtopics

### [Iterative Alignment Strategy](6957-iterative-alignment-strategy.md)
A post-processing technique that warps ground truth images using optical flow to mitigate artifacts from misalignment, leveraging BARF's sharpening effect.

### [Global Pose and Scene Refinement](17192-global-pose-and-scene-refinement.md)
Uses BARF as the core engine for final refinement, initializing with globally synchronized poses to converge to ground truth.

## Operating characteristics
Not given in the sources.

## Background
BARF was introduced in "Bundle-Adjusting Neural Radiance Fields" at ICCV 2021 [S1, unofficial]. It addresses the limitation of NeRF's sensitivity to camera pose accuracy, which is a common issue in real-world scenarios where poses are estimated from sparse or noisy data [S1, unofficial]. The method builds on the principle of differentiable volume rendering and joint optimization of geometry and appearance [G].

## Sources
[S1] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)

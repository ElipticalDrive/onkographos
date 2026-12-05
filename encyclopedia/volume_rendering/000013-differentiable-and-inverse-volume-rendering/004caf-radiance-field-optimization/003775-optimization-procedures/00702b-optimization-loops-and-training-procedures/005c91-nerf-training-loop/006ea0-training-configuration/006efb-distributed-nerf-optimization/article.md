# Distributed NeRF Optimization

Also called: Auxiliary Variable Method in Di-NeRF, Centralized ADMM for Di-NeRF, Consensus ADMM for NeRF, Di-NeRF, Di-NeRF Distributed Optimization

## Overview
Distributed NeRF Optimization (Di-NeRF) is a collaborative learning framework that enables multiple robots to jointly reconstruct a global Neural Radiance Field (NeRF) and refine their relative camera poses without sharing raw sensor data [S1]. It distinguishes itself from centralized training by using Consensus Alternating Direction Method of Multipliers (C-ADMM) to enforce agreement on global network parameters across a network of agents, while simultaneously optimizing local pose and depth distortion parameters [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** For each robot $i \in V$, a set of images $I_i$, initial camera poses $\pi_i$, and an off-the-shelf monocular depth network (e.g., DPT) [S1].
*   **Outputs:** Global NeRF parameters $\theta^*$, relative camera pose transformations $T_{ig}^*$ for each robot, and mono-depth distortion parameters $\psi^{i*}$ [S1].

**Data Structures**
*   $\theta_i$: Local copy of the global NeRF network parameters for robot $i$ [S1].
*   $T_{ig}$: Relative camera pose transformation matrix from robot $i$ to the global reference coordinate system $R_g$. Represented as an element of $SE(3)$, decomposed into rotation $\phi = \alpha\omega$ (axis-angle, $\omega \in \mathbb{R}^3$ normalized, $\alpha \in \mathbb{R}$) and translation $t_g \in \mathbb{R}^3$ [S1].
*   $\psi^i$: Set of mono-depth distortion parameters for robot $i$, specifically scale $\alpha_i^m$ and shift $\beta_i^m$ for each image $m$ [S1].
*   $y_i$: Dual variable (Lagrangian multiplier) for robot $i$ [S1].
*   $z_{ij}$: Auxiliary variable (complicating variable) representing the consensus value between neighbors $i$ and $j$ [S1].
*   $\Gamma_i$: Combined local variable set $\{\theta_i, T_{ig}, \psi^i\}$ [S1].
*   $N_i$: Set of neighboring robots that robot $i$ communicates with [S1].

**Local Loss Function**
The local loss $L_i$ for robot $i$ combines RGB rendering loss and a depth consistency loss [S1]:
$$ L_i = \sum_{m=0}^{M_i-1} \| I_i^m - \hat{I}_i^m \|^2 + \gamma \sum_{m=0}^{M_i-1} \| D_i^{m*} - \hat{D}_i^m \|^2 $$
where:
*   $I_i^m$ is the input image [S1].
*   $\hat{I}_i^m$ is the NeRF-rendered RGB image [S1].
*   $D_i^m$ is the raw mono-depth map from DPT [S1].
*   $D_i^{m*} = \alpha_i^m D_i^m + \beta_i^m$ is the corrected mono-depth map, where $\alpha_i^m, \beta_i^m$ are the scale and shift parameters optimized during training [S1].
*   $\hat{D}_i^m$ is the NeRF-rendered depth image [S1].
*   $\gamma$ is a weighting factor for the depth loss term [S1].

**Algorithm Steps**
The optimization solves the constrained problem:
$$ \theta^*, T^*, \psi^* = \arg\min_{\theta, T, \psi} \sum_{i \in V} L_i(\theta_i, T_{ig}, \psi^i) \quad \text{s.t.} \quad \theta_i = z_{ij}, \forall j \in N_i $$
using the augmented Lagrangian:
$$ \mathcal{L}_i(\Gamma_i) = L_i(\Gamma_i) + \theta_i^\top y_i + \frac{\rho}{2} \sum_{j \in N_i} \| \theta_i - z_{ij} \|^2 $$
where $\rho$ is the penalty factor [S1].

1.  **Initialization:** Initialize $\theta_i, T_{ig}, \psi^i, y_i, z_{ij}$ for all $i \in V, j \in N_i$. Set iteration counter $k=0$ [S1].
2.  **Local Subproblem Update:** Each robot $i$ updates its local variables $\Gamma_i^{(k+1)}$ by minimizing the augmented Lagrangian [S1]. This involves gradient descent on $L_i(\Gamma_i)$ plus the ADMM penalty terms [S1]:
    $$ \Gamma_i^{(k+1)} = \arg\min_{\Gamma} \left\{ L_i(\Gamma_i) + \theta_i^\top y_i^{(k)} + \frac{\rho}{2} \sum_{j \in N_i} \| \theta_i - z_{ij}^{(k)} \|^2 \right\} $$
    Specifically, $\theta_i^{(k+1)}$ is updated via gradient descent on the NeRF loss, while $T_{ig}$ and $\psi^i$ are updated jointly with $\theta_i$ [S1].
3.  **Auxiliary Variable Update (Central Collector):** A central fusion center computes the auxiliary variable $z_{ij}^{(k+1)}$ by averaging the local parameters and dual variables of the neighbors [S1]:
    $$ z_{ij}^{(k+1)} = \frac{1}{N} \sum_{i \in N_i} \left( \theta_i^{(k+1)} + \frac{1}{\rho} y_i^{(k)} \right) $$
    This simplifies to the average local parameter plus the scaled average dual variable:
    $$ z_{ij}^{(k+1)} = \bar{\theta}^{(k+1)} + \frac{\bar{y}^{(k)}}{\rho} $$
    where $\bar{\theta}^{(k+1)}$ is the average of $\theta_i^{(k+1)}$ over neighbors and $\bar{y}^{(k)}$ is the average of $y_i^{(k)}$ [S1].
4.  **Dual Variable Update:** Each robot $i$ updates its dual variable $y_i$ locally using the newly computed auxiliary variable $z_{ij}^{(k+1)}$ [S1]:
    $$ y_i^{(k+1)} = y_i^{(k)} + \rho (\theta_i^{(k+1)} - z_{ij}^{(k+1)}) $$
5.  **Iteration:** Repeat steps 2-4 until convergence [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def distributed_nerf_optimization(robots, neighbors, images, depth_net, gamma, rho, max_iters, lr):
    """
    robots: list of dicts with keys: id, images, init_pose, theta, T_ig, psi, y
    neighbors: dict mapping robot_id -> list of neighbor_ids
    images: dict mapping robot_id -> list of image arrays
    depth_net: function returning raw depth array from image
    gamma: float
    rho: float
    max_iters: int
    lr: float (learning rate for local gradient descent)
    """
    def compute_gradients(loss_fn, params):
        # Standard gradient computation for the local augmented loss [G]
        eps = 1e-5
        grads = []
        for p in params:
            grad = np.zeros_like(p)
            flat_p = p.flatten()
            flat_grad = grad.flatten()
            for idx in range(len(flat_p)):
                flat_p[idx] += eps
                loss_plus = loss_fn(flat_p)
                flat_p[idx] -= 2 * eps
                loss_minus = loss_fn(flat_p)
                flat_p[idx] += eps
                flat_grad[idx] = (loss_plus - loss_minus) / (2 * eps)
            grads.append(grad)
        return grads

    def nerf_forward(theta, T, imgs):
        # Standard NeRF forward pass returning rendered RGB and depth arrays [G]
        # Placeholder for actual NeRF rendering logic
        return [np.zeros_like(img) for img in imgs], [np.zeros_like(img) for img in imgs]

    # Initialization
    for r in robots:
        r['theta'] = np.zeros_like(r['init_pose'].flatten())
        r['T_ig'] = r['init_pose']
        r['psi'] = {'scale': np.ones(len(r['images'])), 'shift': np.zeros(len(r['images']))}
        r['y'] = np.zeros_like(r['theta'])

    z = {(i, j): np.zeros_like(robots[0]['theta']) for i in robots for j in neighbors[i['id']]}

    for k in range(max_iters):
        # Step 1: Local Subproblem Update (Parallel)
        local_updates = {}
        for r in robots:
            raw_depths = [depth_net(img) for img in r['images']]
            corrected_depths = [r['psi']['scale'][m] * d + r['psi']['shift'][m] for m, d in enumerate(raw_depths)]

            def local_augmented_loss(flat_params):
                theta, T, psi = flat_params[0], flat_params[1], flat_params[2]
                rendered_rgb, rendered_depth = nerf_forward(theta, T, r['images'])
                rgb_loss = sum(np.sum((img - r_rgb)**2) for img, r_rgb in zip(r['images'], rendered_rgb))
                depth_loss = sum(np.sum((c_d - r_d)**2) for c_d, r_d in zip(corrected_depths, rendered_depth))
                base_loss = rgb_loss + gamma * depth_loss

                penalty = 0.0
                for nid in neighbors[r['id']]:
                    z_val = z[(r['id'], nid)]
                    penalty += rho * 0.5 * np.sum((theta - z_val)**2)

                dual_term = np.sum(theta * r['y'])
                return base_loss + dual_term + penalty

            flat_params = [r['theta'], r['T_ig'].flatten(), np.concatenate([r['psi']['scale'], r['psi']['shift']])]
            grads = compute_gradients(local_augmented_loss, flat_params)
            new_flat_params = [p - lr * g for p, g in zip(flat_params, grads)]
            local_updates[r['id']] = {
                'theta': new_flat_params[0],
                'T_ig': new_flat_params[1].reshape(r['T_ig'].shape),
                'psi': {'scale': new_flat_params[2][:len(r['images'])], 'shift': new_flat_params[2][len(r['images']):]}
            }

        # Update local variables
        for r in robots:
            r['theta'] = local_updates[r['id']]['theta']
            r['T_ig'] = local_updates[r['id']]['T_ig']
            r['psi'] = local_updates[r['id']]['psi']

        # Step 2: Auxiliary Variable Update (Central Collector)
        for r in robots:
            neighbor_ids = neighbors[r['id']]
            theta_vals = [local_updates[nid]['theta'] for nid in neighbor_ids]
            y_vals = [next(rob for rob in robots if rob['id'] == nid)['y'] for nid in neighbor_ids]
            avg_theta = np.mean(theta_vals, axis=0)
            avg_y = np.mean(y_vals, axis=0)
            for nid in neighbor_ids:
                z[(r['id'], nid)] = avg_theta + avg_y / rho

        # Step 3: Dual Variable Update (Local)
        for r in robots:
            for nid in neighbors[r['id']]:
                z_val = z[(r['id'], nid)]
                r['y'] = r['y'] + rho * (r['theta'] - z_val)

    return robots
```

**Edge Cases and Pitfalls**
*   **Pose Optimization:** Camera rotation is in $SO(3)$ space, requiring axis-angle representation to avoid singularities [S1].
*   **Depth Consistency:** Mono-depth maps from off-the-shelf networks require scale and shift correction to align with rendered depth [S1].
*   **Communication:** The method assumes a connected communication graph among robots. Disconnected components will converge to separate local NeRFs [S1].
*   **Convergence:** The penalty factor $\rho$ affects convergence speed. A value not specified in the sources is used [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method performs local gradient descent in parallel and a central averaging step [S1].
*   **Memory Complexity:** Each robot stores its own copy of the NeRF parameters $\theta_i$, poses $T_{ig}$, and depth parameters $\psi^i$ [S1].
*   **Strengths:** Enables collaborative mapping in challenging environments where broad communication is not feasible, as only local neighbor communication is required for the graph structure, though a central collector is used for the auxiliary variable update [S1]. Preserves data privacy as raw data is not shared [S1].
*   **Limitations:** Requires a central fusion center for the auxiliary variable update, which can be a bottleneck. Convergence depends on the choice of $\rho$ and the connectivity of the robot network [S1].

## Background
Di-NeRF was introduced in a 2024 paper published in *IEEE Robotics and Automation Letters* by Asadi et al. [S1]. It addresses the challenge of multi-robot simultaneous localization and mapping (SLAM) and collaborative scene reconstruction, where robots must learn a global representation without sharing raw sensor data, which is often impractical due to bandwidth constraints or privacy concerns [S1]. The method builds on the Alternating Direction Method of Multipliers (ADMM) and specifically uses Consensus ADMM (C-ADMM) to handle the distributed nature of the optimization problem [S1].

## Sources
[S1] Di-NeRF: Distributed NeRF for Collaborative Learning With Relative Pose Refinement, https://doi.org/10.1109/lra.2024.3474551, fetched 2026-10-26

# Rendering-Guided Regularization for SLAM

Also called: Gaussian parameter regularization, L_reg regularization

## Overview
This method introduces a regularization term to the mapping loss in 3D Gaussian Splatting SLAM to prevent the model from "forgetting" previously observed geometry when optimizing for the current frame [S1]. Unlike original 3D Gaussian Splatting which requires queuing all frames for random selection, this approach allows the use of a small keyframe buffer, making it suitable for online continual mapping [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current frame image, camera pose, existing 3D Gaussian parameters, and a small keyframe buffer [S1].
*   **Outputs:** Updated 3D Gaussian parameters and camera pose [G].

**Data Structures:**
Each Gaussian $i$ maintains additional state variables $\Delta_i$ to track sensitivity and history [S1]:
*   $N^{seen}_i$: An integer counter recording the number of times this Gaussian has been involved in optimization [S1].
*   $\Sigma_{s_i}$: Accumulated sum of gradients of the mapping loss with respect to the scale parameter $s_i$ [S1].
*   $\Sigma_{c_i}$: Accumulated sum of gradients of the mapping loss with respect to the color parameter $c_i$ [S1].
*   $\Sigma_{d_i}$: Accumulated sum of gradients of the mapping loss with respect to the depth parameter $d_i$ [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize Gaussian parameters and $\Delta_i$ [S1].
2.  **Optimization Loop:** For each new frame to be optimized:
    a.  **Calculate Regularization Loss ($L_{reg}$):** Compute the regularization term based on the difference between current parameters and parameters from the previous step ($t-1$), weighted by importance weights $\Omega$ [S1].
    b.  **Update Importance Weights:** After training on the current frame, update the importance weights $\Omega$ by averaging the gradients of the mapping loss with respect to the parameters over the number of times the Gaussian has been seen [S1].
    c.  **Minimize Total Loss:** Minimize the combined loss $L'_{mapping} = L_{mapping} + L_{reg}$ using gradient descent to update Gaussian parameters and camera pose [S1].
3.  **Iteration:** Repeat for subsequent frames [S1].

**Formulas:**
The regularization loss $L_{reg}$ is defined as [S1]:
$$
L_{reg} = \sum_{i \in G} \Omega_{s_i} |s_{i,t} - s^*_{i}| + \Omega_{c_i} |r_{i,t} - r^*_{i}| + \Omega_{d_i} |z_{i,t} - z^*_{i}|
$$
Where:
*   $G$ is the set of Gaussians involved in the optimization for the current frame [S1].
*   $s_{i,t}, r_{i,t}, z_{i,t}$ are the scale, color, and depth parameters to be optimized at step $t$ [S1].
*   $s^*_{i}, r^*_{i}, z^*_{i}$ are the current parameter values (values achieved after step $t-1$) [S1].
*   $\Omega_{s_i}, \Omega_{c_i}, \Omega_{d_i}$ are the importance weights for scale, color, and depth, respectively [S1].

The final loss function used in the mapping is [S1]:
$$
L'_{mapping} = L_{mapping} + L_{reg}
$$

The importance weight $\Omega_{s_i}$ for the scale parameter is calculated as [S1]:
$$
\Omega_{s_i} = \frac{1}{N^{seen}_i} \sum_{j=1}^{N^{seen}_i} \left| \frac{\partial L_{mapping}}{\partial s_i} \right|_j
$$
Similar formulas apply for $\Omega_{c_i}$ and $\Omega_{d_i}$ using their respective gradient sums [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_gaussians(gaussians):
    for g in gaussians:
        g.N_seen = 0
        g.Sigma_s = 0.0
        g.Sigma_c = 0.0
        g.Sigma_d = 0.0
        g.prev_s = g.s
        g.prev_c = g.c
        g.prev_d = g.d

def compute_importance_weights(gaussians):
    for g in gaussians:
        if g.N_seen > 0:
            g.Omega_s = g.Sigma_s / g.N_seen
            g.Omega_c = g.Sigma_c / g.N_seen
            g.Omega_d = g.Sigma_d / g.N_seen
        else:
            g.Omega_s = 0.0
            g.Omega_c = 0.0
            g.Omega_d = 0.0

def compute_regularization_loss(gaussians):
    L_reg = 0.0
    for g in gaussians:
        L_reg += g.Omega_s * abs(g.s - g.prev_s)
        L_reg += g.Omega_c * abs(g.c - g.prev_c)
        L_reg += g.Omega_d * abs(g.d - g.prev_d)
    return L_reg

def optimize_frame(gaussians, current_frame, keyframe_buffer, learning_rate):
    # 1. Render current frame and compute mapping loss L_mapping
    rendered_image = render_scene(gaussians, current_frame.pose, keyframe_buffer)
    L_mapping = compute_rendering_error(rendered_image, current_frame.image)
    
    # 2. Compute regularization loss L_reg
    L_reg = compute_regularization_loss(gaussians)
    
    # 3. Total loss
    L_total = L_mapping + L_reg
    
    # 4. Backward pass to get gradients for L_total
    grads_total = compute_gradients(L_total, gaussians)
    
    # 5. Update Gaussians using gradient descent
    for g in gaussians:
        g.s -= learning_rate * grads_total.s
        g.c -= learning_rate * grads_total.c
        g.d -= learning_rate * grads_total.d
        
        # 6. Accumulate absolute gradients of L_mapping for importance weights
        # Gradients of L_mapping are extracted from the backward pass of L_mapping
        grads_mapping = compute_gradients(L_mapping, gaussians)
        if g in gaussians: # G is the set of Gaussians involved in current frame
            g.Sigma_s += abs(grads_mapping.s)
            g.Sigma_c += abs(grads_mapping.c)
            g.Sigma_d += abs(grads_mapping.d)
            g.N_seen += 1
            
        # 7. Store current parameters as previous for next step
        g.prev_s = g.s
        g.prev_c = g.c
        g.prev_d = g.d
        
    # 8. Update importance weights for next iteration
    compute_importance_weights(gaussians)
    
    return gaussians
```

**Parameters:**
*   **Keyframe Buffer Size:** Small, significantly smaller than the total number of frames [S1]. Exact size is not given in the sources.
*   **Learning Rate:** Not given in the sources.
*   **Optimizer:** Not given in the sources, but gradient descent is implied [S1].

**Edge Cases and Pitfalls:**
*   **Floaters:** Without regularization, artifacts such as floaters appear at the edges of the generated image when processing many frames, as the map forgets previous observations [S1].

## Operating characteristics
*   **Time Complexity:** Reduces processing time compared to optimizing with multiple previous frames, as only a small keyframe buffer is maintained [S1]. However, it adds overhead for computing and updating importance weights [S1].
*   **Memory Complexity:** Increases memory usage per Gaussian by storing $\Delta_i$ (4 additional fields) [S1].
*   **Measured Performance:** On the Room0 Replica dataset with a V100 GPU, the method achieves better reconstruction and tracking accuracy compared to no regularization [S1]. Runtime results are reported in Table V of the source, but specific numbers are not provided in the notes [S1].
*   **Strengths:** Prevents forgetting, allows small keyframe buffer, suitable for online continual mapping, reduces floaters [S1].
*   **Limitations:** Requires additional state per Gaussian, adds computational overhead for weight updates [S1].
*   **When to use:** Online SLAM with 3D Gaussian Splatting where memory and processing time are constrained, and forgetting is a concern [S1].

## Background
This method was introduced in the paper "High-Fidelity SLAM Using Gaussian Splatting with Rendering-Guided Densification and Regularized Optimization" [S1]. It addresses the limitation of original 3D Gaussian Splatting, which queues all frames for random selection, leading to long processing times unsuitable for online applications [S1]. The method builds on [Adaptive Spatio-Temporal 3D Gaussian Splatting](9535-adaptive-spatio-temporal-3d-gaussian-splatting.md) by adding a regularization term to the mapping loss [S1].

## Sources
[S1] High-Fidelity SLAM Using Gaussian Splatting with Rendering-Guided Densification and Regularized Optimization, https://core.ac.uk/download/685139838.pdf, fetched 2026-10-31

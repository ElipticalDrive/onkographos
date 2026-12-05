# SteepGS (Steepest Gaussian Splatting)

Also called: Steepest Descent Density Control for Compact 3D Gaussian Splatting

## Overview
SteepGS is a density control method for 3D Gaussian Splatting that reduces the number of Gaussian primitives by approximately 50% without sacrificing rendering quality [S1]. It addresses the inefficiency of standard adaptive density control, which often generates redundant points in regions that do not require high-frequency detail [S1]. Unlike standard methods that rely primarily on gradient magnitude or opacity thresholds, SteepGS integrates a steepest descent splitting criterion based on accumulated splitting matrices, focusing splitting operations on areas that require more geometric detail [S1].

## How it works
SteepGS operates by estimating splitting matrices on the fly in a mini-batch manner and using accumulated matrices to decide splitting [S1].

**Inputs and Outputs:**
*   **Input:** Initial point cloud of Gaussians $\theta = \{(\theta^{(i)}, o^{(i)})\}_{i=1}^{|\theta|}$, where $\theta^{(i)}$ represents the geometric parameters (position, scale, rotation) and $o^{(i)}$ is the opacity [S1].
*   **Input:** Loss function $\mathcal{L}(\theta)$ associated with a training set $\mathcal{D}(\mathcal{X})$ [S1].
*   **Input:** Step size $\epsilon > 0$ [S1].
*   **Input:** Splitting matrix threshold $\varepsilon_{split} \leq 0$ [S1].
*   **Input:** Total number of iterations $T$ [S1].
*   **Input:** Densification interval $T_{split}$ [S1].
*   **Output:** Updated set of Gaussians with optimized parameters and reduced count [S1].

**Data Structures:**
For each Gaussian $i$, the method maintains:
*   $G^{(i)}$: Accumulated gradient vector with respect to parameters $\theta^{(i)}$ [S1].
*   $S^{(i)}$: Accumulated splitting matrix computed as $S^{(i)} \leftarrow S^{(i)} + \partial_{\sigma^{(i)}} \ell(\theta, x) \nabla^2 \sigma(\theta^{(i)}, x)$ [S1].

**Algorithm Steps:**
The algorithm iterates through training steps $t = 1, \dots, T$ [S1].

1.  **Check Densification Interval:** If $t \bmod T_{split} \neq 0$, the method performs standard optimization steps. If $t \bmod T_{split} == 0$, it performs densification (splitting) decisions [S1].
2.  **Optimization Step (Non-splitting):**
    *   Sample a batch of data points $x \sim \mathcal{D}(\mathcal{X})$ [S1].
    *   Compute the loss $\mathcal{L}(\theta, x)$ [S1].
    *   For each Gaussian $i$:
        *   Update parameters $\theta^{(i)}, o^{(i)}$ via standard gradient descent [S1].
        *   Accumulate gradients: $G^{(i)} \leftarrow G^{(i)} + \nabla_{\theta^{(i)}} \mathcal{L}(\theta, x)$ [S1].
        *   Accumulate splitting matrix: $S^{(i)} \leftarrow S^{(i)} + \partial_{\sigma^{(i)}} \ell(\theta, x) \nabla^2 \sigma(\theta^{(i)}, x)$ [S1].
3.  **Densification Step (Splitting):**
    *   For each Gaussian $i$:
        *   Compute average gradient and splitting matrix: $G^{(i)} \leftarrow G^{(i)} / T_{split}$, $S^{(i)} \leftarrow S^{(i)} / T_{split}$ [S1].
        *   Compute the smallest eigenvalue $\lambda$ and its associated eigenvector $\delta$ for the splitting matrix $S^{(i)}$:
            $$ \lambda \leftarrow \lambda_{min}(S^{(i)}), \quad \delta \leftarrow v_{min}(S^{(i)}) $$
        *   If the condition on $G^{(i)}$ and $\lambda < \varepsilon_{split}$ is met, replace the Gaussian with offspring [S1].
        *   Reset accumulators $G^{(i)}$ and $S^{(i)}$ for the next interval [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def steepgs_training(theta, loss_fn, dataset, epsilon, epsilon_split, T, T_split):
    # theta: list of Gaussian objects with attributes .params, .scale, .opacity
    # loss_fn: callable returning scalar loss given theta and batch
    # dataset: iterable yielding batches x
    # epsilon: step size > 0
    # epsilon_split: threshold <= 0
    # T: total iterations
    # T_split: densification interval
    
    # Initialize accumulators
    for g in theta:
        g.grad_accum = np.zeros_like(g.params)
        g.split_matrix_accum = np.zeros(g.scale_hessian_shape)
        
    for t in range(1, T + 1):
        if t % T_split != 0:
            # Optimization Step
            batch = next(iter(dataset))
            loss = loss_fn(theta, batch)
            
            for g in theta:
                # Compute gradients and splitting matrix term
                grad = np.gradient(loss, g.params)
                split_term = (np.gradient(loss, g.scale) * np.hessian(g.scale, g.params))
                
                # Update parameters via standard gradient descent
                g.params = g.params - epsilon * grad
                
                # Accumulate
                g.grad_accum += grad
                g.split_matrix_accum += split_term
        else:
            # Densification Step
            new_gaussians = []
            
            for g in theta:
                # Average accumulators
                avg_grad = g.grad_accum / T_split
                avg_split_matrix = g.split_matrix_accum / T_split
                
                # Compute smallest eigenvalue and eigenvector
                eigenvalues, eigenvectors = np.linalg.eig(avg_split_matrix)
                min_idx = np.argmin(eigenvalues)
                lambda_min = eigenvalues[min_idx]
                delta = eigenvectors[:, min_idx]
                
                # Check splitting condition
                # Note: The exact gradient condition is not specified in the sources [S1]
                if lambda_min < epsilon_split:
                    # Replace Gaussian with offspring
                    # Note: The exact offspring placement logic is not specified in the sources [S1]
                    offspring = split_gaussian(g, delta, lambda_min)
                    new_gaussians.extend(offspring)
                else:
                    new_gaussians.append(g)
                
                # Reset accumulators
                g.grad_accum = np.zeros_like(g.params)
                g.split_matrix_accum = np.zeros(g.scale_hessian_shape)
            
            theta = new_gaussians
            
    return theta
```

**Parameters:**
*   $\varepsilon_{split}$: Splitting matrix threshold. Sources specify $\varepsilon_{split} \leq 0$ [S1].
*   $T_{split}$: Densification interval. Value not given in the sources.
*   $\epsilon$: Step size. Value not given in the sources.

**Edge Cases and Pitfalls:**
*   The pseudocode loops are executed in parallel for efficiency [S1].
*   The method can be integrated with other point selection criteria, such as the gradient-based strategy used in the original Adaptive Density Control (ADC) [S1].
*   Precision issues may arise when computing eigenvalues of accumulated splitting matrices; numerical stability should be monitored [G].

## Operating characteristics
*   **Efficiency:** SteepGS reduces the number of Gaussian points by 50% compared to standard methods without sacrificing rendering quality [S1].
*   **Comparison:** The original adaptive density control allocates splitting to the backrest of objects, resulting in approximately four times as many splitting points as SteepGS [S1]. SteepGS focuses splitting on areas that require more detail, enhancing efficiency [S1].
*   **Complexity:** The method adds the computational cost of accumulating and decomposing the splitting matrix (Hessian) for each Gaussian at regular intervals [S1].

## Background
*   **Origin:** The splitting steepest descent method was introduced by Lemeng Wu, Dilin Wang, and Qiang Liu in "Splitting steepest descent for growing neural architectures" (NeurIPS 2019) [S1].
*   **Development:** SteepGS applies this concept to 3D Gaussian Splatting to address inefficiencies in densification, such as redundant points leading to high memory usage and slower performance [S1].
*   **Usage:** It is used in practical applications requiring compact 3D Gaussian representations for real-time, high-resolution novel view synthesis [S1].

## Sources
[S1] Steepest Descent Density Control for Compact 3D Gaussian Splatting, https://arxiv.org/abs/2505.05587, fetched 2026-10-26

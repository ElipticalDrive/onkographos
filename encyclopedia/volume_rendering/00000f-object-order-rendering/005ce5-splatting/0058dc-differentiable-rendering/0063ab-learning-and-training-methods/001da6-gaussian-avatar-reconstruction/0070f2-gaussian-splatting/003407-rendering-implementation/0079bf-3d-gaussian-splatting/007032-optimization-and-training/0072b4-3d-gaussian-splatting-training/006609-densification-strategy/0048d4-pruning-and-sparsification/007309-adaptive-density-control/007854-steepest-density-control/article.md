# Steepest Density Control

Also called: SteepGS, Steepest Descent Density Control (SD-ADC), Steepest Gaussian Splitting, Steepest Splitting Descent

## Overview
Steepest Density Control (SDC) is a principled densification strategy for 3D Gaussian Splatting that replaces heuristic variance-based splitting with a condition derived from second-order loss approximations [S1]. It identifies Gaussian primitives trapped in saddle points—where gradients are insufficient to reduce loss—and splits them into two offspring displaced along the steepest descent directions defined by the splitting matrix's smallest eigenvalue [S1]. Unlike standard Adaptive Density Control (ADC) which splits based on gradient variance, SDC splits only when the gradient norm is small and the splitting matrix is not positive semi-definite, achieving over a 50% reduction in Gaussian points while maintaining high rendering quality [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Initial set of Gaussians $\theta = \{(\theta^{(i)}, o^{(i)})\}_{i=1}^{|\theta|}$, where $\theta^{(i)}$ contains parameters (typically mean position $\mathbf{p}^{(i)}$) and $o^{(i)}$ is opacity; training dataset $\mathcal{D}(\mathcal{X})$; loss function $\mathcal{L}(\theta, x)$; stepsize $\epsilon > 0$; splitting threshold $\varepsilon_{split} \leq 0$; gradient norm threshold $\varepsilon_{grad} > 0$; total iterations $T$; densification interval $T_{split}$ [S1].
*   **Output:** Optimized set of Gaussians $\theta$ [S1].

**Data Structures:**
*   **Splitting Matrix $S^{(i)}$:** A symmetric $3 \times 3$ matrix stored per Gaussian, accumulating second-order information. Memory footprint is $\mathcal{O}(n \cdot 3^2)$ [S1].
*   **Gradient Accumulator $G^{(i)}$:** A 3D vector storing the accumulated gradient vector for the current interval [S1].

**Parameters:**
*   $\varepsilon_{split}$: Threshold for the smallest eigenvalue. Typical value: $-1e-6$ [S1].
*   $\varepsilon_{grad}$: Threshold for gradient norm. Must be $> 0$ [S1].
*   $T_{split}$: Densification interval. Typical value: 100 steps [S1].
*   $\epsilon$: Step size for displacement. Typical value: $> 0$ [S1].

**Formulas:**
1.  **Hessian Approximation:** The Hessian of the projected Gaussian $\sigma_{\Pi}$ with respect to position $\mathbf{p}$ is approximated as [S1]:
    $$ \nabla_{\mathbf{p}}^2 \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)}) \approx \sigma^{(i)} \Upsilon \Upsilon^{\top} - \sigma^{(i)} \mathbf{P}^{\top} \Pi (\Sigma^{(i)})^{-1} \mathbf{P} $$
    where $\sigma^{(i)} = \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)})$, $\mathbf{P}$ is the projection matrix, $\Pi$ is the projection operation, $\Sigma^{(i)}$ is the covariance, and $\Upsilon \triangleq \mathbf{P}^{\top} \Pi (\Sigma^{(i)})^{-1} (\mathbf{x} - \Pi (\mathbf{p}^{(i)}))$ [S1].

2.  **Splitting Matrix Accumulation:**
    $$ S^{(i)} \leftarrow S^{(i)} + \frac{\partial \ell}{\partial \sigma^{(i)}} \nabla_{\mathbf{p}}^2 \sigma_{\Pi}(\mathbf{x}; \boldsymbol{\theta}^{(i)}) $$
    where $\frac{\partial \ell}{\partial \sigma^{(i)}}$ is the back-propagated loss gradient w.r.t the Gaussian's contribution [S1].

3.  **Eigendecomposition (3x3):** For a symmetric matrix $\mathbf{A}$, eigenvalues $\alpha$ are found via [S1]:
    *   $q = \operatorname{tr}(\mathbf{A})/3$
    *   $p = \sqrt{\operatorname{tr}((\mathbf{A} - q\mathbf{I})^2 / 6)}$
    *   $\det(\mathbf{B}) = \det(\mathbf{A} - q\mathbf{I}) / p^3$ (where $\mathbf{A} = p\mathbf{B} + q\mathbf{I}$)
    *   $\beta_k = 2 \cos\left(\frac{1}{3} \arccos\left(\frac{\det(\mathbf{B})}{2}\right) + \frac{2k\pi}{3}\right)$ for $k=0,1,2$
    *   $\alpha_k = p \beta_k + q$
    *   The smallest eigenvalue $\lambda_{\min}$ corresponds to the minimum $\alpha_k$. The associated eigenvector $\mathbf{v}_{\min}$ is the eigenvector corresponding to $\lambda_{\min}$ [S1].

**Numbered Steps:**
1.  Initialize $G^{(i)} = \mathbf{0}$ and $S^{(i)} = \mathbf{0}$ for all $i$ [S1].
2.  Loop for training step $t = 1$ to $T$:
3.  If $t \bmod T_{split} \neq 0$:
4.  Sample batch $x \sim \mathcal{D}(\mathcal{X})$ and compute loss $\mathcal{L}(\theta, x)$ [S1].
5.  For each Gaussian $i$:
6.  Update parameters $\theta^{(i)}, o^{(i)}$ via standard gradient descent using $\nabla_{\theta^{(i)}} \mathcal{L}$ [S1].
7.  Accumulate gradient: $G^{(i)} \leftarrow G^{(i)} + \nabla_{\theta^{(i)}} \mathcal{L}$ [S1].
8.  Compute Hessian approximation $\nabla_{\mathbf{p}}^2 \sigma_{\Pi}$ using current $\theta^{(i)}$ and $x$ [S1].
9.  Accumulate splitting matrix: $S^{(i)} \leftarrow S^{(i)} + \frac{\partial \ell}{\partial \sigma^{(i)}} \nabla_{\mathbf{p}}^2 \sigma_{\Pi}$ [S1].
10. Else (if $t \bmod T_{split} == 0$):
11. For each Gaussian $i$:
12. Normalize: $G^{(i)} \leftarrow G^{(i)} / T_{split}$, $S^{(i)} \leftarrow S^{(i)} / T_{split}$ [S1].
13. Compute $\lambda_{\min}(S^{(i)})$ and $\mathbf{v}_{\min}(S^{(i)})$ using the 3x3 eigendecomposition formula [S1].
14. Check splitting condition: If $\|G^{(i)}\| \leq \varepsilon_{grad}$ AND $\lambda_{\min}(S^{(i)}) < \varepsilon_{split}$:
15. Replace Gaussian $i$ with two offspring:
    *   Offspring 1: $\theta^{(i)} + \epsilon \mathbf{v}_{\min}$, opacity $o^{(i)}/2$ [S1].
    *   Offspring 2: $\theta^{(i)} - \epsilon \mathbf{v}_{\min}$, opacity $o^{(i)}/2$ [S1].
16. Reset $G^{(i)} = \mathbf{0}$ and $S^{(i)} = \mathbf{0}$ for the new offspring [G].
17. Else:
18. Reset $G^{(i)} = \mathbf{0}$ and $S^{(i)} = \mathbf{0}$ for the next interval [G].
19. Return final $\theta$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def steepest_density_control(gaussians, dataset, loss_func, epsilon, epsilon_split, epsilon_grad, T, T_split):
    # Initialize accumulators: G[i] is a 3D vector, S[i] is a 3x3 matrix
    G = [[0.0, 0.0, 0.0] for _ in gaussians]
    S = [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] for _ in gaussians]
    
    for t in range(1, T + 1):
        if t % T_split != 0:
            # Standard training step
            x = dataset[random.randint(0, len(dataset) - 1)]
            loss = loss_func(gaussians, x)
            
            for i in range(len(gaussians)):
                # Standard gradient descent update
                grad = compute_gradient(gaussians[i], x)
                gaussians[i].update(grad)
                
                # Accumulate gradient for compactest check
                G[i] = [G[i][0] + grad[0], G[i][1] + grad[1], G[i][2] + grad[2]]
                
                # Compute Hessian approximation for splitting matrix
                sigma_i = gaussians[i].projected_value(x)
                dL_d_sigma = compute_loss_gradient_wrt_sigma(loss, gaussians[i], x)
                H = approximate_hessian(gaussians[i], x)
                
                # Accumulate splitting matrix
                S[i] = matrix_add(S[i], scalar_matrix_multiply(H, dL_d_sigma))
        else:
            # Densification step
            for i in range(len(gaussians)):
                # Average over the interval
                G[i] = [G[i][0] / T_split, G[i][1] / T_split, G[i][2] / T_split]
                S[i] = matrix_divide(S[i], T_split)
                
                # Compute smallest eigenvalue and eigenvector
                lambda_min, v_min = compute_smallest_eigenpair(S[i])
                
                # Compactest Splitting Condition
                if vector_norm(G[i]) <= epsilon_grad and lambda_min < epsilon_split:
                    # Split into two offspring
                    old_gaussian = gaussians.pop(i)
                    
                    # Offspring 1
                    g1 = Gaussian()
                    g1.position = vector_add(old_gaussian.position, scalar_vector_multiply(v_min, epsilon))
                    g1.opacity = old_gaussian.opacity / 2.0
                    copy_parameters(g1, old_gaussian)
                    
                    # Offspring 2
                    g2 = Gaussian()
                    g2.position = vector_sub(old_gaussian.position, scalar_vector_multiply(v_min, epsilon))
                    g2.opacity = old_gaussian.opacity / 2.0
                    copy_parameters(g2, old_gaussian)
                    
                    gaussians.insert(i, g1)
                    gaussians.insert(i + 1, g2)
                    
                    # Reset accumulators for new offspring
                    G.insert(i, [0.0, 0.0, 0.0])
                    S.insert(i, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
                    G.insert(i + 1, [0.0, 0.0, 0.0])
                    S.insert(i + 1, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
                else:
                    # Reset accumulators for next interval
                    G[i] = [0.0, 0.0, 0.0]
                    S[i] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                    
    return gaussians

# Helper functions for linear algebra and standard operations
def compute_gradient(gaussian, x):
    # Computes backpropagated gradient w.r.t position parameters [G]
    return [0.0, 0.0, 0.0]

def compute_loss_gradient_wrt_sigma(loss, gaussian, x):
    # Returns dL/d_sigma from backpropagation [G]
    return 0.0

def approximate_hessian(gaussian, x):
    sigma = gaussian.projected_value(x)
    P = gaussian.projection_matrix
    Sigma_inv = gaussian.covariance.inverse()
    p = gaussian.position
    
    diff = vector_sub(x, matrix_vector_multiply(P, p))
    Upsilon = matrix_vector_multiply(matrix_transpose(P), matrix_vector_multiply(Sigma_inv, diff))
    
    term1 = outer_product(Upsilon, Upsilon)
    term2 = matrix_multiply(matrix_transpose(P), matrix_multiply(Sigma_inv, P))
    H = scalar_matrix_multiply(term1, sigma)
    H = matrix_sub(H, scalar_matrix_multiply(term2, sigma))
    return H

def compute_smallest_eigenpair(A):
    tr_A = matrix_trace(A)
    q = tr_A / 3.0
    
    A_shifted = matrix_sub(A, scalar_matrix_multiply(identity_matrix(3), q))
    A_shifted_sq = matrix_multiply(A_shifted, A_shifted)
    p = math.sqrt(matrix_trace(A_shifted_sq) / 6.0)
    
    if p < 1e-8:
        return q, [1.0, 0.0, 0.0]
        
    B = matrix_divide(A_shifted, p)
    det_B = matrix_determinant(B)
    
    cos_arg = max(-1.0, min(1.0, det_B / 2.0))
    
    eigenvalues_alpha = []
    for k in range(3):
        angle = (1.0/3.0) * math.acos(cos_arg) + (2 * k * math.pi) / 3.0
        beta = 2 * math.cos(angle)
        eigenvalues_alpha.append(p * beta + q)
        
    min_idx = 0
    for idx in range(1, 3):
        if eigenvalues_alpha[idx] < eigenvalues_alpha[min_idx]:
            min_idx = idx
    lambda_min = eigenvalues_alpha[min_idx]
    
    # Compute eigenvector for lambda_min
    M = matrix_sub(A, scalar_matrix_multiply(identity_matrix(3), lambda_min))
    v_min = compute_eigenvector(M)
    
    return lambda_min, v_min

def compute_eigenvector(M):
    r1 = M[0]
    r2 = M[1]
    v = cross_product(r1, r2)
    if vector_norm(v) < 1e-6:
        v = cross_product(r1, M[2])
    return normalize_vector(v)

# Standard math/vector operations assumed available [G]
```

## Operating characteristics
*   **Time Complexity:** Computing the minimum eigenvalue and eigenvector for $3 \times 3$ matrices is $\mathcal{O}(1)$ using the root formula [S1]. The splitting matrix accumulation is $\mathcal{O}(1)$ per Gaussian per step [S1].
*   **Memory Complexity:** Storing splitting matrices requires $\mathcal{O}(n \cdot 3^2)$ memory, where $n$ is the number of Gaussians [S1].
*   **Performance:** On the Deep Blending Playroom scene, SteepGS uses 1,107,604 points vs. 3DGS's 2,320,830 points, achieving a PSNR of 30.447 vs. 29.209 [S1]. It achieves over a 50% reduction in Gaussian points while maintaining high rendering quality [S1].
*   **Strengths:** Provably maximizes loss reduction per split; prevents redundant Gaussians by splitting only when gradient is small; computationally efficient due to per-point partial Hessian [S1].
*   **Limitations:** Requires computation of Hessian approximation; relies on accurate gradient and Hessian estimates; splitting is less efficient for large gradients ($\mathcal{O}(\epsilon^2)$ vs $\mathcal{O}(\epsilon)$) [S1].

## Background
Steepest Density Control (SDC), implemented as SteepGS, was introduced by Wei et al. in 2025 [S1]. It addresses the limitations of heuristic density control methods in 3D Gaussian Splatting by providing a theoretical foundation based on non-convex optimization [S1]. The method analyzes the loss behavior after splitting by introducing the "splitting matrix," which links the first-order gradient to the Hessian [S1]. It demonstrates that splitting is crucial for escaping saddle points and that the optimal split involves two offspring displaced along the steepest descent direction [S1].

## Sources
[S1] Steepest Descent Density Control for Compact 3D Gaussian Splatting, https://arxiv.org/abs/2505.05587, fetched 2026-10-26

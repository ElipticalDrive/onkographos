# Silhouette-based Mesh Optimization

Also called: Shape Optimization Experiment

## Overview
Silhouette-based Mesh Optimization is a shape optimization task that adjusts a mesh's geometry to match the 2D silhouette of a target object [S1]. It treats mesh vertices as differentiable parameters and minimizes a silhouette difference metric through gradient-based optimization [S1].

## How it works
**Inputs:**
- Target silhouette masks from 24 azimuths (rendered via a hard renderer) [S1].
- Initial mesh geometry (typically a sphere) [S1].
- Differentiable renderer configuration (probability distribution $F$, T-conorm, temperature $\tau$) [S1].

**Outputs:**
- Optimized mesh vertices [S1].

**Data Structures:**
- Mesh: Vertices $V$ (tensors), triangle indices $I$ [S1].
- Renderer: Configured with distribution $F$, T-conorm, and temperature $\tau$ [S1].

**Parameters:**
- Optimizer: Adam with $\beta_1 = 0.5, \beta_2 = 0.95$ [S1].
- Learning rates: $\lambda \in \{10^{-1.25}, 10^{-1.5}, 10^{-1.75}\}$ [S1].
- Temperatures: $\tau \in \{10^{-0.1 \cdot n} \mid n \in \mathbb{N}, 0 \le n \le 80\}$ [S1].
- Optimization budget: 100 steps [S1].

**Steps:**
1. Initialize mesh vertices as a sphere [S1].
2. Render the target object from 24 azimuths using a hard renderer to generate target silhouette masks [S1].
3. For each renderer configuration in the evaluation grid, perform a grid search over the specified learning rates and temperatures [S1].
4. For each hyperparameter combination, optimize the mesh vertices for 100 steps by minimizing the silhouette difference loss [S1].
5. Evaluate the optimized mesh from five elevation angles $\{-60^\circ, -30^\circ, 0^\circ, 30^\circ, 60^\circ\}$ as independent runs and average the results [S1].

**Formulas:**
- Silhouette loss: $L = \frac{1}{N} \sum_{i=1}^{N} \| S_{\text{rendered}}(i) - S_{\text{target}}(i) \|^2$, where $S$ denotes the binary silhouette mask and $N$ is the number of pixels [G].
- Adam update: $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$, $\hat{m}_t = m_t / (1-\beta_1^t)$, $\hat{v}_t = v_t / (1-\beta_2^t)$, $V \leftarrow V - \lambda \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ [G].

**Edge Cases and Pitfalls:**
- Limiting optimization to 100 steps is critical to evaluate gradient quality, as longer runs can solve the task with any differentiable renderer [S1].
- Extreme scale hyperparameter values are never optimal, requiring a fine-grained grid search [S1].
- The evaluation is computationally expensive, involving 1,242 renderer instances (distributions $\times$ T-conorms) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def silhouette_optimization(target_silhouettes_24_azimuths, initial_sphere_vertices, renderer_configs):
    vertices = initial_sphere_vertices.clone().requires_grad_(True)
    best_loss = float('inf')
    best_vertices = None
    
    for lr in [10**-1.25, 10**-1.5, 10**-1.75]:
        for n in range(81):
            tau = 10**(-0.1 * n)
            for config in renderer_configs:
                # Adam state initialization (beta1=0.5, beta2=0.95)
                m = torch.zeros_like(vertices)
                v = torch.zeros_like(vertices)
                
                for step in range(100):
                    vertices.grad.zero_()
                    total_loss = 0.0
                    
                    # Render mesh from 24 azimuths and compute silhouette difference
                    for azimuth in range(24):
                        rendered = render_mesh(vertices, config, tau, azimuth)
                        target = target_silhouettes_24_azimuths[azimuth]
                        # Silhouette loss is the pixel-wise difference between rendered and target masks [G]
                        loss = torch.mean((rendered - target)**2)
                        total_loss += loss
                    
                    total_loss.backward()
                    
                    # Adam update step
                    grad = vertices.grad
                    m = 0.5 * m + 0.5 * grad
                    v = 0.95 * v + 0.05 * grad**2
                    m_hat = m / (1 - 0.5**(step + 1))
                    v_hat = v / (1 - 0.95**(step + 1))
                    vertices.data -= lr * m_hat / (torch.sqrt(v_hat) + 1e-8)
                    
                # Evaluate from 5 elevation angles as independent runs
                eval_losses = []
                for elev in [-60, -30, 0, 30, 60]:
                    eval_rendered = render_mesh(vertices, config, tau, elevation=elev)
                    eval_target = generate_target_silhouette(elev) # Targets for evaluation angles [G]
                    eval_losses.append(torch.mean((eval_rendered - eval_target)**2))
                
                avg_eval_loss = sum(eval_losses) / 5
                
                if avg_eval_loss < best_loss:
                    best_loss = avg_eval_loss
                    best_vertices = vertices.clone().detach()
    
    return best_vertices
```

## Subtopics

### Edge Splitting
An adaptive mechanism to maintain high-frequency detail by dynamically adjusting the triangle set [S2, unofficial]. It computes view-space edge lengths for all edges and subdivides edges whose view-space length exceeds 1/5 of the image height to encourage approximately uniform view-space edge lengths [S2, unofficial]. This subdivision is performed every 100 iterations, with view-space edge lengths computed on a randomly sampled subset of 20 training views to reduce overhead [S2, unofficial]. While edge splitting maintains detail, the target primitive count is enforced separately by pruning triangles with low pixel coverage across training views [S2, unofficial].

## Operating characteristics
- **Time Complexity:** High due to gradient computation through the renderer for each optimization step and the evaluation of 1,242 renderer instances with grid searches [S1].
- **Memory Complexity:** Depends on mesh size and the number of training views stored for edge splitting evaluation (20 views) [S2, unofficial].
- **Strengths:** Effective for shape reconstruction from silhouettes; allows fine-grained control via hyperparameter search [S1].
- **Limitations:** Computationally expensive; requires a fine-grained grid search over learning rates and temperatures, as extreme scale values are never optimal [S1].
- **When to use:** When explicit mesh geometry is required and silhouette matching is the primary goal [S1].
- **When not to use:** Not given in the sources.

## Background
Originated in the GenDR paper (2022) as a shape optimization experiment to evaluate differentiable renderers [S1]. The method compares the quality of gradients produced by various distributions and T-conorms in a differentiable rendering context [S1]. The edge splitting variant was introduced in DiffSoup (2026) for extreme radiance field simplification [S2, unofficial].

## Sources
[S1] GenDR: A Generalized Differentiable Renderer, https://doi.org/10.1109/cvpr52688.2022.00397, fetched 2026-10-26
[S2] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)

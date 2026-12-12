# LRB-3-pass
Also called: LRB-3-pass (Light Tracing with Backpropagation, 3-pass)

## Overview
LRB-3-pass is a constant-memory reverse-mode differentiable light tracing method that retains all per-path sensor connections by introducing a third traversal to precompute and consume adjoint-weighted radiance sums [S1, unofficial]. It matches naive reverse-mode automatic differentiation in gradient quality (expectation) without the variance penalty of reservoir-based approximations, at the cost of an additional path replay [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Ray seeds, scene geometry/materials, and the image-space gradient of the loss function ($\delta I$) [S1, unofficial].
- **Outputs:** Gradients with respect to scene parameters ($\nabla_\theta$) [S1, unofficial].

**Data Structures:**
- **Accumulators:** A constant number of fixed-size accumulators carried per sample to store running sums, ensuring memory remains constant with respect to path length [S1, unofficial].
  - $\delta_{\text{total}}$: Scalar or spectral vector sum of adjoint-weighted radiance [S1, unofficial].
  - $\delta_{\text{rem}}$: Scalar or spectral vector remaining downstream adjoint sum [S1, unofficial].
  - (Attached Formulation only) $A_{\text{pos}}$: Position adjoint accumulator [S1, unofficial].
- **Lookup Tensor:** $\delta I$, the image-space gradient of the loss, stored as a tensor indexed by sensor coordinates [S1, unofficial].

**Numbered Steps:**
1. **Pass 1 (Primal Trace):** Trace light paths from emitters [S1, unofficial]. For each vertex $x_i$ with a valid sensor connection, splat radiance $L_i$ to the image at coordinate $u_i$ using the reconstruction filter [S1, unofficial].
2. **Gradient Computation:** Compute the image-space gradient of the loss with respect to the image buffer, resulting in the lookup tensor $\delta I$ [S1, unofficial].
3. **Pass 2 (Accumulation):** Re-trace each path from the same seed [S1, unofficial]. At every vertex $x_i$ with a valid sensor connection:
   - Read the image-space adjoint $\bar{L}_i$ from $\delta I$ at sensor coordinate $u_i$ using a filter-weighted lookup matching the reconstruction filter used during splatting [S1, unofficial].
   - Accumulate the product of the adjoint and local radiance into a running per-sample sum:
     $$ \delta_{\text{total}} = \sum_{i=1}^k \bar{L}_i \cdot L_i $$
     where $k$ is the number of sensor connections on the path [S1, unofficial]. Note: This is the sum of element-wise products, not the product of separate sums [S1, unofficial].
4. **Pass 3 (Backward/Backpropagation):** Re-trace the path a third time [S1, unofficial]. Initialize $\delta_{\text{rem}} = \delta_{\text{total}}$ [S1, unofficial]. At each vertex $x_i$:
   - Read the per-vertex adjoint $\bar{L}_i$ from $\delta I$ at $u_i$ [S1, unofficial].
   - Perform the first backward operation: compute the gradient contribution from the splat position/geometry using $\bar{L}_i$:
     $$ \nabla_{\theta} f_{\text{splat}}^{(i)} \cdot \bar{L}_i $$
   - Subtract the current vertex's contribution from the remaining sum:
     $$ \delta_{\text{rem}} \leftarrow \delta_{\text{rem}} - \bar{L}_i \cdot L_i $$
     This leaves $\delta_{\text{rem}} = \sum_{j>i} \bar{L}_j \cdot L_j$, the downstream adjoint sum [S1, unofficial].
   - Perform the second backward operation: apply the log-derivative identity using $\delta_{\text{rem}}$ as the weight:
     $$ \nabla_{\theta} f_s^{(i)} \cdot \frac{\delta_{\text{rem}}}{f_s^{(i)}} $$
     where $f_s^{(i)}$ is the scattering function value at vertex $i$ [S1, unofficial]. Because $\delta_{\text{rem}}$ already contains the radiance weighting $L_j$, a separate remaining-radiance factor is not needed [S1, unofficial].
   - Discard the AD graph for vertex $x_i$ [S1, unofficial].
   - Advance the path [S1, unofficial].

**Parameters:**
- **Accumulators:** One pair of scalar accumulators per sample (or one spectral value per sample) [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** The accumulator $\delta_{\text{total}}$ is a sum of element-wise products, and cross-terms grow with path length, so precision loss is possible if dynamic range is large [S1, unofficial].
- **Boundaries:** The lookup $\bar{L}_i$ must use the same reconstruction filter as the primal splatting to ensure consistency [S1, unofficial].
- **Degenerate Input:** If a vertex has no valid sensor connection, it is skipped in Pass 2 and Pass 3 [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lrb_3pass_backward(seed, scene, delta_I):
    # Pass 2: Accumulate delta_total
    delta_total = 0.0
    path = []
    ray = scene.ray_from_seed(seed)
    for _ in range(scene.max_depth):
        v = scene.intersect(ray)
        if v is None: break
        L, u = scene.connect_to_sensor(v, ray.throughput)
        if L is not None:
            path.append((v, L, u))
        ray = scene.advance(ray, v)
        
    for v, L, u in path:
        # Filter-weighted lookup matching primal splat
        u_diff = u.clone()
        u_diff.requires_grad_(True)
        L_bar = scene.filter_read(delta_I, u_diff)
        delta_total += torch.dot(L_bar.detach(), L)
        
    # Pass 3: Backward
    delta_rem = delta_total
    ray = scene.ray_from_seed(seed)
    for _ in range(scene.max_depth):
        v = scene.intersect(ray)
        if v is None: break
        L, u = scene.connect_to_sensor(v, ray.throughput)
        if L is not None:
            u_diff = u.clone()
            u_diff.requires_grad_(True)
            L_bar = scene.filter_read(delta_I, u_diff)
            
            # First backward: splat position/geometry gradient
            grad_splat = torch.autograd.grad(L_bar, u_diff, retain_graph=True)[0]
            scene.accumulate_gradient(grad_splat)
            
            # Subtract current contribution
            delta_rem -= torch.dot(L_bar.detach(), L)
            
            # Second backward: scattering function gradient using log-derivative
            if v.scattering_value != 0:
                grad_scatter = torch.autograd.grad(
                    v.scattering_value, v.params, 
                    grad_outputs=delta_rem / v.scattering_value, retain_graph=True
                )[0]
                scene.accumulate_gradient(grad_scatter)
                
            # Discard AD graph for this vertex
            del v.grad_fn
            
        ray = scene.advance(ray, v)
```

## Subtopics

### [Attached Formulation (ResLRB Attached / LRB-3-pass Attached)](23413-attached-formulation-reslrb-attached-lrb-3-pass-attached.md)
Extends LRB-3-pass to support gradients with respect to geometric parameters that move vertices, such as lens surfaces or specular mirrors. It tracks how geometric perturbations propagate through ray segments to shift downstream vertices and sensor coordinates. Essential for optimizing geometry in specular transport.

## Operating characteristics
- **Time Complexity:** Three path traversals per gradient evaluation [S1, unofficial]. Faster than ResLRB in most configurations [S1, unofficial]. Slower than naive AD at low path lengths due to replay overhead [S1, unofficial].
- **Memory Complexity:** Constant with respect to path length [S1, unofficial]. Stores only the adjoint tensor $\delta I$ and scalar accumulators per sample [S1, unofficial].
- **Measured Performance:** On consumer hardware, LRB-3-pass maintains a flat memory profile across all tested path lengths [S1, unofficial]. At low path lengths, naive AD is fastest [S1, unofficial]. Among adjoint methods, LRB-3-pass is generally fastest, followed by ResLRB and then LRB-2pass [S1, unofficial]. The gap widens at greater path lengths where LRB-2pass buffer overhead and LRB-3pass third traversal become significant [S1, unofficial].
- **Strengths:** Matches naive AD in gradient quality (no additional variance) [S1, unofficial]. Constant memory usage allows differentiable light tracing at path lengths where AD-based approaches are not feasible on consumer hardware [S1, unofficial].
- **Limitations:** Requires three path traversals, increasing computation time compared to two-pass methods [S1, unofficial]. The attached formulation is considerably slower due to forward ray Jacobian computation [S1, unofficial].
- **When to use:** Default choice for most practical settings where memory is constrained but gradient fidelity is critical [S1, unofficial]. Use when naive AD is too memory-intensive and ResLRB variance is unacceptable [S1, unofficial].

## Background
LRB-3-pass was introduced by Linas Beresna and Eugene Fiume from Simon Fraser University in the paper "Constant-Memory Differentiable Light Tracing" [S1, unofficial]. It was developed to address the two-pass obstruction in differentiable light tracing, where retaining all sensor connections typically requires linear memory [S1, unofficial]. The method extends the remaining-radiance pattern of PRB to light tracing by precomputing the downstream adjoint sum over all sensor connections [S1, unofficial].

## Sources
[S1] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)

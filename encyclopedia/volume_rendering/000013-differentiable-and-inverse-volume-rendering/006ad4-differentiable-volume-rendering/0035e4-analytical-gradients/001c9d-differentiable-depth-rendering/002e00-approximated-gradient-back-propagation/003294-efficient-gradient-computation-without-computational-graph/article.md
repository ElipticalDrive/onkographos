# Efficient Gradient Computation without Computational Graph

Also called: Nimier-David et al. method, custom gradient calculation, unrolled alpha-compositing with forward replay cache

## Overview
This method computes gradients for differentiable rendering by avoiding the storage of a computational graph during the forward pass, thereby significantly reducing memory footprint [S1, unofficial][S4]. Instead of recording operations for automatic differentiation, it either casts rays with gradients from the camera during backpropagation [S1, unofficial] or unrolls the compositing process to cache a compact replay trace [S3, unofficial]. It sets itself apart from standard auto-differentiation by eliminating the overhead of storing forward-pass operations, which is critical for large scenes or limited hardware [S4].

## How it works
The method operates differently depending on the specific variant employed (ray-casting vs. unrolled compositing) [S1, unofficial][S3, unofficial]. Both variants share the goal of computing $\frac{\partial \mathcal{L}}{\partial \theta}$ where $\mathcal{L}$ is the loss and $\theta$ are parameters (geometry, material, light) [S4].

### Inputs and Outputs
*   **Inputs:** Scene representation (e.g., SDF, Gaussians, Surfels) [G]. Camera parameters (position, orientation, intrinsics) [G]. Target image or loss value $\mathcal{L}$ [G]. Replay cache $S$ and counters $count(u)$ from the forward pass (for the unrolled variant) [S3, unofficial].
*   **Outputs:** Gradients $\frac{\partial \mathcal{L}}{\partial \theta}$ for all parameters [G].

### Data Structures
*   **Ray-Casting Variant (Nimier-David et al.):** Ray buffer storing ray origins and directions [G]. Gradient buffer storing accumulated gradients for scene parameters [G]. No computational graph storage for intermediate node operations [S1, unofficial].
*   **Unrolled Alpha-Compositing Variant (PocketGS):** Replay cache entry $S$ containing $\{\text{id}, C_{in}, \alpha\}$, where `id` is the sorted splat identifier, $C_{in}$ is the incoming accumulator color, and $\alpha$ is the fragment opacity [S3, unofficial]. Per-pixel counter $count(u)$ tracking valid entries for pixel $u$ [S3, unofficial]. Capacity $K_{max}$ defining the maximum number of splats per pixel [S3, unofficial].

### Steps
**Variant 1: Ray-Casting with Gradient Propagation [S1, unofficial]**
1. **Forward Pass:** Render the image normally without storing the computational graph [S1, unofficial].
2. **Backpropagation Initialization:** Initialize gradient buffers for scene parameters to zero [G].
3. **Gradient Ray Casting:** For each pixel, cast a ray from the camera and propagate gradient information along the ray instead of just color [S1, unofficial].
4. **Surface Interaction:** When a ray hits a surface (occlusion), compute the local gradient contribution [S1, unofficial].
5. **Accumulation:** Accumulate gradients into the parameter buffers [G].

**Variant 2: Unrolled Alpha-Compositing with Forward Replay Cache [S3, unofficial]**
1. **Forward Pass (Unrolling):** Depth-sort splats for each pixel [S3, unofficial]. Compute output color $C_{out}$ using explicit source-over compositing [S3, unofficial]. Store the replay trace $S = \{\text{id}, C_{in}, \alpha\}$ for each splat [S3, unofficial]. Increment $count(u)$ for each pixel $u$ [S3, unofficial].
2. **Backpropagation:** Reset only the $O(WH)$ counters $count(u)$ for each iteration, not the full $O(WH K_{max})$ cache [S3, unofficial]. For each pixel $u$, traverse the cache entries $\ell \in [0, count(u)-1]$ in reverse order (from last splat to first) [S3, unofficial]. Compute gradients using the closed-form derivatives [S3, unofficial]. Scatter $\frac{\partial \mathcal{L}}{\partial c}$ and $\frac{\partial \mathcal{L}}{\partial \alpha}$ to the canonical parameter buffer using the `id` from $S_\ell$ [S3, unofficial]. Propagate $\frac{\partial \mathcal{L}}{\partial C_{out}}$ for the next iteration using $\frac{\partial \mathcal{L}}{\partial C_{in}}$ [S3, unofficial].

### Formulas
Explicit compositing: $C_{out} = C_{in}(1 - \alpha) + \alpha c$, where $C_{in}$ is the incoming accumulator, and $(\alpha, c)$ are the fragment's opacity and color [S3, unofficial].
Gradients:
$$\frac{\partial \mathcal{L}}{\partial C_{in}} = \frac{\partial \mathcal{L}}{\partial C_{out}} (1 - \alpha)$$
$$\frac{\partial \mathcal{L}}{\partial c} = \alpha \frac{\partial \mathcal{L}}{\partial C_{out}}$$
$$\frac{\partial \mathcal{L}}{\partial \alpha} = \left\langle \frac{\partial \mathcal{L}}{\partial C_{out}}, c - C_{in} \right\rangle$$
where $\langle \cdot, \cdot \rangle$ is the per-channel inner product [S3, unofficial].

### Parameters
*   **$K_{max}$:** Per-pixel replay capacity. Not given in the sources for specific values, but implied to be a small constant [S3, unofficial].
*   **Batch Size:** Using a batch of training images at each optimization step can improve efficiency [S4].

### Edge Cases and Pitfalls
*   **Visibility Changes:** In the ray-casting variant, changes in object visibility are not differentiable and are not considered during backpropagation, making shape optimization challenging [S1, unofficial].
*   **Geometry Gradients:** Removing custom gradient calculation for geometry parameters (central points, scalings, rotations) and relying solely on gradients from a differentiable tile rasterizer causes optimization to diverge [S4].
*   **Memory Overflow:** Standard auto-differentiation can run out of memory for large scenes (e.g., ~89K primitives) [S4].
*   **Stale Entries:** In the unrolled variant, stale entries outside $count(u)$ are never read, so resetting counters is safe and avoids bandwidth-heavy cache clearing [S3, unofficial].

## Subtopics

### Greedy vertex elimination
An algorithm that finds common factors in the computational graph to optimize derivative computation, trading arithmetic operations for memory traffic [S2]. It is used in Mitsuba 2 to explore approaches between forward- and reverse-modes [S2].

### Unrolled Alpha-Compositing with Forward Replay Cache
A differentiable rendering technique that unrolls depth-sorted source-over compositing into an explicit graph and caches a compact per-pixel replay trace to avoid framebuffer readback and backward-time sequence reconstruction [S3, unofficial]. It reduces memory bandwidth usage by storing only essential quantities ($id, C_{in}, \alpha$) and resetting counters efficiently [S3, unofficial].

### Custom Gradient Calculation
A custom backward pass for differentiable rendering that computes gradients explicitly, avoiding the storage of forward-pass operations required by auto-differentiation [S4]. It computes gradients for geometry and material parameters explicitly and propagates them without recording forward-pass operations [S4]. It is critical for geometry parameters to prevent divergence [S4].

## Operating characteristics
*   **Time Complexity:** The custom gradient calculation reduces computation time to one-tenth of auto-differentiation (0.26s vs 2.34s for a scene with ~89K primitives) [S4].
*   **Memory Complexity:** Eliminates the memory overhead of storing forward-pass operations [S4]. In the tested scene, it reduced memory footprint by 28.25 GB compared to PyTorch auto-differentiation [S4].
*   **Performance:** The unrolled variant is bandwidth-efficient, avoiding framebuffer readback and backward-time sequence reconstruction [S3, unofficial].
*   **Strengths:** Significant memory savings, enabling training on larger scenes or mobile devices [S3, unofficial][S4]. Faster execution due to reduced memory traffic [S2, S4].
*   **Limitations:** The ray-casting variant struggles with shape optimization due to non-differentiable visibility changes [S1, unofficial]. Requires explicit implementation of gradients, which is more complex than using auto-differentiation [S4].

## Background
The concept of avoiding computational graphs for memory efficiency was proposed by Nimier-David et al. [S1, unofficial]. The idea of trading arithmetic for memory traffic by exploring the spectrum between forward- and reverse-modes is discussed in the context of modern hardware architectures [S2]. The unrolled alpha-compositing technique was developed for mobile training of 3D Gaussian Splatting (PocketGS) [S3, unofficial]. Custom gradient calculations for Gaussian Surfels were introduced to enable efficient relighting and geometry reconstruction [S4].

## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S2] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S3] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
[S4] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27

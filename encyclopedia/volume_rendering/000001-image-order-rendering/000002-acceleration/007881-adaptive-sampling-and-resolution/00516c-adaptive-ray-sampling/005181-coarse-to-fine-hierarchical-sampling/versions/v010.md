# Coarse-to-Fine Hierarchical Sampling
## Overview
Coarse-to-Fine Hierarchical Sampling is a family of adaptive ray sampling methods that use a multi-tier approach to concentrate samples in regions of interest [G]. It builds on [Adaptive Ray Sampling](14469-adaptive-ray-sampling.md) by replacing uniform sampling with a coarse pass to estimate importance, followed by a fine pass that clusters samples according to the coarse distribution [G]. It sets itself apart from siblings like [TermiNeRF](8828-terminerf.md) and [NeRF-ID](8867-nerf-id.md) by relying on explicit two-tier network evaluation and heuristic or learned proposal distributions rather than a single learned importance network or differentiable proposer [G].
## Shared principles
The core mechanism shared by all children is the deviation from a fixed, uniform sampling strategy [G]. Instead of casting a constant number of rays or samples per pixel/ray, the method computes a metric (such as gradient magnitude, rendering error, or temporal difference) and uses it to modulate the sampling rate or resolution [G].

Mathematically, this often involves a control loop:
1. **Metric Evaluation:** Compute a scalar value $M$ representing local complexity or error [G].
2. **Adaptation:** Adjust a parameter $P$ (step size $\Delta t$, resolution $R$, or sampling probability $w$) based on $M$ [G].
3. **Rendering/Training:** Execute the volume integral or loss computation with the adjusted parameter [G].

Common adaptation laws include:
* **Step Size Adaptation:** $\Delta t \propto \frac{1}{M}$ or $\Delta t = \min(\Delta t_{max}, \max(\Delta t_{min}, \frac{k}{M}))$ [G].
* **Resolution Control:** $R_{new} = R_{old} + \alpha \cdot (t_{target} - t_{actual})$ or threshold-based switching [G].
* **Probability Weighting:** $w_i \propto M_i$ for importance sampling [G].

All methods in this family aim to maintain visual fidelity while reducing the total number of volume queries [G].
## Subtopics

### [Coarse-to-Fine NeRF](3406-coarse-to-fine-nerf.md)
Coarse-to-Fine NeRF is a hierarchical sampling strategy that improves the learning of high-frequency details in Neural Radiance Fields by performing two tiers of volume sampling. It solves the problem of inefficient uniform sampling, where most samples fall in empty space, by using a coarse network to identify opaque regions and then clustering a second set of samples near those regions to train a fine network. It sets itself apart from standard uniform sampling by adaptively concentrating computational effort on visible geometry, and from its sibling [TermiNeRF](8828-terminerf.md) by not explicitly modeling termination probabilities but rather relying on opacity-based importance sampling.

### [Context-Based Adaptive Ray Sampling with Quadtree Subdivision](8164-context-based-adaptive-ray-sampling-with-quadtree-subdivisio.md)
Context-Based Adaptive Ray Sampling with Quadtree Subdivision is a training-stage sampling strategy that accelerates radiance field learning by adaptively distributing rays based on image context and rendering error. It solves the problem of inefficient uniform sampling by constructing a quadtree on each input view to dynamically adjust ray distribution: it subdivides leaf nodes with high rendering error to capture details and marks converged nodes to reduce ray count in trivial areas. It sets itself apart from uniform sampling by using a quadtree hierarchy to determine subdivision based on rendering error and context-based probability (color standard deviation) for sampling.

### [TermiNeRF](8828-terminerf.md)
TermiNeRF is a method for efficient neural rendering that jointly trains a sampling network and a color network to predict the distribution of ideal sampling locations along a viewing ray. By concentrating samples where opacity is high and skipping free space, it significantly reduces the number of color network evaluations required per pixel. It sets itself apart from its siblings, [Coarse-to-Fine NeRF](3406-coarse-to-fine-hierarchical-sampling.md) and [NeRF-ID](8867-nerf-id.md), by using a single evaluation of a dedicated sampling network per ray to predict importance weights for a fixed set of bins, rather than relying on hierarchical coarse-to-fine refinement or implicit density-based adaptive step sizes.

### [NeRF-ID](8867-nerf-id.md)
NeRF-ID (NeRF in detail) replaces the heuristic coarse-to-fine sampling of NeRF with a differentiable 'proposer' module, enabling end-to-end training of the coarse network, proposer, and fine network to improve view synthesis quality. It solves the limitation of vanilla coarse-to-fine approaches where the sample proposal procedure is handcrafted and not trained for the specific task. Unlike [Coarse-to-Fine NeRF](3406-coarse-to-fine-hierarchical-sampling.md) which relies on density-based heuristics, NeRF-ID uses a learnable neural network to directly output fine sample locations from coarse features.

### [Two-Stage Sampling with Occupancy Grid and Nonlinear Function](9146-two-stage-sampling-with-occupancy-grid-and-nonlinear-functio.md)
This method is a sampling strategy for neural implicit surface reconstruction that combines an Occupancy Grid to skip empty regions (coarse stage) and a nonlinear piecewise exponential function to guide sampling points closer to the object surface within occupied regions (fine stage). It reduces training time and sample count while maintaining reconstruction quality compared to uniform or standard inverse-transform sampling methods. Unlike NeuS, which uses uniform sampling followed by inverse transform sampling leading to random scatter near the surface, this method uses a nonlinear function to bias samples towards the surface. Unlike Instant-NGP, which uses uniform sampling within occupied grid cells, this method uses a nonlinear function to guide sampling within those cells.

### Simple Sampling
A sampling scheme proposed by the authors that preserves rendering quality while significantly increasing runtime efficiency compared to Hierarchical Sampling [S1].

## Background
Hierarchical sampling was introduced in the original NeRF paper [23] to address the inefficiency of uniform sampling in neural radiance fields [S1]. The family has since been adapted and extended in various forms, such as TermiNeRF and NeRF-ID, to improve training stability and rendering quality [G].
## Sources
[S1] Learning Compositional Radiance Fields of Dynamic Human Heads, https://arxiv.org/abs/2012.09955v1, fetched 2026-10-26

# Fixed-Budget Optimisation

Also called: Fixed cost optimisation

## Overview
Fixed-Budget Optimisation is a constraint-aware training strategy where the user specifies a maximum resource budget, and the optimization process is strictly constrained not to surpass this value [S1]. Unlike methods that use pruning or densification schedules to manage model size, this approach learns a fractional assignment of the fixed cost to each element, ensuring the final model size matches the target exactly without requiring balancing coefficients between performance and cost in the loss function [S1]. It is distinct from [Score-based Densification](4705-score-based-densification.md) by removing the dynamic insertion and removal steps [S2, unofficial].

## How it works
**Inputs:**
- A set of $N$ learnable elements (e.g., detector panels or Voronoi cells) [S1][S2, unofficial].
- A scalar target budget $B$ representing the maximum allowed cost (e.g., total detector area or cell count) [S1].
- Initial geometric parameters for the elements (e.g., positions, scales, densities, or textures) [S1][S2, unofficial].

**Outputs:**
- Optimized parameters for the $N$ elements such that the total cost equals $B$ [S1].

**Data Structures:**
- **Element Parameters:** Each element $i$ stores geometric parameters $\theta_i$ (e.g., $xy$ span, scale, density, or texture) [S1][S2, unofficial].
- **Cost Assignment Vector:** A learnable vector $\mathbf{w} = [w_1, w_2, \dots, w_N]$ where $w_i$ represents the fractional cost assigned to element $i$ [S1].

**Steps:**
1. **Initialization:** Initialize the cost assignment vector $\mathbf{w}$ uniformly, i.e., $w_i = 1/N$ for all $i$ [S1]. Initialize geometric parameters $\theta_i$ from scene data (e.g., dense image matching) [S2, unofficial].
2. **Cost Assignment Learning:** Treat $\mathbf{w}$ as learnable parameters during optimization to distribute the fixed budget among elements [S1].
3. **Rescaling:** Rescale the geometric parameters $\theta_i$ for each element $i$ so that its actual cost equals its assigned fraction of the total detector cost [S1]. This is achieved by adjusting the scale parameters proportionally to satisfy the area/cost equality [S1].
4. **Loss Computation:** Compute the reconstruction loss $\mathcal{L}_{rec}$ based on the rendered output using the rescaled elements [S1]. The loss is purely performance-based [S1].
5. **Optimization:** Update all parameters $\{\theta_i\}$ and $\mathbf{w}$ using gradient descent (e.g., Adam or SGD) to minimize $\mathcal{L}_{rec}$ [S1]. Gradients flow through the rescaling operation and the inference/hit-recording steps [S1].
6. **Constraint Enforcement:** Normalize $\mathbf{w}$ after each update to maintain fractional assignment [G].

**Formulas:**
- Total Cost Constraint: $\sum_{i=1}^{N} C_i = B$ [S1].
- Individual Cost: $C_i$ is rescaled to equal the assigned fraction of the total detector cost [S1].
- Rescaling Factor: If the raw cost is $c_i$ and the target cost is $C_i$, the scale parameters are multiplied by $\lambda_i = \sqrt{C_i / c_i}$ (for area-based costs) to satisfy $c_i(\lambda_i \theta_i) = C_i$ [G].

**Parameters:**
- **Target Budget $B$:** User-defined maximum cost [S1].
- **Learning Rate:** Standard values for Adam or SGD [S1].
- **Initial Assignment:** Uniform $w_i = 1/N$ [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The rescaling operation must be differentiable to allow gradient flow to the geometric parameters [S1].
- **Budget Guarantee:** This mode ensures the user meets their budget exactly and requires no balancing coefficients between performance and cost in the loss function [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fixed_budget_optimization(elements, budget, ground_truth, num_iterations, lr):
    # Initialize cost assignments uniformly [S1]
    w = [1.0 / len(elements) for _ in elements]
    
    for _ in range(num_iterations):
        # Rescale elements to match budget fractions [S1]
        for i, elem in enumerate(elements):
            raw_area = elem['scale'][0] * elem['scale'][1]
            target_cost = w[i] * budget
            # Rescale scale parameters proportionally to satisfy area equality [G]
            factor = (target_cost / max(raw_area, 1e-8)) ** 0.5
            elem['scale'][0] *= factor
            elem['scale'][1] *= factor
        
        # Compute reconstruction loss based on the rescaled elements [S1]
        # The sources do not specify the exact forward rendering routine [G]
        rendered_image = [0.0] * 1000
        for elem in elements:
            for p in range(len(rendered_image)):
                rendered_image[p] += elem['scale'][0] * elem['scale'][1]  # Simplified contribution [G]
        loss = sum((rendered_image[p] - ground_truth[p])**2 for p in range(len(ground_truth))) / len(ground_truth)
        
        # Compute gradients through inference and hit-recording steps [S1]
        # The sources do not specify the exact gradient accumulation routine [G]
        grad_w = [0.0] * len(w)
        grad_scales = []
        for i, elem in enumerate(elements):
            grad_scales.append([0.0, 0.0])
            grad_w[i] = 0.0
        
        # Update parameters using gradient descent [S1]
        for i in range(len(w)):
            w[i] -= lr * grad_w[i]
        for i, elem in enumerate(elements):
            elem['scale'][0] -= lr * grad_scales[i][0]
            elem['scale'][1] -= lr * grad_scales[i][1]
        
        # Normalize w to maintain fractional assignment [G]
        s = sum(w)
        w = [x / s for x in w]
```

## Subtopics

### Fixed Budget Training
A training setup that initializes a fixed dense set of sites from dense image matching and optimizes the representation directly, avoiding pruning, densification, or multi-stage schedules [S2, unofficial]. It uses a fixed cell budget where all sites, densities, and textures are optimized directly after initialization without inserting or removing cells [S2, unofficial]. This differs from Radiant Foam, which uses pruning and densification, as it avoids overpopulating regions with little benefit and missing under-resolved surfaces [S2, unofficial]. It is initialized from dense correspondences, selecting up to 100 representative reference images and matching them against neighboring cameras to sample points [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Ensures the user meets their budget exactly; no balancing coefficients required in the loss function between performance and cost [S1]. Avoids overpopulating regions with little benefit [S2, unofficial].
- **Limitations:** Requires careful initialization from dense correspondences [S2, unofficial].
- **When to use:** When a strict resource constraint is required, and the user can provide a good initial estimate of the necessary budget [S1].
- **When not to use:** When the optimal model size is unknown or varies significantly across the scene [S2, unofficial].

## Background
Fixed-Budget Optimisation was introduced in the context of particle detector design in TomOpt [S1]. It was later adapted for differentiable Voronoi ray tracing [S2, unofficial]. The method leverages standard optimizers like Adam and SGD [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
[S2] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)

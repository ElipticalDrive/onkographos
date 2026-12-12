# Edge-Aware Score (EAS)


## Overview
Edge-Aware Score (EAS) is a densification prioritization method for 3D Gaussian Splatting that addresses the failure of conventional view-averaged coordinate gradients to identify large Gaussians causing blur in edge regions [S1]. It distinguishes itself from sibling methods by combining pixel-level rendering loss gradients with explicit edge detection weights, ensuring that densification is prioritized in visually critical boundary areas rather than uniform texture regions [S1].

## How it works
**Inputs:**
- Set of training images $\mathcal{I}$ with associated camera poses [S1].
- Current set of 3D Gaussians $\mathcal{G}$ [G].
- Rendering loss $L$ computed against a target image [G].
- Number of sampled views $N_s$ for scoring [S1].
- Gradient threshold $\tau_{grad}$ for candidate selection [S1].

**Outputs:**
- A probability distribution for splitting each Gaussian $i \in \mathcal{G}$ [S1].

**Data Structures:**
- **Edge Weights Map:** A 2D array $W \in \mathbb{R}^{H \times W}$ per view, where each element $\omega_{p,j}$ is the edge weight for pixel $p$ in view $j$ [S1].
- **Rendering Weights:** For each Gaussian $i$ and view $j$, the contribution $\alpha_{p,j}^i$ to each pixel $p$ in the screen-space projection [S1].
- **Absolute Gradients:** Accumulated absolute gradients for the 3D mean position $\mu_i$ in x and y directions [S1].

**Steps:**

1. **Edge Detection:**
   Apply the Laplacian operator to each training image in $\mathcal{I}$ to generate per-pixel edge weights $\omega_{p,j}$ [S1].

2. **Gradient Accumulation (Absolute Coordinate Gradient):**
   Compute the absolute coordinate gradients for each Gaussian to approximate pixel-wise loss impact, replacing the standard signed gradient sum [S1]. For Gaussian $i$, the absolute gradients in x and y are:
   $$
   \frac{\partial L_k}{\partial \mu_{k,x}^i} = \sum_{j=1}^m \left| \frac{\partial L_j}{\partial \mu_{i,x}} \right|, \quad \frac{\partial L_k}{\partial \mu_{k,y}^i} = \sum_{j=1}^m \left| \frac{\partial L_j}{\partial \mu_{i,y}} \right|
   $$
   where $m$ is the number of views used for gradient computation (typically all active views or a subset) [S1].

3. **Edge-Aware Score Calculation:**
   Randomly sample $N_s$ views from the training set [S1]. For each Gaussian $i$ and sampled view $j$, compute the edge-aware score $S_{i,j}$:
   $$
   S_{i,j} = \sum_{p \in \mathcal{P}} \omega_{p,j}^i \cdot \alpha_{p,j}^i
   $$
   where $\mathcal{P}$ is the set of pixels covered by the Gaussian's projection, $\omega_{p,j}^i$ is the edge weight of pixel $p$ in view $j$, and $\alpha_{p,j}^i$ is the rendering weight (contribution) of Gaussian $i$ at pixel $p$ in view $j$ [S1].

4. **Average Score Computation:**
   Compute the average edge-aware score $\bar{S}_i$ for each Gaussian across the $N_s$ sampled views:
   $$
   \bar{S}_i = \frac{1}{N_s} \sum_{j=1}^{N_s} S_{i,j}
   $$
   Note: The source text uses $N$ in the summation limit but $N_s$ in the denominator and description; $N_s$ is the number of sampled views [S1].

5. **Candidate Selection:**
   Select Gaussians as candidates for splitting if their average absolute gradient exceeds a specified threshold $\tau_{grad}$ [S1].

6. **Splitting Probability:**
   For each selected candidate Gaussian $i$, the probability of splitting is proportional to its average edge-aware score $\bar{S}_i$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_edge_aware_score(gaussians, training_images, loss_gradients, N_s, threshold_grad):
    """
    Compute splitting probabilities for Gaussians using Edge-Aware Score.
    
    Args:
        gaussians: List of Gaussian objects, each with properties:
                   - mean: 3D position
                   - covariance: 3x3 matrix
                   - opacity: scalar
                   - features: color/features
        training_images: List of image tensors and camera poses.
        loss_gradients: Dict mapping (view_index, gaussian_index) to gradient tensors
                        for mean position (dx, dy).
        N_s: Number of views to sample for scoring.
        threshold_grad: Scalar threshold for absolute gradient magnitude.
        
    Returns:
        split_probabilities: List of floats, one per Gaussian.
    """
    num_gaussians = len(gaussians)
    num_views = len(training_images)
    
    # Precompute edge weights for all training images using a standard Laplacian kernel [G]
    edge_weights_map = []
    for img in training_images:
        gray = sum(img[:,:,c] for c in range(3)) / 3.0 if len(img.shape)==3 else img
        kernel = [[0,1,0],[1,-4,1],[0,1,0]]
        edges = [[0.0]*len(img[0]) for _ in range(len(img))]
        for i in range(len(img)):
            for j in range(len(img[0])):
                acc = 0.0
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < len(img) and 0 <= nj < len(img[0]):
                            acc += img[ni][nj] * kernel[di+1][dj+1]
                edges[i][j] = abs(acc)
        edge_weights_map.append(edges)
        
    avg_edge_scores = [0.0] * num_gaussians
    abs_gradients = [[0.0, 0.0] for _ in range(num_gaussians)]
    split_probabilities = [0.0] * num_gaussians
    
    # Randomly sample N_s views from the training set [S1]
    sampled_view_indices = random.sample(range(num_views), N_s)
    
    for view_idx in sampled_view_indices:
        edges = edge_weights_map[view_idx]
        # Compute screen-space rendering weights for all Gaussians [G]
        rendering_weights = compute_rendering_weights(gaussians, training_images[view_idx].camera)
        
        for i in range(num_gaussians):
            pixels_covered = get_bounding_pixels(gaussians[i], training_images[view_idx].camera)
            score_sum = 0.0
            for p in pixels_covered:
                alpha_p_i = rendering_weights[i][p]
                omega_p = edges[p]
                score_sum += omega_p * alpha_p_i
            avg_edge_scores[i] += score_sum
            
            if (view_idx, i) in loss_gradients:
                grad = loss_gradients[(view_idx, i)]
                abs_gradients[i][0] += abs(grad['dx'])
                abs_gradients[i][1] += abs(grad['dy'])
    
    for i in range(num_gaussians):
        avg_edge_scores[i] /= N_s
        avg_abs_grad_x = abs_gradients[i][0] / N_s
        avg_abs_grad_y = abs_gradients[i][1] / N_s
        
        if avg_abs_grad_x > threshold_grad or avg_abs_grad_y > threshold_grad:
            split_probabilities[i] = avg_edge_scores[i]
        else:
            split_probabilities[i] = 0.0
            
    total_prob = sum(split_probabilities)
    if total_prob > 0:
        split_probabilities = [p / total_prob for p in split_probabilities]
        
    return split_probabilities

def compute_rendering_weights(gaussians, camera):
    """Compute screen-space rendering weights for all Gaussians [G]."""
    weights = []
    for g in gaussians:
        proj = project_gaussian_2d(g, camera)
        w = []
        for p in proj.pixels:
            dist_sq = (p.u - proj.cx)**2 + (p.v - proj.cy)**2
            alpha = g.opacity * exp(-0.5 * dist_sq / proj.sigma)
            w.append(alpha)
        weights.append(w)
    return weights

def get_bounding_pixels(gaussian, camera):
    """Return the set of screen pixels covered by the 2D projection of a Gaussian [G]."""
    proj = project_gaussian_2d(gaussian, camera)
    return proj.pixels
```

**Parameters:**
- $N_s$: Number of views sampled for edge-aware score computation. Not given in the sources.
- $\tau_{grad}$: Threshold for absolute coordinate gradient. Not given in the sources.
- Laplacian Kernel: Standard 3x3 Laplacian operator. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Edge detection near image borders may be inaccurate depending on the Laplacian implementation. Not given in the sources.
- **Precision:** Summation of edge weights and rendering weights should be done in sufficient precision to avoid underflow for small Gaussians. Not given in the sources.

## Subtopics

### Multi-View Density Control Criterion
A sibling method that uses density control across multiple views to determine splitting, focusing on geometric consistency rather than edge-awareness [G]. Choose when multi-view consistency is more critical than edge fidelity [G]. [Link](5663-multi-view-density-control-criterion.md)

### Complexity-Aware Adaptive Density Control
A sibling method that considers the geometric complexity of the region to guide densification, adapting to local surface curvature [G]. Choose when handling complex curved surfaces is the primary goal [G]. [Link](16126-complexity-aware-adaptive-density-control.md)

### Average Contribution Criterion
A sibling method that splits Gaussians based on their average contribution to the rendered image loss, without explicit edge weighting [G]. Choose for simpler implementations where edge sensitivity is not required [G]. [Link](16892-average-contribution-criterion.md)

### Frequency-Aware Adaptive Splat Spawning
A sibling method that uses frequency analysis to identify high-frequency details requiring densification [G]. Choose when high-frequency texture reconstruction is the priority [G]. [Link](19904-frequency-aware-adaptive-splat-spawning.md)

## Operating characteristics
- **Time Complexity:** Additional cost per densification step includes computing edge weights for $N_s$ views and summing edge-weighted contributions for all Gaussians. Edge detection is $O(H \cdot W)$ per view. Score computation is $O(N \cdot N_s \cdot A)$ where $A$ is the average number of pixels covered by a Gaussian [G].
- **Memory Complexity:** Requires storing edge weight maps for sampled views. Not given in the sources.
- **Strengths:** Effectively identifies large Gaussians causing blur in edge regions, improving reconstruction quality in boundary areas [S1].
- **Limitations:** Computationally more expensive than gradient-only methods due to edge detection and weighted summation. Performance depends on the quality of edge detection [G].
- **When to Use:** When high-fidelity edge reconstruction is critical and blur from large Gaussians is a known issue [S1].
- **When Not to Use:** When computational resources are limited and edge fidelity is less important than overall speed [G].

## Background
The Edge-Aware Score method was proposed in "Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering" to address the limitations of conventional densification strategies in 3D Gaussian Splatting [S1]. It addresses the failure of conventional view-averaged coordinate gradients to identify large Gaussians that cause blur in edge regions [S1].

## Sources
[S1] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26

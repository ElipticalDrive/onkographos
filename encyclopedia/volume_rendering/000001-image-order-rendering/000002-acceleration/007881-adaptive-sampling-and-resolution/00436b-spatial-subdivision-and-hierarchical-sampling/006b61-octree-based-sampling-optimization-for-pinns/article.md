# Octree-based Sampling Optimization for PINNs

Also called: Octree-based hierarchical sampling optimization for PINNs

## Overview
An importance sampling strategy for training Physics-Informed Neural Networks (PINNs) that uses an octree to partition the spatio-temporal domain, allowing sequential sampling in indivisible subblocks corresponding to leaf nodes, thereby reducing the number of sample points required for convergence [S1]. Unlike volumetric super-resolution methods that require computing intersection spaces for ground truth data, this method operates only in specific areas where limited training data exists, leveraging PDE residuals to guide sampling without global ground truth [S1].

## How it works
**Inputs:**
- A PINN model (e.g., MLP) approximating the solution to a PDE [S1].
- A spatio-temporal domain $\Omega$ [S1].
- Limited training data $D_{train}$ located in a specific sub-region of interest (e.g., cylinder wake) [S1].
- The PDE equation and boundary/initial conditions [S1].

**Outputs:**
- A trained PINN model with reduced L2 relative error compared to uniform sampling [S1].
- A sequence of octree structures defining the sampling distribution [S1].

**Data Structures:**
- **Octree:** A hierarchical spatial subdivision of the domain $\Omega$. Each node represents a spatial subblock. Leaf nodes correspond to indivisible subblocks where sampling occurs sequentially [S1].
- **Loss Grid:** A discrete representation of the loss value at each coordinate in the spatio-temporal grid, computed using the current best model [S1].

**Parameters:**
- $q$: The parameter controlling octree reconstruction frequency [S1].
  - $q=0$: Update the octree immediately after every epoch without bottleneck evaluation [S1].
  - $q=5$: Start bottleneck evaluation from the 5th epoch, using loss values of the last 5 epochs for linear regression to detect stagnation [S1].
  - $q \ge 10$: Use a multi-stage training strategy [S1].
  - $q=+\infty$: Never reconstruct the octree; use the initialized octree forever [S1].
- $\lambda_1, \lambda_2$: PDE loss weights (e.g., $\lambda_1=1, \lambda_2=0.01$ for Navier-Stokes) [S1].

**Algorithm Steps:**
1. **Initialization:** Initialize the first octree based on the limited training data $D_{train}$ in the specific area of interest [S1].
2. **Initial Training:** Train the PINN using importance sampling of input coordinates from the beginning, sampling sequentially in each indivisible subblock corresponding to each leaf node of the current octree within the entire domain [S1].
3. **Bottleneck Detection:** Monitor the total loss. When the total loss reaches a bottleneck (stagnation), trigger octree reconstruction. For $q \ge 1$, this is determined by linear regression on the loss values of the last $q$ epochs [S1].
4. **Loss Distribution Computation:** Compute the loss value at each coordinate in the spatio-temporal grid according to the current best model [S1].
5. **Octree Reconstruction:** Rebuild the octree based on the computed loss distribution to reflect the new importance distribution [S1].
6. **Sequential Sampling:** Perform sampling operations sequentially in each indivisible subblock corresponding to each leaf node of the new octree within the entire domain [S1].
7. **Iteration:** Repeat steps 3-5 whenever the total loss reaches a bottleneck [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_pinn_octree(pinn, domain, train_data, pde_residual_fn, q, max_epochs):
    # Step 1: Initialize octree based on limited training data in a specific area of interest
    octree = build_octree_from_data(train_data, domain)
    
    loss_history = []
    for epoch in range(1, max_epochs + 1):
        # Step 2: Sample coordinates sequentially from leaf nodes
        samples = []
        for leaf in octree.leaf_nodes:
            # Standard uniform sampling within the indivisible subblock bounds
            for _ in range(100):
                point = [random.uniform(leaf.bounds.min[i], leaf.bounds.max[i]) for i in range(leaf.bounds.dim)]
                samples.append(point)
        
        # Train PINN on samples
        current_loss = pinn.train_step(samples, train_data, pde_residual_fn)
        loss_history.append(current_loss)
        
        # Step 3: Bottleneck detection
        if should_reconstruct(epoch, q, loss_history):
            # Step 4: Compute loss distribution on a spatio-temporal grid
            grid_points = generate_spatiotemporal_grid(domain)
            loss_grid = []
            for point in grid_points:
                pred = pinn.forward(point)
                pde_loss = pde_residual_fn(pred, point)
                data_loss = compute_data_mismatch(point, train_data)
                loss_grid.append(pde_loss + data_loss)
            
            # Step 5: Rebuild octree based on the computed loss distribution
            octree = build_octree_from_loss(loss_grid, domain)
            
    return pinn

def should_reconstruct(epoch, q, loss_history):
    if q == 0:
        return True
    if q == float('inf'):
        return False
    if epoch < q:
        return False
    # Linear regression on last q epochs to detect stagnation
    recent_losses = loss_history[-q:]
    return check_linear_regression_bottleneck(recent_losses)

def check_linear_regression_bottleneck(losses):
    # Standard linear regression to check for stagnation
    x = list(range(len(losses)))
    y = losses
    n = len(x)
    sum_x = sum(x); sum_y = sum(y); sum_xy = sum(xi*yi for xi, yi in zip(x, y)); sum_x2 = sum(xi**2 for xi in x)
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x**2)
    return abs(slope) < 1e-4  # Threshold for stagnation
```

**Edge Cases and Pitfalls:**
- **No Reconstruction ($q=+\infty$):** The variance-based initial octree gradually fails to represent the importance distribution of training data, leading to no promotion in prediction performance [S1].
- **Frequent Reconstruction ($q=0$):** Increases training time significantly (by 105.45% in experiments) because reconstruction is time-consuming, even though it reduces sample points [S1].
- **Downsampling:** To reduce the time for rebuilding the loss distribution, the training data can be downsampled, but a larger downsampling factor affects the performance of the reconstructed octree [S1].
- **Minimum Epochs:** The minimum number of epochs for each stage of training is a key hyperparameter that needs careful determination [S1].

## Operating characteristics
- **Time Complexity:** The method relies on time-consuming computation of the loss distribution for octree reconstruction, which limits the dramatic saving of training time despite sample point reduction [S1]. Frequent reconstruction ($q=0$) can increase training time by over 100% [S1].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On 2D Navier-Stokes equations, the method achieved L2 relative error improvements of 33.33% on $u$, 31.58% on $v$, 75.76% on $p$, 25.86% on $\lambda_1$, and 22.00% on $\lambda_2$ compared to original PINNs, using only 78.40% of sample points [S1].
- **Scaling:** The method is effective for problems with limited training data in specific areas, such as cylinder wakes [S1].
- **Strengths:** Reduces the number of sample points required for convergence; improves prediction accuracy; avoids the need for global ground truth data [S1].
- **Limitations:** High computational cost for octree reconstruction; sensitivity to the reconstruction frequency parameter $q$ [S1].

## Background
- **Origin:** Proposed in "Octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data" (2024) [S1].
- **History:** Builds on the concept of adaptive sampling in PINNs, such as residual-based adaptive refinement (RAR) in DeepXDE [S1]. Unlike RAR, which refines based on residuals, this method uses an octree to explicitly partition the domain and sample sequentially [S1].
- **Usage:** Applied to scientific data problems, specifically incompressible flow past a circular cylinder (2D Navier-Stokes equations) [S1].

## Sources
[S1] Octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data, https://doi.org/10.1016/j.jcp.2024.112804, fetched 2026-10-26

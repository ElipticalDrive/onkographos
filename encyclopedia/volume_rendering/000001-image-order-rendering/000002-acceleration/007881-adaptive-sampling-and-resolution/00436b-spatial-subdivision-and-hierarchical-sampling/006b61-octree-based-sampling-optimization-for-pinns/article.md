# Octree-based Sampling Optimization for PINNs
Also called: Octree-based hierarchical sampling optimization for PINNs

## Overview
An importance sampling strategy for training Physics-Informed Neural Networks (PINNs) that partitions the spatio-temporal domain using an octree to reduce the number of sample points required for convergence [S1]. Unlike volumetric super-resolution methods that require computing intersection spaces for unknown ground truth, this method operates solely within specific areas where limited training data exists, making it suitable for scientific data with sparse observations [S1]. It sets itself apart from sibling methods by explicitly modeling the importance distribution of training data via octree leaf nodes as indivisible subblocks, rather than relying on continuous gradient metrics or screen-space heuristics [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Limited training data in a specific area of interest (e.g., cylinder wake); Physics-Informed Neural Network (PINN) architecture; PDE equations with unknown parameters [S1].
*   **Outputs:** Trained PINN model; optimized sampling distribution defined by the octree structure [S1].

**Data Structures:**
*   **Octree:** A hierarchical spatial subdivision of the spatio-temporal domain [S1].
    *   **Root:** Represents the entire domain of interest [S1].
    *   **Internal Nodes:** Represent sub-volumes [S1].
    *   **Leaf Nodes:** Represent indivisible subblocks where sampling occurs sequentially [S1].
    *   **Layout:** Standard octree structure where each node has up to 8 children [S1].

**Parameters:**
*   $q$: Parameter controlling octree reconstruction frequency [S1].
    *   $q=0$: Reconstruct octree immediately after every epoch [S1].
    *   $q=5$: Start bottleneck evaluation from the 5th epoch, using loss values of the last 5 epochs for linear regression to determine reconstruction timing [S1].
    *   $q=+\infty$: Never reconstruct the octree (use initial structure forever) [S1].
    *   Typical value: $q=5$ [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize the first octree based on the limited training data available in the specific area of interest [S1].
2.  **Initial Training:** Train the PINN using importance sampling of input coordinates from the beginning, guided by the initialized octree [S1]. Sampling is performed sequentially in each indivisible subblock corresponding to each leaf node of the octree within the entire domain [S1].
3.  **Bottleneck Detection:** Monitor the total loss during training [S1]. When the total loss reaches a bottleneck (plateaus), trigger octree reconstruction [S1].
4.  **Loss Distribution Computation:** Compute the loss value at each coordinate in the spatio-temporal grid according to the current best model [S1].
5.  **Octree Reconstruction:** Rebuild the octree based on the computed loss distribution to reflect the new importance distribution of the training data [S1].
6.  **Iterative Training:** Resume training with the new octree structure, performing importance sampling sequentially in the new leaf nodes [S1].
7.  **Repeat:** Repeat steps 3-5 whenever the total loss reaches a bottleneck to avoid the failure of importance sampling due to outdated importance distributions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_pinn_octree(training_data, pde_equations, network, q):
    """
    Train PINN using octree-based sampling optimization.
    
    Args:
        training_data: Limited training data in specific area.
        pde_equations: PDE equations with unknown parameters.
        network: PINN architecture.
        q: Reconstruction frequency parameter.
        
    Returns:
        trained_network: The trained PINN model.
    """
    # Step 1: Initialize octree based on limited training data
    octree = initialize_octree(training_data)
    
    # Step 2: Initial training with importance sampling
    current_epoch = 0
    total_loss_history = []
    
    while True:
        # Perform importance sampling sequentially in each indivisible subblock (leaf node)
        sample_points = sample_from_octree(octree)
        
        # Train network for one epoch using combined regression and PDE loss
        loss = train_epoch(network, sample_points, training_data, pde_equations)
        total_loss_history.append(loss)
        current_epoch += 1
        
        # Step 3: Bottleneck detection and reconstruction logic
        if should_reconstruct(q, current_epoch, total_loss_history):
            # Step 4: Compute loss distribution on spatio-temporal grid
            grid_points = generate_spatio_temporal_grid()
            loss_distribution = compute_loss_distribution(network, grid_points, pde_equations, training_data)
            
            # Step 5: Rebuild octree based on loss distribution
            octree = rebuild_octree(loss_distribution)
            
        # Step 7: Repeat until convergence criteria met
        if convergence_criteria_met(network):
            break
            
    return network

def initialize_octree(training_data):
    """Initialize first octree based on limited training data in specific area."""
    return OctreeNode(children=8, is_leaf=False)

def sample_from_octree(octree):
    """Perform importance sampling sequentially in each indivisible subblock (leaf node)."""
    samples = []
    for leaf in octree.get_leaf_nodes():
        samples.extend(sample_in_subblock(leaf))
    return samples

def sample_in_subblock(leaf_node):
    """Sample points within the leaf node's subblock."""
    return generate_points_in_bounds(leaf_node.bounds)

def train_epoch(network, sample_points, training_data, pde_equations):
    """Train network for one epoch using combined regression and PDE loss."""
    pde_loss = compute_pde_residual(network, sample_points, pde_equations)
    data_loss = compute_data_loss(network, sample_points, training_data)
    total_loss = pde_loss + data_loss
    network.update_gradients(total_loss)
    return total_loss

def should_reconstruct(q, current_epoch, total_loss_history):
    """Determine if octree reconstruction should occur based on q and loss history."""
    if q == 0:
        return True
    elif q == float('inf'):
        return False
    else:
        if current_epoch < q:
            return False
        recent_losses = total_loss_history[-q:]
        # Linear regression to detect plateau
        n = len(recent_losses)
        x = list(range(n))
        x_mean = sum(x) / n
        y_mean = sum(recent_losses) / n
        slope = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, recent_losses)) / sum((xi - x_mean)**2 for xi in x)
        if abs(slope) < 1e-4:
            return True
        return False

def generate_spatio_temporal_grid():
    """Generate grid points covering the domain of interest."""
    return create_regular_grid()

def compute_loss_distribution(network, grid_points, pde_equations, training_data):
    """Compute the loss value at each coordinate in the spatio-temporal grid."""
    loss_values = []
    for point in grid_points:
        pde_loss = compute_pde_residual(network, point, pde_equations)
        data_loss = compute_data_loss(network, point, training_data)
        loss_values.append(pde_loss + data_loss)
    return loss_values

def rebuild_octree(loss_distribution):
    """Rebuild octree based on computed loss distribution."""
    return OctreeNode.from_loss_grid(loss_distribution)

def convergence_criteria_met(network):
    """Check if training has converged."""
    return network.loss < 1e-6
```

**Edge Cases and Pitfalls:**
*   **No Reconstruction ($q=+\infty$):** The variance-based initial octree gradually fails to represent the importance distribution of training data, leading to no promotion in prediction performance [S1].
*   **Frequent Reconstruction ($q=0$):** Increases training time significantly (by 105.45% in experiments) because reconstruction is time-consuming, even though it reduces sample points [S1].
*   **Downsampling:** To reduce the time for rebuilding the loss distribution, the training data may be downsampled, but a larger downsampling factor affects the performance of the reconstructed octree [S1].
*   **Hyperparameter Sensitivity:** The minimum number of epochs for each stage of training is a key hyperparameter; determining it reasonably according to the specific application is an open problem [S1].

## Operating characteristics
*   **Time Complexity:** The method relies on time-consuming computation of the loss distribution for octree reconstruction, which limits the dramatic saving of training time despite sample point reduction [S1]. Frequent reconstruction (e.g., $q=0$) increases training time by 105.45% [S1].
*   **Memory Complexity:** Storing the loss distribution on the spatio-temporal grid requires memory proportional to the grid resolution [S1].
*   **Measured Performance:** On 2D Navier-Stokes equations, the method achieved L2 relative error improvements of 33.33% on $u$, 31.58% on $v$, 75.76% on $p$, 25.86% on $\lambda_1$, and 22.00% on $\lambda_2$ compared to original PINNs, using only 78.40% of sample points [S1].
*   **Scaling:** The method is effective for problems with limited training data in specific areas [S1].
*   **Strengths:** Reduces the total number of sampling points required for convergence; improves prediction accuracy with fewer samples; avoids computing intersection spaces required in volumetric super-resolution [S1].
*   **Limitations:** Training time savings are not as dramatic as sample point reductions due to the cost of octree reconstruction; sensitive to the choice of $q$ and downsampling factors; requires careful tuning of the minimum number of epochs per stage [S1].
*   **When to Use:** When training PINNs with limited training data in specific areas of interest, and when reducing the number of network evaluations (sample points) is a priority over absolute training time [S1].
*   **When Not to Use:** When training time is the primary concern and the cost of octree reconstruction outweighs the benefits of reduced sampling; when the domain is fully observed with abundant training data, making importance sampling less critical [S1].

## Background
*   **Origin:** Proposed in "Octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data" (2024) [S1].
*   **History and Development:** The method addresses the challenge of training PINNs efficiently with sparse data [S1]. It builds on the concept of importance sampling in PINNs, where sample points are concentrated in regions of high error or complexity [S1]. The use of an octree allows for hierarchical partitioning of the domain, enabling adaptive sampling [S1]. The method distinguishes itself from volumetric super-resolution by operating only in areas with existing training data, avoiding the need for intersection space computations [S1].
*   **Usage:** Applied to scientific data problems, such as incompressible flow past a circular cylinder (2D Navier-Stokes equations) [S1].

## Sources
[S1] Octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data, https://doi.org/10.1016/j.jcp.2024.112804, fetched 2026-10-26

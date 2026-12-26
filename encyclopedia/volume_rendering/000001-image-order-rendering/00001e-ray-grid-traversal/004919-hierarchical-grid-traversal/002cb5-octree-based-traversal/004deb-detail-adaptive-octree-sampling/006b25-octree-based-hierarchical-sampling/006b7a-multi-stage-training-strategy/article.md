# Multi-stage Training Strategy

Also called: Iterative Octree Reconstruction Training, Octree Reconstruction, Stage-based Octree Refinement

## Overview
The Multi-stage Training Strategy is a training procedure for octree-based volumetric super-resolution that divides training into sequential stages, reconstructing the octree at the end of each stage to address the failure of importance sampling as model weights update [S1]. It sets itself apart from single-stage hierarchical sampling by dynamically adapting the sampling distribution to the current model's error landscape, ensuring that subsequent stages continue to benefit from importance sampling rather than converging prematurely on an outdated distribution [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ground truth volumetric data $D_{gt}$, initial octree (built from variance), current best model $N^k_{best}$, minimum epoch count $q$, loss threshold $Q$, downsampling scale factor $a$, minimum subdivision dimension $s$ [S1].
*   **Outputs:** Final trained model, final octree structure [S1].

**Data Structures:**
*   **Octree:** Hierarchical tree where each node represents a cuboid subblock. Leaf nodes are indivisible. Nodes store regression loss aggregates for subdivision decisions [S1].
*   **Model:** Neural network $N$ (encoder-decoder) mapping low-resolution inputs to high-resolution outputs [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize the octree using variance information from the original data [S1].
2.  **Stage Training:** Begin the first stage [S1]. Randomly crop cubic data blocks from the original data, downsample them, encode to a latent context grid, perform hierarchical sampling based on the current octree, decode, and compute the total loss (regression + PDE) [S1]. Update model weights [S1].
3.  **Bottleneck Detection:** Starting from the $q$-th epoch, use the loss values of the last 10 epochs to perform linear regression [S1].
4.  **Termination Check:** Calculate the mean value of the linear regression model (mean loss) [S1]. If the mean value is $\le Q$, terminate training immediately and save the current best model [S1].
5.  **Stage Transition Check:** If the mean value is $> Q$ AND the slope of the linear regression model is $\ge 0$, start the next stage [S1].
6.  **Octree Reconstruction:**
    *   Downsample the ground truth $D_{gt}$ by factor $a$ to get $D_{a\_gt}$ [S1].
    *   Perform inference using $D_{a\_lr}$ (downsampled $D_{a\_gt}$) and the current best model $N^k_{best}$ to get $D^k_{hr}$ [S1]. Formula: $D^k_{hr} = N^k_{best}(D_{a\_lr})$ [S1].
    *   Compute regression loss $L^k_j$ for each grid point $j$: $L^k_j = \frac{1}{c} \sum_{i=1}^{c} \alpha_i \|x_{ij} - \hat{x}^k_{ij}\|_1$, where $\hat{x}^k_{ij}$ is the estimated value from $D^k_{hr}$ and $\alpha_i$ is the weight for the $i$-th physical variable [S1].
    *   Compute total regression loss $L^k_{tot} = \frac{1}{n} \sum_{j=1}^{n} L^k_j$ [S1].
    *   Recursively reconstruct the octree from the root [S1]. For each subblock, compute its total regression loss $L_{sub,k\_tot}$ [S1]. Subdivide the subblock if $L_{sub,k\_tot} \ge L^k_{tot}$ AND at least one dimension of the subblock is greater than $s$ [S1].
7.  **Repeat:** Repeat the training process with the new octree until the termination condition is reached [S1].

**Formulas:**
*   High-resolution inference output: $D^k_{hr} = N^k_{best}(D_{a\_lr})$, where $D^k_{hr}$ is the high-resolution output, $N^k_{best}$ is the best model after the $k$-th stage, and $D_{a\_lr}$ is the low-resolution input after downsampling $D_{a\_gt}$ [S1].
*   Regression loss at grid point $j$: $L^k_j = \frac{1}{c} \sum_{i=1}^{c} \alpha_i \|x_{ij} - \hat{x}^k_{ij}\|_1$, where $\hat{x}^k_{ij}$ is the estimated value of the $i$-th physical variable at grid point $j$ indexed from $D^k_{hr}$, and $\alpha_i$ is the weight for the $i$-th physical variable [S1].
*   Total regression loss: $L^k_{tot} = \frac{1}{n} \sum_{j=1}^{n} L^k_j$, where $n$ is the total number of grid points in $D_{a\_gt}$ [S1].

**Parameters:**
*   $q$: Minimum number of epochs per stage. Typical value: $q \ge 10$ [S1].
*   $Q$: Loss threshold for determining if training has reached a bottleneck. Not given in the sources.
*   $a$: Downsampling scale factor for inference. Not given in the sources.
*   $s$: Minimum dimension size for subdivision. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Frequent Stage Transitions:** Frequent reconstruction is time-consuming. Mitigated by enforcing a minimum epoch count $q$ [S1].
*   **Importance Sampling Failure:** As training proceeds and weights update, the initial octree fails to represent the training data distribution, causing importance sampling to become irrelevant and gradients to converge to 0. Mitigated by reconstructing the octree at stage boundaries [S1].
*   **Inference Cost:** Full-resolution inference is time-consuming. Mitigated by downsampling the ground truth data $D_{gt}$ by a scale factor $a$ for octree reconstruction, reducing inference time to $1/a^3$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_stage_training(D_gt, initial_octree, N_best, q, Q, a, s):
    k = 0
    octree = initial_octree
    while True:
        epoch = 0
        loss_history = []
        while True:
            epoch += 1
            # [G] Standard training loop: crop block, downsample, encode, hierarchical sample, decode, compute loss, update weights
            current_loss = train_one_epoch(D_gt, octree, N_best, a)
            loss_history.append(current_loss)
            if epoch < q:
                continue
            recent_losses = loss_history[-10:]
            mean_val, slope = linear_regression(recent_losses)
            if mean_val <= Q:
                return N_best, octree
            if mean_val > Q and slope >= 0:
                break
        k += 1
        octree = reconstruct_octree(D_gt, N_best, a, s)

def train_one_epoch(D_gt, octree, model, a):
    # [G] Standard training loop omitted per source: crop block, downsample, encode, hierarchical sample, decode, loss, update
    return 0.0

def linear_regression(losses):
    n = len(losses)
    x = list(range(n))
    y = losses
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    num = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    den = sum((x[i] - mean_x) ** 2 for i in range(n))
    slope = num / den if den != 0 else 0.0
    return mean_y, slope

def reconstruct_octree(D_gt, N_best, a, s):
    D_a_gt = downsample(D_gt, a)
    D_a_lr = downsample(D_a_gt, a)
    D_hr = N_best(D_a_lr)
    n = len(D_a_gt)
    c = len(D_hr[0])
    alpha = [1.0] * c
    grid_losses = []
    total_loss = 0.0
    for j in range(n):
        x_hat = D_hr[j]
        x_true = D_a_gt[j]
        L_j = sum(alpha[i] * abs(x_true[i] - x_hat[i]) for i in range(c)) / c
        grid_losses.append(L_j)
        total_loss += L_j
    L_tot = total_loss / n
    new_octree = Octree()
    new_octree.root = Subdivide(D_hr, grid_losses, L_tot, s, OctreeNode(bounds=D_gt.bounds))
    return new_octree

def Subdivide(D_hr, grid_losses, L_tot, s, node):
    points = get_points_in_subblock(node)
    if not points:
        return node
    L_sub_tot = sum(grid_losses[j] for j in points) / len(points)
    dims = get_node_dimensions(node)
    if L_sub_tot >= L_tot and max(dims) > s:
        children = create_children(node)
        for child in children:
            Subdivide(D_hr, grid_losses, L_tot, s, child)
        return children
    return node

def downsample(data, factor): return data[::factor]
def get_points_in_subblock(node): return list(range(node.start_idx, node.end_idx))
def get_node_dimensions(node): return (node.w, node.h, node.d)
def create_children(node): return [OctreeNode() for _ in range(8)]
class Octree: pass
class OctreeNode: pass
```

## Operating characteristics
*   **Time Complexity:** The method adds overhead due to periodic octree reconstruction and inference [S1]. The downsampling factor $a$ is a trade-off between accuracy and speed [S1].
*   **Memory Complexity:** Requires storing the octree structure and the high-resolution output $D^k_{hr}$ during reconstruction [S1].
*   **Strengths:** Ensures continued effectiveness of importance sampling throughout training, leading to better convergence and accuracy compared to single-stage methods [S1].
*   **Limitations:** Increased training time due to reconstruction steps. Requires careful tuning of parameters $q$ and $Q$ [S1].
*   **When to use:** When training volumetric super-resolution models with octree-based hierarchical sampling, especially when the data distribution changes significantly during training or when single-stage sampling leads to premature convergence [S1].

## Background
The Multi-stage Training Strategy was proposed in the context of octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data [S1]. It addresses the specific challenge that importance sampling, which relies on a fixed or variance-based octree, becomes ineffective as the neural network weights update and the error distribution changes [S1]. The method was validated on Rayleigh-Bénard convection problems and applied to state-of-the-art methods like MeshfreeFlowNet and TransflowNet [S1].

## Sources
[S1] Octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data, https://doi.org/10.1016/j.jcp.2024.112804, fetched 2026-10-26

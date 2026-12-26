# NARF Training

Also called: NARF Optimization, Disentangled NARF Training

## Overview
NARF Training optimizes a Neural Articulated Radiance Field (NARF) to reconstruct dynamic articulated objects from multi-view images, solving the problem of learning geometry and appearance that deforms according to known kinematic constraints [S1]. It distinguishes itself from standard static NeRF training by incorporating forward kinematics into the ray sampling and network query steps, and from Part-Wise NARF by using a single shared network with a learned selector to avoid part-dependency issues and reduce computational cost [S1].

## How it works
**Inputs:**
* A set of training images with known camera poses and intrinsic parameters [S1].
* A kinematic model of the articulated object, defined by a base transformation $T_0$, bone parameters $\zeta$, and pose parameters $\theta$ [S1].
* Ground truth color images and foreground masks [S1].

**Outputs:**
* Optimized network parameters $\Theta$ for the NARF model [S1].
* Rendered color $\hat{\mathbf{C}}(\mathbf{r})$ and mask $\hat{\mathbf{M}}(\mathbf{r})$ for any query ray $\mathbf{r}$ given a pose configuration [S1].

**Data Structures:**
* **NARF Model:** A single neural network (typically an MLP) that maps encoded 3D coordinates and viewing directions to density $\sigma$ and color $\mathbf{c}$ [S1].
* **Selector $S$:** A set of $P$ lightweight sub-networks (one per object part), where each sub-network $O_\Gamma^i$ is a two-layer MLP with 10 hidden nodes [S1].
* **Ray Batch $\mathcal{R}$:** A randomly sampled subset of rays from all pixels in the training set [S1].

**Parameters:**
* Positional encoding dimensions: 10 for 3D location $\mathbf{x}$, 4 for other parameters (viewing direction, bone parameters) [S1].
* Number of samples per ray $N$: Determined by the hierarchical volume sampling strategy [S1].

**Numbered Steps:**
1. **Ray Sampling:** Randomly sample a batch of camera rays $\mathcal{R}$ from the set of all pixels in the training images [S1].
2. **Pose Application:** For each ray, determine the camera pose relative to the object's canonical frame using the known kinematic configuration $\{T_0, \zeta, \theta\}$ [S1].
3. **Hierarchical Sampling:** Apply the hierarchical volume sampling strategy (as in original NeRF) to query $N$ sample points along each ray $\mathbf{r}$ [S1].
4. **Local Coordinate Transformation:** For each sample point $\mathbf{x}$ and each object part $i \in [1, P]$:
   * Compute the local rigid transformation $l^i = \{R^i, t^i\}$ using forward kinematics from the global pose [S1].
   * Transform the global 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ to the local coordinate system of part $i$:
     $$ \mathbf{x}^i = R^{i-1}(\mathbf{x} - \mathbf{t}^i) $$
     $$ \mathbf{d}^i = R^{i-1}\mathbf{d} $$
     [S1]
5. **Selector Probability Estimation:** For each part $i$, compute the probability $p^i$ that the global location $\mathbf{x}$ belongs to part $i$ using the selector sub-network $O_\Gamma^i$:
   $$ o^i = O_\Gamma^i(\gamma(\mathbf{x}^i), \gamma(\zeta)) $$
   $$ p^i = \frac{\exp(o^i)}{\sum_{k=1}^P \exp(o^k)} $$
   [S1]
6. **Network Query (Disentangled Input):** Construct the input to the main NARF network by concatenating the positional encodings of the local coordinates and directions, masked by the selector probabilities [S1].
   * Density network input: $\text{Cat}(\{\gamma(\mathbf{x}^i) * p^i \mid i \in [1, P]\}, \gamma(\zeta))$ [S1].
   * Color network input: $\text{Cat}(\mathbf{h}, \{(\gamma(\mathbf{d}^i) * p^i, \gamma(\boldsymbol{\xi}^i) * p^i) \mid i \in [1, P]\})$ [S1], where $\mathbf{h}$ is the hidden feature from the density network [S1].
   * Query the density network to get $\sigma$ and hidden features $\mathbf{h}$ [S1].
   * Query the color network to get color $\mathbf{C}$ and part probability $p$ (for segmentation) [S1].
7. **Volume Rendering:** Render the predicted color $\hat{\mathbf{C}}(\mathbf{r})$ and mask $\hat{\mathbf{M}}(\mathbf{r})$ for each ray using differentiable volume rendering equations (Eq. 5 and Eq. 16 in [S1]) [S1].
8. **Loss Computation:** Compute the total squared error loss between rendered and ground truth values:
   $$ \mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}} \|\hat{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|_2^2 + \|\hat{\mathbf{M}}(\mathbf{r}) - \mathbf{M}(\mathbf{r})\|_2^2 $$
   where $\hat{\mathbf{C}}(\mathbf{r})$ and $\hat{\mathbf{M}}(\mathbf{r})$ are the rendered color and mask, and $\mathbf{C}(\mathbf{r})$ and $\mathbf{M}(\mathbf{r})$ are the ground truth color and foreground mask [S1].
9. **Optimization:** Update network parameters $\Theta$ using gradient descent with an optimizer, learning rate schedule, and batch size as detailed in the source's supplemental material [S1].

**Formulas and Symbol Definitions:**
* $\mathbf{x}$: Global 3D position [S1].
* $\mathbf{d}$: Viewing direction [S1].
* $R^{i-1}, \mathbf{t}^i$: Rotation and translation components of the local rigid transformation for part $i$ [S1].
* $\gamma(\cdot)$: Positional encoding function [S1].
* $O_\Gamma^i$: Selector sub-network for part $i$ [S1].
* $p^i$: Softmax probability that $\mathbf{x}$ belongs to part $i$ [S1].
* $\text{Cat}(\cdot)$: Concatenation operator [S1].
* $\mathcal{R}$: Set of rays in the current batch [S1].
* $\mathcal{L}$: Total squared error loss [S1].

**Edge Cases and Pitfalls:**
* **Part Ambiguity:** The selector uses softmax, ensuring probabilities sum to 1 [S1].
* **Irrelevant Parts:** Although irrelevant parts are masked ($p^i \approx 0$), their encoded inputs remain in the concatenated vector, which is intentional to allow the single NeRF to distinguish bones via vector dimensions [S1].

## Subtopics

### Disentangled NARF
An approach that combines the benefits of Part-Wise NARF (NARFP) and Holistic NARF (NARFH) by introducing a selector $S$ to identify which object part a global 3D location belongs to [S1]. It uses $P$ lightweight sub-networks (two-layer MLPs with 10 hidden nodes each) to output part probabilities $p^i$ via softmax [S1]. The main network inputs are masked by these probabilities but remain concatenated to allow the single NeRF to distinguish bones via vector dimensions [S1]. It outperforms other methods under all evaluation metrics and test settings, exhibiting high performance under novel pose/view settings with computational cost close to a single NeRF model [S1].

## Operating characteristics
* **Time Complexity:** Computational cost is close to a single NeRF model, significantly lower than Part-Wise NARF which scales with the number of parts [S1].
* **Memory Complexity:** Proportional to the number of elements preserved during forward propagation per ray, similar to a single NeRF [S1].
* **Performance:** Outperforms NARFP and NARFH under all evaluation metrics (PSNR, SSIM, LPIPS) and test data settings [S1]. Slight performance drop on SSIM (within 4%) under novel pose/view settings [S1].
* **Strengths:** Avoids the "zero density problem" of Holistic NARF and the "part dependency" issue of Part-Wise NARF. Generates segmentation masks naturally. Low computational cost [S1].
* **Limitations:** Requires known kinematic 3D pose configuration $\{T_0, \zeta, \theta\}$ [S1]. Relies on hierarchical sampling which can be complex to implement [S1].

## Background
NARF (Neural Articulated Radiance Field) was introduced in the paper "Neural Articulated Radiance Field" [S1]. It addresses the limitations of previous neural articulated field methods by proposing Disentangled NARF (NARFD), which balances the merits of Part-Wise and Holistic approaches [S1]. The method builds on the original NeRF volume rendering framework and incorporates forward kinematics for articulated objects [S1].

## Sources
[S1] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26

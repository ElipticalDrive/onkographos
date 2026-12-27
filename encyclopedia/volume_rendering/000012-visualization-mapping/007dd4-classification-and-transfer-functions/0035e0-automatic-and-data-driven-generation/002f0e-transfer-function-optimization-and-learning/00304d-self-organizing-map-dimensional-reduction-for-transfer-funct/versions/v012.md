# Self-Organizing Map Dimensional Reduction for Transfer Functions

Also called: Dimensional reduction for TF design, Kohonen's maps, Multi-dimensional Transfer Function Design using Self-Organizing Maps, SOM-based TF design, Self-Organizing Maps (SOM) for Transfer Function Design, Voxel Signature Mapping

## Overview
This method simplifies the design of multi-dimensional (nD) transfer functions by reducing the dimensionality of voxel signatures using Self-Organizing Maps (SOMs) [S1][S2, unofficial]. It maps nD voxel signatures to a 2D map space, allowing the user to define optical properties in the 2D space, which is then composed with the dimensional reduction function to form the actual nD transfer function [S1]. Unlike explicit nD TF definition, this method uses a simplified 2D interaction space via SOMs, making exploration and visualization of the TF domain easier as dimensionality increases [S1]. It performs non-discrete classification, which can represent uncertainty, unlike volume segmentation techniques [S1].

## How it works
**Inputs:**
* Volume data $V$ with dimensions $D_x \times D_y \times D_z$ [G].
* Voxel signature attributes (e.g., scalar value, gradient magnitude, directional second derivative, statistical measures like mean, standard deviation, cubic root of third-order moment) [S1].
* Weights for each attribute dimension to define importance [S1].
* SOM parameters: map topology (Kohonen 2D grid or Spherical), map size (e.g., $32 \times 32$ cells), learning rate $\eta$ [S1].

**Outputs:**
* A 2D map where each cell $C_i$ has an nD weight vector $\vec{W}(C_i)$ [S2, unofficial].
* For each voxel, its Best Matching Unit (BMU) coordinates in the 2D map space [S1].
* A transfer function defined in the 2D map space (opacity and color functions) [S1].
* Rendered volume image [S1].

**Data Structures:**
* **Voxel Signature:** An nD vector $\vec{T} = [t_1, t_2, \dots, t_n]$ representing the attributes of a voxel. Values are normalized [S2, unofficial].
* **SOM Grid:** A 2D array of cells $C_i$. Each cell $C_i$ contains a weight vector $\vec{W}(C_i)$ of dimension $n$ [S2, unofficial].
* **Weights:** An nD vector $\vec{w}_{attr} = [w_1, w_2, \dots, w_n]$ where $w_j$ is the weight for the $j$-th attribute [S1].

**Steps:**

1. **Preprocessing and Background Removal:**
   * Extract nD voxel signatures for all voxels. Normalize the values [S2, unofficial].
   * (Optional) Identify background voxels (e.g., air in CT/MRI) in the most exterior regions. Use a simple region growing technique with these exterior voxels as seeds to remove them from the training set to prevent them from dominating the map due to high occurrence [S1][S2, unofficial].

2. **SOM Initialization:**
   * Initialize the SOM weight vectors $\vec{W}(C_i)$ with random values between zero and one. The weight vectors must have the same dimension as the input data [S1][S2, unofficial].

3. **SOM Training:**
   * Present non-background voxel signatures as training cases in random order until convergence. Each training case is often presented more than once [S1][S2, unofficial].
   * **Stage 1 (Global Structure):**
     * For each training case $\vec{T}$, find the Best Matching Unit (BMU), which is the cell $C_i$ with the minimum weighted Euclidean distance to $\vec{T}$ [S1][S2, unofficial].
     * The distance metric is weighted Euclidean distance: $d(\vec{A}, \vec{B}) = \sqrt{\sum_{j=1}^n w_j (A_j - B_j)^2}$ [S1].
     * Update weight $\vec{W}_{t+1}(C_i)$ for the BMU and its neighborhood using a Gaussian neighborhood function [S1].
     * The interpolation coefficient is $a = \eta \times nf1(td)$ [S2, unofficial].
     * The update rule is:
       $$ \vec{W}_{t+1}(C_i) = (1-a) \times \vec{W}_t(C_i) + a \times \vec{T} $$
       where $\eta$ is the learning rate (typically 0.3 in Stage 1) [S1][S2, unofficial].
     * The neighborhood function is:
       $$ nf1(td) = \exp\left(-\frac{td^2}{3}\right) $$
       where $td$ is the topological distance between the winner cell and the cell in focus (Euclidean distance between integer 2D coordinates for Kohonen maps) [S1].
   * **Stage 2 (Refinement):**
     * Continue training with the same random order of signatures [S1].
     * Use a modified neighborhood function $nf2(td, d)$ that depends on both topological distance ($td$) and the data distance ($d$) between the training case and the winner cell's weight vector [S1].
     * The update rule is the same, but $a = \eta \times nf2(td, d)$ [S2, unofficial].
     * The learning rate $\eta$ is typically increased to 0.5 in Stage 2 [S1].
     * The modified neighborhood function is:
       $$ nf2(td, d) = \min(d, 1) \times \exp\left(-\frac{td^2}{3}\right) $$
       where $d$ is the weighted Euclidean distance between $\vec{T}$ and $\vec{W}(BMU)$ [S1]. This allows signatures far from their winner cell to have more influence, preventing large homogeneous regions from dominating the map [S1].

4. **Dimensional Reduction:**
   * After training, map all voxels (including background) to the 2D map space [S1].
   * For each voxel, find its BMU in the SOM grid based on its signature similarity [S1].
   * Assign the coordinates of the BMU in the SOM grid to the voxel. This replaces the nD signature with 2D map coordinates [S1].

5. **Transfer Function Design in 2D Space:**
   * The user specifies the transfer function (optical properties like color and opacity) by interacting in the 2D map space [S1].
   * This is described as using dual domain interaction [S1].
   * The user can move Gaussian opacity functions on the map space to tune parameters [S1].
   * Automatic color transfer functions can be generated by assigning different colors to different regions of the SOM map [S1].

6. **Rendering:**
   * The actual multidimensional transfer function is the composition of the dimensional reduction function (mapping nD signature to 2D map coordinates) and the 2D transfer function (mapping 2D map coordinates to optical properties) [S1].
   * Evaluate Radial Basis Functions (RBF) for each non-background voxel to determine the transfer function response. This is solved using the Lapack library [S1].
   * Render the volume using OpenGL and Cg. Use hardware interpolation for map coordinates and precomputed normals by default. Allow user selection of color/opacity interpolation and on-the-fly normal computation for high-quality rendering [S1].

**Parameters:**
* **Learning Rate ($\eta$):** A constant between zero and one that determines the balance between convergence time and map stability. Typical values: 0.3 for Stage 1, 0.5 for Stage 2 [S1].
* **Map Size:** At least $20 \times 20$ cells for Kohonen maps; typical implementation uses $32 \times 32$ cells [S1]. For Spherical maps, at least seven subdivisions by icosahedron edge; typical implementation uses ten subdivisions [S1].
* **Weights:** Define the importance of each vector element. Suggested weights:
  * Statistical variables (mean, std dev, cubic root 3rd moment): 1.3, 1.0, and 0.7 respectively [S1].
  * Scalar and first/second derivative values: 1.0 for scalar, 1.0 for first derivative, 0.7 for second derivative [S1].
  * Hurricane dataset attributes: 1.0 for wind speed, 1.0 for pressure, 0.5 for temperature [S1].

**Edge Cases and Pitfalls:**
* **Background Influence:** Background voxels (e.g., air) have high occurrence and can negatively influence the map if included in training. They should be removed via region growing from exterior seeds if they do not carry useful information [S1][S2, unofficial].
* **Homogeneous Region Dominance:** Without the modified neighborhood function (Equation 4), large homogeneous regions of the volume would dominate the map, while important regions with fewer voxels (signatures far from their winner cells) would be badly represented [S1][S2, unofficial].
* **Information Loss:** Dimensional reduction causes loss and distortion of information, making accurate quantitative analysis impossible. The method is suitable only for qualitative aspects like shape and dissimilarity [S1].
* **Normals for Multivariate Data:** Precomputed normals cannot be used for multivariate data sets (e.g., Hurricane) because the attributes lack a clear physical meaning for normal orientation [S1].

## Subtopics

### [Self-Organizing Map](20001-self-organizing-map.md)
A Self-Organizing Map (SOM) is a neural network trained using unsupervised learning to produce a low-dimensional (typically two-dimensional), discretized representation of the input space of training samples. It maps high-dimensional data points onto a 2D grid organized by similarity, facilitating efficient data compression. In volume rendering, it structures voxel attributes (signatures) for transfer function design, building on [Self-Organizing Map Dimensional Reduction for Transfer Functions](6242-self-organizing-map-dimensional-reduction-for-transfer-funct.md).

### Multi-dimensional Transfer Function Design using Dimensional Reduction
A method for specifying multi-dimensional (nD) transfer functions by reducing the dimensionality of nD voxel signatures into a 2D map using Self-Organizing Maps (SOMs) and Radial Basis Functions (RBFs), allowing TF design in a simplified 2D space [S2, unofficial]. It explores two types of SOMs: Kohonen maps and spherical self-organizing maps [S2, unofficial]. Unlike 1D TFs which only use scalar values, this nD TF approach uses multi-dimensional voxel signatures (including gradient, curvature, etc.) to distinguish volume regions that have the same scalar value range [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Training time is quadratically related to map size (number of cells) and proportional to weight vector size [S1]. Dimensional reduction time is proportional to the number of non-background voxels, map size, and weight vector size [S1]. RBF evaluation time is proportional to the number of cells and the size of weight vectors [S1].
* **Memory Complexity:** Proportional to the number of cells in the SOM and the dimension of the weight vectors [S1].
* **Strengths:** Simplifies nD TF design by reducing it to 2D interaction; handles arbitrary dimensional voxel signatures; allows non-discrete classification representing uncertainty; automatic color TFs can emphasize details hard to visualize with other approaches [S1].
* **Limitations:** Loss and distortion of information makes accurate quantitative analysis impossible; precomputed normals cannot be used for multivariate data; training time increases with map size and weight vector dimension [S1].
* **When to use:** When designing multi-dimensional transfer functions for qualitative visualization of complex volume data, especially when the user needs to explore the relationship between multiple voxel attributes [S1].
* **When not to use:** When accurate quantitative analysis of the volume data is required during TF specification [S1].

## Background
The method was proposed in a paper by [S1] titled "Design of Multi-dimensional Transfer Functions Using Dimensional Reduction" (2007). It builds on the concept of Self-Organizing Maps (SOMs) introduced by Kohonen [KOH 97] and spherical self-organizing maps [SAN 2002] [S1]. The approach addresses the difficulty of designing multi-dimensional transfer functions by providing a simplified 2D interaction space [S1]. It is implemented using OpenGL, Cg, GLUT, GLUI, and Lapack library [S1].

## Sources
[S1] Design of Multi-dimensional Transfer Functions Using Dimensional Reduction, https://doi.org/10.2312/vissym/eurovis07/131-138, fetched 2026-10-26
[S2] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)

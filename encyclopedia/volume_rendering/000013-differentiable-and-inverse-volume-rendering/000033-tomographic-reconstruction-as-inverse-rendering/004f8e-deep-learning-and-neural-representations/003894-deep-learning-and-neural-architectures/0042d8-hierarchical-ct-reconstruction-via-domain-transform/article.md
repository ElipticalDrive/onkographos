# Hierarchical CT Reconstruction via Domain Transform

Also called: Hierarchical Domain Transform Decomposition, Hierarchical Deep Learning Tomographic Reconstruction, Hierarchical Deep Learning for Tomographic Reconstruction

## Overview
Hierarchical CT Reconstruction via Domain Transform is a deep learning framework that solves large-scale inverse problems, such as tomographic reconstruction, by decomposing the non-local, space-variant integral transform into a sequence of simpler, local hierarchical steps using virtual intermediate data representations [S1, S2]. Unlike generic fully connected networks that require $O(n^2)$ parameters for 2D data and become intractable for realistic sizes (e.g., $512^4$), this method uses sparse connections to achieve $O(n \log n)$ parameter complexity, making high-resolution 3D reconstruction computationally feasible [S1]. It sets itself apart from siblings like [Deep Image Prior Reconstruction](1221-deep-image-prior-reconstruction.md) by explicitly defining an intermediate "partial line integral" domain and a deterministic hierarchical progression of integration lengths, rather than relying on implicit priors or generic end-to-end mapping without structural decomposition [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Sinogram data $p(v)$, representing line integrals in the line integral domain. For the standard implementation, this is a 2D parallel-beam sinogram with dimensions $512 \times 512$ (512 radial bins, 512 projection angles) [S1].
*   **Output:** Reconstructed image $f(u)$, representing voxel values in the voxel domain. For the standard implementation, this is a $512 \times 512$ image [S1].

**Data Structures:**
The method operates on a hierarchy of stages $L=0$ to $L=N$ [S1]. The data at each stage is defined by three fields:
1.  Number of depth bins ($N_t$)
2.  Number of projection angles ($N_\theta$)
3.  Number of radial bins ($N_r$)

The total data size ($N_t \times N_\theta \times N_r$) is kept approximately constant across stages to preserve information [S1]. The progression for a 512x512 system is:

| Stage ($L$) | Domain | $N_t$ (Depth) | $N_\theta$ (Angles) | $N_r$ (Radial) |
| :--- | :--- | :--- | :--- | :--- |
| 0 | Line Integrals | 1 | 512 | 512 |
| 1 | Partial Integrals | 2 | 256 | 512 |
| 2 | Partial Integrals | 8 | 64 | 512 |
| 3 | Partial Integrals | 32 | 16 | 512 |
| 4 | Partial Integrals | 128 | 4 | 512 |
| 5 | Image Voxels | 512 | 1 | 512 |

The ratio of depth bins to projection angles between stages does not need to be a power of two or an integer, as the network handles resampling and interpolation [S1].

**Core Concept: Partial Line Integrals**
The method introduces a virtual intermediate domain called "partial line integrals" $q_\alpha(v,t)$ [S1]. This is synthesized by applying a window function $\Pi(\cdot)$ to the integration of the forward model:
$$ q_\alpha(v,t) = \int K(u,v)f(u)\Pi\left(\frac{t-u}{\alpha}\right)du $$
where:
*   $K(u,v) = \delta(u_x \cos v_\theta + u_y \sin v_\theta - v_r)$ is the CT forward kernel (Dirac delta function) [S1].
*   $\Pi(x) = 1$ for $x < 0.5$ and $0$ elsewhere [S1].
*   $\alpha$ is a scale factor controlling the window size (integration length) [S1].
*   $t$ is a parameter specifying the location of the window [S1].

The hierarchy is defined by a sequence of decreasing scale factors $\alpha_1 > \alpha_2 > \dots > \alpha_N$ [S1].
*   As $\alpha \to \infty$, $q_\alpha(v,t)$ equals the original measurement $p(v)$ (line integrals) [S1].
*   As $\alpha \to 0$, the window becomes a Dirac delta impulse, and $q_\alpha(v,t)$ approaches the voxel value $f(u)$ (specifically, when $\theta=0$, $r=x, t=y$) [S1].

**Algorithm Steps:**

1.  **Define Hierarchy:** Establish $L$ hierarchical stages (e.g., $L=5$). Define the data dimensions $(N_t, N_\theta, N_r)$ for each stage such that $N_\theta$ decreases and $N_t$ increases, keeping total size constant [S1].
2.  **Initialize Network:** Construct a feed-forward network with $L$ hierarchical stages. Each stage consists of a "Sparse Connection Layer" followed by optional convolutional layers [S1].
    *   **Sparse Connection Layer:** Implements a linear transform where each input neuron connects only to a small neighborhood of output neurons. Empirical neighborhood size: $3 \text{ depths} \times 5 \text{ angles} \times 3 \text{ radial bins}$ [S1].
    *   **Implementation:** Use a sparse matrix structure to store only non-zero weights. The forward operator is $y = W x$, and the backpropagation operator is $\nabla x = W^T \nabla y$ [S1].
    *   **Convolutional Layers:** Layer L1 is a sinogram domain convolutional layer (kernel size 512). Layers L2-L5 are image domain convolutional layers (3x3 kernels) [S1].
3.  **Pre-training (Optional):** Pre-train each sparse connection layer individually to initialize weights to a reasonable order of magnitude. This reduces total training time but does not affect the final loss function [S1].
4.  **End-to-End Training (Noise-Based):**
    *   **Data:** Use 200 realizations of computer-generated white Gaussian random noise patterns and their corresponding distance-driven forward projections [S1].
    *   **Labels:** Analytically generate intermediate training labels for each stage using Filtered Back Projection (FBP) onto the corresponding non-isotropic voxel grids at that stage [S1].
    *   **Optimization:** Train end-to-end using Mean Squared Error (MSE) loss and Stochastic Gradient Descent (SGD) with batch size 20 [S1].
    *   **Vanishing Gradient Mitigation:** Update only a single network layer per iteration while freezing others. The layer to be updated is randomly selected at each iteration [S1].
    *   **Activation:** Exclude non-linear activation units during this phase to constrain the network to learning a linear inverse operator [S1].
5.  **End-to-End Training (Clinical Refinement):**
    *   **Data:** Use 200 clinical CT images. Create training pairs by reprojection of clinical CT images with parallel-beam geometry and insertion of random noise [S1].
    *   **Activation:** Include non-linear activation units (e.g., ReLU) in convolutional layers to learn non-linear prior information [S1].
    *   **Optimization:** Continue end-to-end training with MSE loss and SGD [S1].
6.  **Inference:** Pass the input sinogram $p(v)$ through the trained network. The output of the final stage $L_N$ is the reconstructed image $f(u)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_connection_forward(input_data, sparse_matrix):
    """
    Performs forward pass for a sparse connection layer.
    input_data: flattened tensor of shape (batch_size, in_size)
    sparse_matrix: sparse matrix W of shape (out_size, in_size)
    """
    # Flatten input data
    flat_input = reshape(input_data, [-1, input_data.shape[-1]])
    # Matrix multiplication: output = W * input
    flat_output = sparse_matmul(sparse_matrix, flat_input)
    # Reshape output to stage dimensions
    stage_output = reshape(flat_output, input_data.shape[:-1] + (sparse_matrix.shape[0],))
    return stage_output

def sparse_connection_backward(grad_output, sparse_matrix):
    """
    Performs backward pass for a sparse connection layer.
    grad_output: gradient of loss w.r.t output, shape (batch_size, out_size)
    sparse_matrix: sparse matrix W of shape (out_size, in_size)
    """
    # Backpropagation operator: grad_input = W^T * grad_output
    grad_input = sparse_matmul(transpose(sparse_matrix), grad_output)
    return grad_input

def train_noise_phase(network_layers, sinograms, intermediate_labels, num_epochs, batch_size):
    """
    Phase 1: Train with random noise to learn linear inverse operator.
    """
    optimizer = SGD(learning_rate=0.01)
    
    for epoch in range(num_epochs):
        # Randomly select one layer to update
        layer_idx = random_int(0, len(network_layers))
        
        with GradientTape() as tape:
            # Forward pass through all layers
            current_data = sinograms
            for i, layer in enumerate(network_layers):
                # Only compute gradients for the selected layer
                if i == layer_idx:
                    current_data = sparse_connection_forward(current_data, layer['weights'])
                else:
                    # Freeze other layers: just pass data through without gradient tracking
                    current_data = sparse_connection_forward(current_data, layer['weights'])
            
            # Calculate loss against the intermediate label for the final stage
            loss = mean(square(current_data - intermediate_labels[-1]))
            
        gradients = tape.gradient(loss, network_layers[layer_idx]['weights'])
        optimizer.apply_gradients(zip(gradients, network_layers[layer_idx]['weights']))

def train_clinical_phase(network_layers, clinical_sinograms, clinical_labels, num_epochs, batch_size):
    """
    Phase 2: Refine with clinical data and non-linear activations.
    """
    optimizer = SGD(learning_rate=0.01)
    
    for epoch in range(num_epochs):
        # Randomly select one layer to update
        layer_idx = random_int(0, len(network_layers))
        
        with GradientTape() as tape:
            current_data = clinical_sinograms
            for i, layer in enumerate(network_layers):
                # Include non-linear activations in this phase
                current_data = sparse_connection_forward(current_data, layer['weights'])
                if layer['conv'] is not None:
                    current_data = layer['conv'](current_data)
            
            loss = mean(square(current_data - clinical_labels))
            
        gradients = tape.gradient(loss, network_layers[layer_idx]['weights'])
        optimizer.apply_gradients(zip(gradients, network_layers[layer_idx]['weights']))

def reconstruct(sinogram, network_layers):
    """
    Inference: Reconstruct image from sinogram.
    """
    current_data = sinogram
    for layer in network_layers:
        current_data = sparse_connection_forward(current_data, layer['weights'])
        if layer['conv'] is not None:
            current_data = layer['conv'](current_data)
    return current_data
```

**Parameters:**
*   $\alpha$: Scale factor for the window function. Varies from $\infty$ (original measurement) to $0$ (Dirac delta impulse) across stages [S1].
*   $t$: Location parameter of the window [S1].
*   $\Pi(x)$: Window function, 1 for $x < 0.5$, 0 otherwise [S1].
*   Neighborhood Size: $3 \times 5 \times 3$ (depths $\times$ angles $\times$ radial bins) [S1].
*   Batch Size: 20 [S1].
*   Optimizer: Stochastic Gradient Descent [S1].
*   Weight Initialization: Sparse connections initialized with all ones; Convolution kernels with Glorot uniform initializer [S1].
*   Loss Function: Mean Squared Error [S1].

**Edge Cases and Pitfalls:**
*   **Parameter Explosion:** Implementing the stages as fully connected layers would require $512^4$ (69 billion) parameters per stage, which is intractable [S1]. The sparse connection layer is essential [S1].
*   **Vanishing Gradients:** During end-to-end training, gradients may vanish. This is mitigated by updating only one layer per iteration while freezing others [S1].
*   **Noise Learning:** If non-linear activations are used during noise-based training, the network may learn the appearance of noise as prior information. Non-linear activations are excluded during this phase to prevent this [S1].

## Subtopics

### [Hierarchical CT Reconstruction via Partial Line Integrals](23797-hierarchical-ct-reconstruction-via-partial-line-integrals.md)
This method solves the tomographic inverse problem by decomposing the transformation from line integrals (sinograms) to image voxels into a hierarchy of incremental steps using an intermediate representation called partial line integrals. Unlike generic fully connected networks that require $O(n^2)$ parameters, this approach uses sparse connections to achieve $O(n \log n)$ parameter complexity, making high-resolution 3D reconstruction computationally feasible. It builds on the domain transform concept by explicitly defining the intermediate data structure and the hierarchical progression of integration lengths.

## Operating characteristics
*   **Time Complexity:** The computational complexity scales linearly with data size, even for 3D extension, due to sparse network connections [S1].
*   **Memory Complexity:** The number of parameters scales as $O(n \log n)$ for 2D and $O(n^2 \log n)$ for 3D, where $n$ is the data dimension (e.g., $512 \times 512$) [S1]. For a 2D $512 \times 512$ system, the network uses ~42 million parameters, which is 0.06% of the 69 billion parameters required by a fully connected layer [S1]. For 3D, it is estimated to require ~21 billion parameters compared to 18 quadrillion for a fully connected network [S1].
*   **Training Time:** In the 2D implementation, training took ~4 hours for pre-training individual layers and ~1 day for end-to-end refinement on an NVIDIA Tesla V100 GPU [S1].
*   **Strengths:** Scalability to full-size data (e.g., $512^4$); avoids brute-force dense networks; visually matches FBP quality while allowing for noise reduction via clinical training [S1, S2].
*   **Limitations:** Requires careful selection of hierarchical stage dimensions; initial implementation limited to 2D parallel-beam geometry (extension to 3D and fan/cone-beam is conceptual) [S1].
*   **When to Use:** Large-scale tomographic reconstruction problems where traditional iterative methods are too slow or fully connected deep learning models are intractable due to memory constraints [S1].
*   **When Not to Use:** Small-scale problems where standard FBP or iterative methods are sufficient and faster to implement; problems requiring strict physical constraints that are not captured by the learned linear/non-linear priors [S1].

## Background
The hierarchical approach was conceived independently of the AUTOMAP approach [S1]. Prior attempts using supervised learning relied on brute-force fully connected networks limited to $128^4$ system matrix sizes, which could not practically scale to realistic data sizes like $512^4$ or $512^6$ [S1]. This work presented a feasibility demonstration of full-scale learnt reconstruction for 2D CT, showing that hierarchical decomposition of the domain transform allows for data-driven solvers that do not rely on the structure of direct or iterative inversion techniques [S1, S2]. The method is extendable to other imaging problems such as emission and magnetic resonance reconstruction [S1].

## Sources
[S1] Deep learning tomographic reconstruction through hierarchical decomposition of domain transforms., https://doi.org/10.1186/s42492-022-00127-y, fetched 2026-10-26
[S2] A hierarchical approach to deep learning and its application to tomographic reconstruction, https://doi.org/10.1117/12.2534615, fetched 2026-10-27

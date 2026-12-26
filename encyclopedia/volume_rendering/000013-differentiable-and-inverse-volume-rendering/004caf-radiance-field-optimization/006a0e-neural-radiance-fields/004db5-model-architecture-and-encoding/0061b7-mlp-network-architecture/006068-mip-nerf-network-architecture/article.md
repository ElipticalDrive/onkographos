# Mip-NeRF Network Architecture

Also called: Mip-NeRF RGB-D Network Architecture

## Overview
This architecture is a compact, fully-connected multilayer perceptron (MLP) designed for neural radiance fields, specifically optimized for efficiency and integration with depth-assisted training [S1]. It differs from the original NeRF architecture by reducing the hidden layer dimensions and simplifying the branch structure, resulting in a smaller model footprint while maintaining structural similarity [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A 3D point $\mathbf{x} \in \mathbb{R}^3$ and a viewing direction $\mathbf{d} \in \mathbb{R}^3$ [S1].
*   **Outputs:** RGB color $\mathbf{c} \in \mathbb{R}^3$ [S1]. (Density output is not detailed in the sources.)

**Data Structures and Layout**
The network processes inputs through a sequential stream that branches for direction conditioning [S1].
1.  **Positional Encoding:** Inputs $\mathbf{x}$ and $\mathbf{d}$ are encoded using hierarchical positional encoding $\gamma$ [G].
    *   $\gamma(\mathbf{x})$ produces a 96-dimensional vector [S1].
    *   $\gamma(\mathbf{d})$ produces a 27-dimensional vector [S1].
2.  **Hidden Layers:** The encoded position $\gamma(\mathbf{x})$ is passed through four fully connected (FC) hidden layers, each with 256 channels and ReLU activation [S1].
3.  **Direction Conditioning:** The 256-dimensional feature vector from the fourth hidden layer is concatenated with $\gamma(\mathbf{d})$ (27 dims) [S1].
4.  **Output Layer:** The concatenated 283-dimensional vector is processed by a final fully connected layer with 128 channels, followed by a Sigmoid activation to produce RGB values [S1].

**Numbered Steps**
1.  Encode the input 3D point $\mathbf{x}$ using positional encoding $\gamma(\mathbf{x})$ [S1].
2.  Pass $\gamma(\mathbf{x})$ through four fully connected hidden layers, each with 256 channels and ReLU activation [S1].
3.  Extract the 256-dimensional feature vector from the output of the fourth hidden layer [S1].
4.  Encode the viewing direction $\mathbf{d}$ using positional encoding $\gamma(\mathbf{d})$ [S1].
5.  Concatenate $\gamma(\mathbf{d})$ to the feature vector from Step 3 [S1].
6.  Pass the concatenated vector through a final fully connected layer with 128 channels [S1].
7.  Apply Sigmoid activation to the output of the final layer to produce RGB radiance values [S1].

**Formulas**
Let $\mathbf{h}_0 = \gamma(\mathbf{x})$.
$$ \mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 \mathbf{h}_0 + \mathbf{b}_1) $$
$$ \mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2) $$
$$ \mathbf{h}_3 = \text{ReLU}(\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3) $$
$$ \mathbf{h}_4 = \text{ReLU}(\mathbf{W}_4 \mathbf{h}_3 + \mathbf{b}_4) $$
$$ \mathbf{h}_{\text{concat}} = [\mathbf{h}_4; \gamma(\mathbf{d})] $$
$$ \mathbf{c} = \text{Sigmoid}(\mathbf{W}_c \mathbf{h}_{\text{concat}} + \mathbf{b}_c) $$
where $\mathbf{h}_0 \in \mathbb{R}^{96}$, $\mathbf{h}_1, \mathbf{h}_2, \mathbf{h}_3, \mathbf{h}_4 \in \mathbb{R}^{256}$, $\mathbf{h}_{\text{concat}} \in \mathbb{R}^{283}$, $\mathbf{c} \in \mathbb{R}^{128}$ (mapped to RGB), and $\mathbf{W}_i, \mathbf{b}_i$ denote the weight matrices and bias vectors for each layer [S1].

**Parameters**
*   Hidden layer size: 256 channels for the 4 main hidden layers [S1].
*   Output layer size: 128 channels before the final activation [S1].
*   Activation function for hidden layers: ReLU [S1].
*   Activation function for output layer: Sigmoid [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def relu(x):
    return [max(0.0, v) for v in x]

def linear(x, W, b):
    return [sum(x[i] * W[i][j] for i in range(len(x))) + b[j] for j in range(len(b))]

def concat(a, b):
    return a + b

def sigmoid(x):
    return [1.0 / (1.0 + exp(-v)) for v in x]

def mipnerf_forward(x_enc, d_enc, W1, b1, W2, b2, W3, b3, W4, b4, W_c, b_c):
    # x_enc: [96], d_enc: [27]
    h1 = relu(linear(x_enc, W1, b1))
    h2 = relu(linear(h1, W2, b2))
    h3 = relu(linear(h2, W3, b3))
    h4 = relu(linear(h3, W4, b4))
    h_concat = concat(h4, d_enc)
    rgb = sigmoid(linear(h_concat, W_c, b_c))
    return rgb
```

**Edge Cases and Pitfalls**
*   **Depth Uncertainty:** The architecture is designed for RGB-D inputs where sensor depth uncertainty is assumed to be Gaussian in inverse depth [S1].
*   **Activation Mismatch:** Ensure Sigmoid is applied only to RGB outputs as specified, to prevent incorrect radiance scaling [S1].

## Operating characteristics
*   **Efficiency:** The network is smaller and more efficient than the original NeRF architecture [S1].
*   **Performance:** Maintains reconstruction quality despite noisy depth measurements, such as Gaussian noise with a standard deviation of 0.01 m in inverse depth [S1].
*   **Complexity:** Not given in the sources.
*   **Memory:** Reduced memory footprint due to the compact 256-channel hidden layers compared to larger baseline architectures [S1].

## Background
*   **Origin:** Proposed in "Mip-NeRF RGB-D: Depth Assisted Fast Neural Radiance Fields" [S1].
*   **History:** Designed as a more efficient alternative to the original NeRF for depth-assisted reconstruction tasks [S1].
*   **Usage:** Tested on simulated datasets with noisy depth measurements [S1].

## Sources
[S1] Mip-NeRF RGB-D: Depth Assisted Fast Neural Radiance Fields, https://zenodo.org/records/7945227, fetched 2026-10-26

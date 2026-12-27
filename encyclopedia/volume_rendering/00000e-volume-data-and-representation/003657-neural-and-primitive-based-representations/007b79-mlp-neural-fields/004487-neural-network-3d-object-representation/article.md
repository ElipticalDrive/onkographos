# Neural Network 3D Object Representation

Also called: MLP Implicit Surface Representation, Neural Implicit Surface, O-Net, Occupancy Network

## Overview
Neural Network 3D Object Representation, commonly known as the Occupancy Network (O-Net), represents 3D geometry as a continuous implicit function mapping spatial coordinates to an occupancy value [S1, S2]. It parameterizes the object's boundary as the decision boundary of a neural network, enabling high-fidelity reconstruction at arbitrary resolutions without discretization artifacts [S1]. The representation requires a watertight contour [S1]. It differs from signed distance field methods by classifying points as strictly inside or outside a contour rather than computing distance values [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point $\mathbf{p} \in \mathbb{R}^3$ representing a coordinate in object space. Optionally, an observation vector $\mathbf{x}$ (e.g., images or features) conditioning the shape [S1].
*   **Output:** A scalar occupancy value $o \in \{0, 1\}$ indicating membership, where 0 is outside and 1 is inside [S1]. The trained network outputs a value in $[0, 1]$ for binary classification [S1].

**Data Structures:**
*   **Network Parameters $\theta$:** The weights and biases of a multilayer feed-forward neural network (MLP) [S1, S2].
*   **Training Data:** A set of labeled points $\{(\mathbf{p}_i, y_i)\}$, where $y_i \in \{0, 1\}$ [S2]. Points are sampled from the surface, inside, and outside the object [S2].

**Steps:**
1.  **Data Generation:** For complex shapes, generate training examples consisting of points on the object's surface, points on inclosed surfaces (inside), and points on enclosing surfaces (outside) [S2].
2.  **Labeling:** Use a heuristic based on surface normals to determine if a point in the vicinity of the surface belongs to the inside or outside of the object [S2].
3.  **Network Definition:** Define the basic mapping as $o: \mathbb{R}^3 \rightarrow \{0, 1\}$ [S1]. When conditioned on observation $\mathbf{x}$, define the network $f_\theta : \mathbb{R}^3 \times \mathcal{X} \rightarrow [0, 1]$ [S1]. For simple analytical forms, specify parameters manually; otherwise, learn them [S2].
4.  **Training:** Train the network on the generated examples using the backpropagation technique [S2].
5.  **Evaluation:** Test the representation by repeated evaluations of the network for points inside the object space [S2]. The shape is implicitly defined as the 0.5-level set of the neural function [S1].

**Formulas:**
The basic mapping for a point $\mathbf{p}$ is:
$$ o: \mathbb{R}^3 \rightarrow \{0, 1\} \quad (1) $$

When conditioned on observation $\mathbf{x}$, the network $f_\theta$ is defined as:
$$ f_\theta : \mathbb{R}^3 \times \mathcal{X} \rightarrow [0, 1] \quad (2) $$

The geometric shape $\mathcal{S}$ is the 0.5-level set:
$$ \mathcal{S} = \{ \mathbf{p} \mid f_\theta(\mathbf{p}, \mathbf{x}) = 0.5 \} \quad (3) $$

**Parameters:**
*   $\theta$: Parameters of the neural network $f_\theta$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu(x):
    return max(0.0, x)

def occupancy_forward(p, x, weights, biases, hidden_dim, num_layers):
    """
    Forward pass for the Occupancy Network.
    p: list of floats [x, y, z] representing the 3D point.
    x: list of floats representing the conditioning observation (optional).
    weights: list of 2D lists, weights[i] is the weight matrix for layer i.
    biases: list of 1D lists, biases[i] is the bias vector for layer i.
    hidden_dim: integer, width of hidden layers.
    num_layers: integer, total number of linear layers (including output).
    Returns: float representing occupancy probability in [0, 1].
    """
    # Concatenate point and observation if observation exists
    input_vec = p + x if x else p
    
    h = list(input_vec)
    for i in range(num_layers):
        out_dim = len(biases[i])
        new_h = [0.0] * out_dim
        for j in range(out_dim):
            val = biases[i][j]
            for k in range(len(h)):
                val += weights[i][j][k] * h[k]
            new_h[j] = val
        h = new_h
        # Apply activation if not the final layer
        if i < num_layers - 1:
            # [G] Standard ReLU activation is typical for O-Net MLPs.
            h = [relu(v) for v in h]
    
    # Final layer outputs a single logit; apply sigmoid to bound to [0, 1]
    # for binary classification [S1, S2].
    return 1.0 / (1.0 + math.exp(-h[0]))

def generate_training_data(surface_points, normals):
    """
    Generates training labels for points near the surface using a normal-based heuristic.
    surface_points: list of 3D points on the mesh surface.
    normals: list of 3D normal vectors corresponding to surface_points.
    Returns: list of tuples (point, label).
    """
    training_data = []
    # [G] Heuristic: Sample points along the normal direction.
    # Points in the direction of the normal are outside, opposite are inside.
    for i, point in enumerate(surface_points):
        normal = normals[i]
        # Sample a point slightly outside
        p_out = [point[j] + 0.01 * normal[j] for j in range(3)]
        training_data.append((p_out, 0)) # Outside
        # Sample a point slightly inside
        p_in = [point[j] - 0.01 * normal[j] for j in range(3)]
        training_data.append((p_in, 1)) # Inside
    return training_data
```

## Subtopics

### [Implicit methods (SDF-based)](12421-implicit-methods-sdf-based.md)
Represents geometry using a Signed Distance Function (SDF) instead of binary occupancy. It defines the surface as the zero-level set of the distance function, allowing for explicit distance queries and smoother gradients compared to the binary classification of O-Net. Choose this when distance accuracy or smoothness is required.

## Operating characteristics
*   **Time Complexity:** Evaluation is $O(L \cdot D^2)$ per point, where $L$ is the number of layers and $D$ is the hidden dimension [G]. Training requires generating labeled samples and backpropagation [S2].
*   **Memory Complexity:** $O(L \cdot D^2)$ to store network weights [G].
*   **Strengths:** Resolution-independent continuous representation; compact storage of network parameters [S1, S2].
*   **Limitations:** Requires a watertight contour for strict occupancy definition [S1]; sampling strategy for training data is critical [S2]; inference speed depends on MLP evaluation speed [G].

## Background
The concept of representing 3D objects using neural networks was introduced in early work on affine transformations of 3D objects [S2]. This foundational paper demonstrated that a feed-forward neural network could map 3D coordinates to binary membership values, trained via backpropagation on heuristically generated surface data [S2]. The term "Occupancy Network" (O-Net) was later formalized in surveys as a specific instance of Implicit Neural Representation (INR) for 3D shape reconstruction [S1]. It builds on the principle that a neural network can serve as a continuous implicit function for geometry [S1].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S2] Affine transformations of 3D objects represented with neural networks, https://doi.org/10.1109/im.2001.924438, fetched 2026-10-26

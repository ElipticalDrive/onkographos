# Neural Network 3D Object Representation

Also called: MLP Implicit Surface Representation, Neural Implicit Surface, O-Net, Occupancy Network

## Overview
Neural Network 3D Object Representation, commonly known as the Occupancy Network (O-Net), is a continuous implicit representation that maps 3D spatial coordinates to a binary occupancy value indicating whether a point lies inside or outside a target object [S1, S2]. It solves the problem of compact 3D shape reconstruction by parameterizing the object's boundary as the decision boundary of a multilayer feed-forward neural network [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point $p \in \mathbb{R}^3$ in object space, and optionally an observation context $x \in \mathcal{X}$ (e.g., 2D images or 3D points) [S1].
*   **Output:** A scalar occupancy probability $o \in [0, 1]$ from the network, representing the likelihood that $p$ belongs to the object [S1].

**Data Structures:**
*   **Neural Network $f_\theta$:** A multilayer feed-forward neural network (MLP) [S2].
    *   **Parameters $\theta$:** Weights and biases of the MLP [S1].
    *   **Architecture:** Specific layer sizes and activation functions are not given in the sources [S2].

**Formulas:**
The fundamental mapping is defined as [S1]:
$$o: \mathbb{R}^3 \rightarrow \{0, 1\} \quad (1)$$
When conditioned on an observation $x$, the network becomes a binary classifier [S1]:
$$f_\theta : \mathbb{R}^3 \times \mathcal{X} \rightarrow [0, 1] \quad (2)$$
The geometric surface $\mathcal{S}$ is implicitly defined as the 0.5-level set of the network output [S1]:
$$\mathcal{S} = \{p \mid f_\theta(p, x) = 0.5\} \quad (3)$$

**Parameters:**
*   $\theta$: The learnable parameters of the neural network $f_\theta$ [S1].

**Algorithm Steps:**
1.  **Data Generation:** Generate training examples consisting of points on the object's surface, points inside the object (enclosed), and points outside the object (enclosing) [S2].
2.  **Labeling Heuristic:** Use surface normals to determine if a point in the vicinity of the surface belongs to the inside or outside of the object [S2].
3.  **Initialization:** For objects with simple analytical forms (e.g., sphere, cube), specify the network's parameters manually [S2]. For complex shapes, proceed to training [S2].
4.  **Training:** Train the network $f_\theta$ on the generated examples using backpropagation to minimize classification error [S2].
5.  **Evaluation:** Test the representation by repeatedly evaluating the network for points inside the object space [S2].
6.  **Surface Extraction:** Identify the surface $\mathcal{S}$ where $f_\theta(p, x) \approx 0.5$ [S1].

**Edge Cases and Pitfalls:**
*   **Watertight Requirement:** The occupancy representation requires a watertight contour to define a clear inside/outside distinction [S1]. Non-watertight meshes may produce ambiguous occupancy values near boundaries [S1].

## Subtopics

### [Implicit methods (SDF-based)](12421-implicit-methods-sdf-based.md)
Implicit methods (SDF-based) represent 3D geometry by parameterizing a continuous Signed Distance Function (SDF) using a neural network. Unlike binary occupancy networks, they provide explicit distance information for smoother gradients and handle non-watertight structures better. Choose this variant when distance metrics or non-watertight geometry are required. It builds on Neural Network 3D Object Representation by specifying the SDF functional form and using coordinate-based MLPs.

## Operating characteristics
*   **Memory Complexity:** Memory usage is proportional to the number of parameters in the MLP, which is compact compared to discrete representations [S2].
*   **Time Complexity:** Evaluation is a single forward pass per point [S2]. Surface extraction requires sampling many points to find the 0.5 level set, which can be computationally expensive [S1].
*   **Strengths:** The representation is accurate and compact, hardware implementable, and offers the ability for faster representation and real-time rendering [S2].
*   **Limitations:** Requires watertight geometry for a clear occupancy definition [S1].

## Background
The concept of representing 3D objects using neural networks was introduced in early work on affine transformations of 3D objects [S2]. This foundational paper demonstrated that feed-forward neural networks could accurately represent simple and complex 3D shapes by mapping 3D coordinates to binary occupancy values, trained via backpropagation [S2]. The method is a key component of Implicit Neural Representations (INR) for 3D geometry [S1].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S2] Affine transformations of 3D objects represented with neural networks, https://doi.org/10.1109/im.2001.924438, fetched 2026-10-26

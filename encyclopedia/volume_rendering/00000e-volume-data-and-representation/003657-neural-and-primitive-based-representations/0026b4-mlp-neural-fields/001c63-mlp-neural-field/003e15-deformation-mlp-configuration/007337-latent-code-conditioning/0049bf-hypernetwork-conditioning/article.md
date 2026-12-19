# HyperNetwork Conditioning

Also called: HyperNetwork

## Overview
HyperNetwork Conditioning integrates instance-specific latent codes into a neural field decoder by using a secondary network (the hypernetwork) to predict the decoder's weights and biases directly from the code [S1, unofficial][S2, unofficial]. Unlike concatenation-based conditioning, which shares a single set of decoder parameters across all instances and relies on the decoder to disentangle the latent code, HyperNetwork Conditioning generates a unique, instance-specific neural field for each input [S2, unofficial]. This allows the primary decoder network to maintain lower complexity while the hypernetwork handles the instance-specific variations [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A latent code vector $z \in \mathbb{R}^n$ representing a specific data instance [S1, unofficial].
*   **Output:** The weights $W$ and biases $b$ for one or more layers of the primary neural field decoder (hyponetwork) [S1, unofficial].

**Data Structures:**
*   **Latent Code ($z$):** A dense vector of size $n$ [S1, unofficial].
*   **Hypernetwork Parameters:** Learnable weights and biases of the hypernetwork itself [G].
*   **Hyponetwork Parameters:** The predicted weights $W \in \mathbb{R}^{m \times l}$ and biases $b \in \mathbb{R}^l$ for a specific layer of the decoder [S1, unofficial].

**Formulas:**
The hypernetwork $\Psi$ maps the latent code to the hyponetwork parameters:
$$ \Psi : \mathbb{R}^n \rightarrow \mathbb{R}^{mln}, \quad z \mapsto \Psi(z) = (W_{(0,0)}, \dots, W_{(m,l)}, b_0, \dots, b_m) $$
where $W \in \mathbb{R}^{m \times l}$ and $b \in \mathbb{R}^l$ [S1, unofficial]. (Note: The source notation $\mathbb{R}^{mln}$ denotes the flattened parameter space; the actual element count is $ml + l$.)

**Steps:**
1. Encode the input instance into a latent code $z$ (via an encoder or as a learnable parameter) [G].
2. Pass $z$ through the Hypernetwork $\Psi$ [S1, unofficial].
3. The Hypernetwork outputs the weight matrix $W$ and bias vector $b$ for the target layer of the decoder [S1, unofficial].
4. The decoder uses these predicted parameters to compute the output for the spatial coordinates $x$ via a linear transformation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hypernetwork_conditioning(z, hypernet_fn, layer_shape):
    """
    z: latent code vector of shape (n,)
    hypernet_fn: callable hypernetwork that maps z to flattened parameters
    layer_shape: tuple (m, l) for input and output dimensions of the target layer
    Returns:
    W: weight matrix of shape (l, m)
    b: bias vector of shape (l,)
    """
    m, l = layer_shape
    # 1. Predict parameters from latent code
    params_flat = hypernet_fn(z)
    
    # 2. Reshape parameters into W and b
    num_weights = m * l
    W_flat = params_flat[:num_weights]
    b_flat = params_flat[num_weights:]
    
    # Reshape to match standard matrix multiplication convention y = W @ x + b
    W = W_flat.reshape(l, m)
    b = b_flat.reshape(l)
    
    return W, b

def forward_with_hypernet(x, z, hypernet_fn, layer_shapes):
    """
    x: input spatial coordinates of shape (k,)
    z: latent code
    hypernet_fn: hypernetwork function mapping z to flattened parameters
    layer_shapes: list of (m, l) tuples for each decoder layer
    Returns:
    output: final prediction
    """
    current = x
    for i, (m, l) in enumerate(layer_shapes):
        # Predict weights for this layer using the hypernetwork
        W, b = hypernetwork_conditioning(z, hypernet_fn, (m, l))
        
        # Apply linear transformation: y = W @ x + b
        current = W @ current + b
        
        # Apply non-linearity if not the final layer (standard ReLU [G])
        if i < len(layer_shapes) - 1:
            current = [max(0.0, val) for val in current]
            
    return current
```

**Parameters:**
*   **Hypernetwork Depth:** Typically implemented with three layers (two hidden layers) [S1, unofficial].
*   **Latent Code Dimension ($n$):** General latent codes in this context typically use $D=512$ for general volumetric data or $D=256$ for shape space learning [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Special Case Equivalence:** Conditioning via concatenation is a special case of a hypernetwork where the hypernetwork is a single affine layer that only predicts the biases of the hyponetwork [S1, unofficial].
*   **Parameter Generation:** The hypernetwork predicts all parameters (weights and biases) of the hyponetwork, requiring careful initialization to avoid degenerate weight configurations [S1, unofficial].
*   **Precision:** Predicting weights directly operates in a higher-dimensional parameter space, which may require stable optimizers like ADAM with a learning rate of $1 \times 10^{-4}$ [S1, unofficial].

## Subtopics

### Hybrid Conditioning
Uses a combination of global and local latent codes [S2, unofficial]. One global code encodes basic information shared between instances, while several local codes encode instance-specific details [S2, unofficial]. This allows the hypernetwork to handle both shared structural features and specific variations [S2, unofficial].

### Attribute Map
Maps a per-image learnable latent code $\beta$ to a set of attribute values $\alpha$ for controlling specific elements of the rendering [S3]. The input is the latent code $\beta$, and the output is $A$ attributes $\alpha$ [S3]. This is often used for controllable generation where specific attributes are manipulated via the latent code [S3].

### Sparse Connection Layers
A network layer that realizes transforms with a high degree of locality without using a fully-connected network, reducing dimensionality [S4]. Connections are pre-determined by imaging geometry (e.g., mapping input points to line segments in various orientations) [S4]. Each input point is mapped to small line segments in various orientations at the output, illustrating partial line integral representation [S4]. Linear activation is used for these layers; non-linear activation or convolutional layers between them are suggested for future improvement [S4]. Pre-determined connections based on imaging geometry may not be optimal; dynamic routing algorithms could prune or create connections during training [S4]. Enables $O(n \log n)$ parameter scaling versus $O(n^2)$ for dense layers by localizing phase dependencies [S4].

## Operating characteristics
*   **Time Complexity:** Inference requires running the hypernetwork to generate weights for each layer, adding overhead to the forward pass compared to concatenation [S2, unofficial].
*   **Memory Complexity:** The hypernetwork must store parameters to predict all weights of the decoder [S2, unofficial]. If the decoder is large, the hypernetwork can become very large, though the decoder itself can be smaller than in a shared-weight model [S2, unofficial].
*   **Strengths:** Allows for a more compact primary network representation; generates truly instance-specific networks rather than modulating a shared one; theoretically capable of higher fidelity for diverse datasets [S2, unofficial].
*   **Limitations:** Higher computational cost during inference due to weight generation; requires careful tuning of hypernetwork capacity [S2, unofficial].
*   **When to use:** When instances are highly diverse and a single shared decoder cannot capture the variance efficiently, or when the goal is to minimize the complexity of the primary neural field [S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
HyperNetworks were introduced by Ha et al. [2016] as a method for generating weights for other neural networks [S2, unofficial]. In the context of neural fields, they were applied in MetaSDF (Meta-learning Signed Distance Functions) to condition the neural field on input data [S1, unofficial]. The approach was shown to outperform conditional neural processes and concatenation-based conditioning in 2D SDF experiments [S1, unofficial]. The concept has since been explored in various neural rendering and representation learning contexts as a way to decouple instance-specific features from the base function [S2, unofficial].

## Sources
[S1] MetaSDF: Meta-learning Signed Distance Functions, https://doi.org/10.48550/arxiv.2006.09662, fetched 2026-10-26 (unofficial)
[S2] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
[S3] CoNeRF: Controllable Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01807, fetched 2026-10-26
[S4] A hierarchical approach to deep learning and its application to tomographic reconstruction, https://doi.org/10.1117/12.2534615, fetched 2026-10-27

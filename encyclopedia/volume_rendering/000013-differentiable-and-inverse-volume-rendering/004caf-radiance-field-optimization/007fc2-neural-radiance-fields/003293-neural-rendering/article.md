# Neural Rendering
## Overview
Neural rendering is a technique that learns the rendering process from data rather than relying on handcrafted analytical differentiation of physical light transport equations [S1, unofficial]. It jointly trains a scene generation network, which outputs a neural scene representation, and a rendering network, minimizing image reconstruction error to synthesize novel images [S1, unofficial]. Unlike classical rendering which requires high-quality manual scene models, or pure deep generative networks which lack fine-grained control, neural rendering incorporates ideas from classical graphics (input features, scene representations, and network architectures) to make learning easier and output more controllable [S2, unofficial]. It is primarily used for subproblems such as novel view synthesis, relighting, and animating faces or bodies under novel expressions and poses [S2, unofficial].

## How it works
**Inputs:** Input images corresponding to specific scene conditions (e.g., viewpoint, lighting, layout, semantic masks) and optional control signals [S2, unofficial].
**Outputs:** Synthesized novel images under new scene properties [S2, unofficial].

**Data Structures:**
1. **Neural Scene Representation:** A learnable structure encoding the scene, which can be explicit (e.g., coarse meshes with neural textures) or implicit (e.g., neural fields) [S1, unofficial][S2, unofficial][S3, unofficial].
2. **Rendering Network:** A neural network (e.g., pixel-wise MLP, image-to-image translation network) that interprets the scene representation to produce pixel colors [S1, unofficial][S3, unofficial].

**Numbered Steps:**
1. Construct a neural scene representation from input images corresponding to known scene conditions [S2, unofficial].
2. Jointly train the scene generation network and the rendering network by minimizing the image reconstruction error between rendered outputs and target images [S1, unofficial].
3. Render the learned representation under novel scene properties (e.g., new viewpoints or lighting) to synthesize novel images [S2, unofficial].

**Formulas:**
The optimization minimizes the image reconstruction error between rendered outputs and target images [S1, unofficial]. The forward rendering operator is defined in [Neural Radiance Fields](4972-neural-radiance-fields.md) [G].

**Parameters:**
* **Control Signal:** Scene parameters (viewpoint, lighting, etc.) provided to the network via direct input to layers, tiling across input image pixels, concatenation to inner layer activations, or via guide/conditioning images [S2, unofficial].

**Edge Cases and Pitfalls:**
* Generalization to scenes differing from training data is limited [S1, unofficial].
* Scaling to scenes composed of multiple objects is difficult [S1, unofficial].
* The ability to be modified by humans is limited [S1, unofficial].
* Complex, non-local, 3D interactions between scene properties may not be adequately handled by the chosen representation [S2, unofficial].

## Subtopics

### Deferred Neural Rendering
A technique using a coarse mesh to rasterize textures that contain learnable view-dependent features (neural textures), which are then interpreted by a neural network in image space [S3, unofficial]. The neural network can be a pixel-wise MLP, where the neural texture represents surface radiance [S3, unofficial]. This approach integrates the concept of textures into the standard graphics pipeline, allowing for learnable view-dependent features rather than static textures [S3, unofficial].

### [Rendering-Invariant State Predictor (RISP)](15076-rendering-invariant-state-predictor-risp.md)
RISP is a neural network $N_\theta$ that acts as an inverse renderer, mapping an input image $I$ to a predicted state $\hat{s}$ that is invariant to rendering parameters $\psi$. It solves the problem of optimizing physical system parameters from video by replacing sensitive image-space losses with robust state-space losses, allowing gradient-based optimization to succeed even when source and target rendering domains differ vastly. Unlike direct image-space optimization which traps gradient descent in local minima under domain shift, RISP enables optimization in a rendering-invariant state space. Choose it when optimizing physical system parameters from video under significant domain shifts between source and target rendering conditions. [Rendering-Invariant State Predictor (RISP)](15076-rendering-invariant-state-predictor-risp.md)

### [Equivariant Neural Rendering](15993-equivariant-neural-rendering.md)
Equivariant Neural Rendering is a framework for learning neural scene representations directly from 2D images without requiring 3D ground truth or camera pose supervision at inference time. It solves the problem of novel view synthesis by enforcing that the learned implicit scene representation transforms like a real 3D scene, specifically satisfying the equivariance relation $T_X g(z) = g(T_Z z)$. Unlike sibling methods such as Rendering-Invariant State Predictor (RISP) which may rely on different invariance assumptions, this method explicitly models 3D rotation equivariance using deep voxel grids, allowing the model to generalize across camera transformations without absolute pose alignment. Choose it when novel view synthesis is required without absolute pose alignment or 3D ground truth supervision. [Equivariant Neural Rendering](15993-equivariant-neural-rendering.md)

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Measured Performance:** Not given in the sources.
**Scaling:** Not given in the sources.
**Strengths:**
* Can produce novel images that are indistinguishable from real-world ones by learning from real-world data, overcoming inaccuracies in handcrafted physical models [S1, unofficial].
* Enables controllable, high-quality synthesis of novel images from input images/videos [S2, unofficial].
* Incorporates classical graphics ideas to make the learning task easier and the output more controllable compared to pure generative networks [S2, unofficial].

**Limitations:**
* Generalization to scenes differing from training data is limited [S1, unofficial].
* Scaling to scenes composed of multiple objects is limited [S1, unofficial].
* The ability to be modified by humans is limited [S1, unofficial].

**When to use:**
* When controllable, high-quality synthesis of novel images from input images or videos is required [S2, unofficial].
* When fine-grained control over scene appearance (via control signals) is needed, which pure generative models lack [S2, unofficial].
* For applications like novel view synthesis, relighting, and facial/body reenactment [S1, unofficial][S2, unofficial].

**When not to use:**
* When the target scene differs significantly from the training distribution [S1, unofficial].
* When complex, non-local, 3D interactions between scene properties are not adequately handled by the chosen representation [S2, unofficial].

## Background
Neural rendering emerged as a response to the limitations of both classical rendering (which requires manual scene modeling) and deep generative networks (which lack fine-grained control) [S2, unofficial]. Eslami et al. proposed learning the rendering process from data instead of handcrafting differentiation, an approach commonly known as neural rendering [S1, unofficial]. Recent advances have made it capable of generating high-quality images for applications such as novel view synthesis, semantic photo manipulation, facial and body reenactment, relighting, free-viewpoint video, and the creation of photo-realistic avatars [S1, unofficial]. A promising direction for improvement involves adding inductive biases for 3D scenes and rendering into neural networks [S1, unofficial].

## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S2] State of the Art on Neural Rendering., https://arxiv.org/abs/2004.03805, fetched 2026-10-27 (unofficial)
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)

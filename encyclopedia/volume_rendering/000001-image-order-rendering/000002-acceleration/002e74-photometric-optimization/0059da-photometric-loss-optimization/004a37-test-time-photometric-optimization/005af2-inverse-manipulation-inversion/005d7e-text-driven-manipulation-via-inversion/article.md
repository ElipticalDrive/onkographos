# Text-driven Manipulation via Inversion

Also called: CLIP-Driven Inverse Manipulation, Vanilla Inversion

## Overview
Text-driven Manipulation via Inversion is a method to find an optimal latent code $w$ for a trained scene generator $G$ such that the rendered image maximizes the cosine similarity with a target text embedding in CLIP space [S1]. It solves the problem of text-guided 3D manipulation by directly optimizing the latent representation to match visual attributes described by natural language [S1]. Unlike methods that interpolate between existing latent codes, this approach searches for a new optimal code via gradient descent [S1]. However, it is limited by the "linked local attribute problem," where independent control of facial features is difficult because the latent space $W$ cannot represent all combinations of local deformations [S1].

## How it works
**Inputs:**
- A trained scene generator $G$ (e.g., a NeRF or GAN prior) [S1].
- A target text prompt $p$ [S1].
- A set of valid camera poses $[R|t]$ [S1].
- A pretrained CLIP model for feature extraction [S1].

**Outputs:**
- An optimal latent code $w^*$ [S1].

**Data Structures:**
- Latent code $w$: A vector in the latent space $W$ [S1].
- Rendered image $I^{G,w}_{[R|t]}$: The image rendered by $G$ using code $w$ and camera pose $[R|t]$ [S1].
- Text embedding: The feature vector extracted from $p$ by the CLIP text encoder [S1].

**Steps:**
1. Initialize a latent code $w$ (e.g., randomly or from a prior) [G].
2. Render the image $I^{G,w}_{[R|t]}$ using the generator $G$, the current latent code $w$, and the camera pose $[R|t]$ [S1].
3. Extract the visual feature vector from the rendered image $I^{G,w}_{[R|t]}$ using the CLIP image encoder [S1].
4. Extract the text feature vector from the target prompt $p$ using the CLIP text encoder [S1].
5. Compute the cosine similarity $D_{CLIP}$ between the image feature and the text feature [S1].
6. Compute the loss $L_{CLIP} = 1 - D_{CLIP}(I^{G,w}_{[R|t]}, p)$ [S1].
7. Update $w$ using gradient descent to minimize $L_{CLIP}$ [S1].
8. Repeat steps 2-7 until convergence or a maximum number of iterations is reached [S1].

**Formula:**
The optimization goal is defined as:
$$ w^* = \arg \max_w D_{CLIP}(I^{G,w}_{[R|t]}, p) $$
where $D_{CLIP}$ measures the cosine similarity between the rendered image and the target text [S1].

The loss function used for gradient-based optimization is:
$$ L_{CLIP} = 1 - D_{CLIP}(I^{G,w}_{[R|t]}, p) $$
where $I^{G,w}_{[R|t]}$ is the rendered image and $p$ is the target text [S1].

**Parameters:**
- Camera poses $[R|t]$: A set of valid poses for rendering [S1].
- Learning rate: Not given in the sources.
- Number of iterations: Not given in the sources.

**Pitfalls:**
- **Linked local attribute problem:** The method suffers from the limitation that interpolations between learned latent codes cause facial attributes in different locations to change simultaneously [S1]. This prevents independent control of local features (e.g., opening eyes while keeping the mouth closed) because the latent space $W$ cannot represent all possible combinations of locally observed deformations [S1].
- **Sub-optimality:** The vanilla inversion approach is sub-optimal compared to more advanced methods that address the linked attribute problem [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def text_driven_manipulation_via_inversion(G, p, camera_poses, clip_model, w_init, lr, num_iters):
    """
    G: Trained scene generator
    p: Target text prompt
    camera_poses: List of camera poses [R|t]
    clip_model: Pretrained CLIP model
    w_init: Initial latent code
    lr: Learning rate
    num_iters: Number of optimization iterations
    """
    w = w_init.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([w], lr=lr)
    
    # Precompute text embedding
    text_features = clip_model.encode_text(p)
    
    for i in range(num_iters):
        optimizer.zero_grad()
        
        # Render image using current latent code and camera pose
        # Note: In practice, this might involve rendering from multiple poses
        # or a single representative pose. The source specifies "a set of valid camera poses".
        # For simplicity, we assume rendering from one pose or averaging.
        # Here we assume a single pose for the core loop, or batched rendering.
        # The source formula uses I^{G,w}_{[R|t]}, implying a specific pose or set.
        # We will assume rendering from the first pose in the set for the loss calculation
        # or that the loss is computed over the set. The source does not specify aggregation.
        # We assume a single representative rendering for the loss.
        rendered_image = G(w, camera_poses[0])
        
        # Extract image features
        image_features = clip_model.encode_image(rendered_image)
        
        # Compute cosine similarity
        similarity = cosine_similarity(image_features, text_features)
        
        # Compute loss
        loss = 1.0 - similarity
        
        # Backpropagate and update
        loss.backward()
        optimizer.step()
        
    return w.detach()

def cosine_similarity(a, b):
    return torch.dot(a, b) / (torch.norm(a) * torch.norm(b))
```

## Subtopics

### [Face Reconstruction via Latent Code Optimization](18247-face-reconstruction-via-latent-code-optimization.md)
This method solves an optimization problem to find a latent code that produces a good starting point for face geometry reconstruction, given $K$ views of a target identity. It recovers the latent code by minimizing photometric and perceptual losses on image patches rendered by a frozen prior volumetric model.

## Operating characteristics
- **Strengths:** Directly maps text descriptions to 3D latent codes, allowing for text-driven manipulation of 3D scenes [S1].
- **Limitations:** Suffers from the "linked local attribute problem," making independent control of local facial attributes difficult [S1]. The method is sub-optimal compared to approaches that explicitly decouple local attributes [S1].
- **Complexity:** The complexity depends on the generator $G$ and the number of optimization iterations. The source does not provide specific time or memory complexity metrics [S1].
- **When to use:** When a simple text-driven manipulation is required and independent local control is not critical [S1].
- **When not to use:** When precise, independent control of local facial attributes is required [S1].

## Background
- **Origin:** The method is described in "FaceCLIPNeRF: Text-driven 3D Face Manipulation using Deformable Neural Radiance Fields" [S1].
- **History:** It is presented as a baseline or "vanilla" approach to text-driven manipulation, which the authors then improve upon to address the linked local attribute problem [S1].
- **Usage:** Used in the context of 3D face manipulation using NeRFs [S1].

## Sources
[S1] FaceCLIPNeRF: Text-driven 3D Face Manipulation using Deformable Neural Radiance Fields, https://doi.org/10.1109/ICCV51070.2023.00321, fetched 2026-10-29

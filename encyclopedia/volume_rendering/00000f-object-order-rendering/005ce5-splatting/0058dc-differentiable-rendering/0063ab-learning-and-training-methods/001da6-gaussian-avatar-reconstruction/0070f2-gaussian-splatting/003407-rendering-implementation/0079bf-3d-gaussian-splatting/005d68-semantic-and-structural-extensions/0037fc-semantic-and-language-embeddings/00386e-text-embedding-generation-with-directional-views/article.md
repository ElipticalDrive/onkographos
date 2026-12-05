# Text Embedding Generation with Directional Views


## Overview
This method generates semantic text embeddings for 3D Gaussian Splatting by encoding language prompts into latent vectors using a frozen CLIP text encoder [S1, unofficial]. It extends standard text encoding by appending directional view descriptors (e.g., "front", "side") to the prompt, allowing the system to distinguish semantic content based on the camera's viewing angle [S1, unofficial][S2, S3]. Unlike sibling methods that rely on static global embeddings or complex vision-language fusion, this approach explicitly conditions the text representation on the viewpoint, enabling view-specific semantic guidance during optimization [S1, unofficial][S2, S3].

## How it works
**Inputs:**
*   A base text prompt string (e.g., "a panda").
*   A set of directional view descriptors (typically `['front', 'side', 'back']` or `['top-down', 'front', 'side']` for forward-facing scenes) [S1, unofficial][S2, S3].
*   A pre-trained CLIP text encoder and tokenizer [S1, unofficial].

**Outputs:**
*   A dictionary of tensors `self.embeddings`, mapping keys to embedding vectors [S1, unofficial].
*   Keys include `'pos'` (positive base prompt), `'neg'` (negative base prompt), and directional keys (e.g., `'front'`, `'side'`, `'back'`) [S1, unofficial].
*   Each tensor has the shape `[1, 77, 768]` (batch size 1, sequence length 77, embedding dimension 768) [S1, unofficial].

**Data Structures:**
*   `self.embeddings`: A Python dictionary where values are PyTorch tensors of shape `[1, 77, 768]` [S1, unofficial].

**Steps:**
1.  **Tokenization:** Tokenize the base prompt using the CLIP tokenizer with padding to the maximum model length.
    $$ \text{inputs} = \text{tokenizer}(\text{prompt}, \text{padding}=\text{"max\_length"}, \text{max\_length}=\text{tokenizer.model\_max\_length}, \text{return\_tensors}=\text{"pt"}) $$
    [S1, unofficial]
2.  **Base Encoding:** Pass the token IDs through the frozen CLIP text encoder to obtain the base embedding.
    $$ \text{embeddings} = \text{text\_encoder}(\text{inputs.input\_ids.to(device)})[0] $$
    [S1, unofficial]
3.  **Directional Augmentation:** For each directional view descriptor $d$ in the set of views:
    a. Construct the augmented prompt: $P_d = \text{prompt} + \text{", "} + d + \text{" view"}$ [S1, unofficial][S2, S3].
    b. Tokenize $P_d$ using the same parameters as Step 1.
    c. Encode $P_d$ using the frozen text encoder.
    d. Store the result in `self.embeddings[d]` [S1, unofficial].
4.  **Negative Prompt:** Repeat Steps 1-3 for the negative prompt (if applicable) and store in `self.embeddings['neg']` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_directional_embeddings(self, prompt, device, tokenizer, text_encoder):
    """
    Generates text embeddings for a base prompt and its directional variants.
    
    Args:
        prompt (str): The base text prompt (e.g., "a panda").
        device (torch.device): The device to run the encoder on.
        tokenizer: The CLIP tokenizer.
        text_encoder: The frozen CLIP text encoder.
        
    Returns:
        dict: Dictionary mapping keys ('pos', 'neg', 'front', 'side', 'back') 
              to tensors of shape [1, 77, 768].
    """
    embeddings = {}
    
    # Define directional views
    # For forward-facing scenes (e.g., LLFF), use ['front', 'side', 'back']
    # For 360-degree scenes, use ['top-down', 'front', 'side', 'back']
    directions = ['front', 'side', 'back'] 
    
    # Helper function to encode a specific prompt string
    def encode_text_string(text):
        inputs = tokenizer(
            text, 
            padding="max_length", 
            max_length=tokenizer.model_max_length, 
            return_tensors="pt"
        )
        # Get the last hidden state from the encoder
        # The encoder returns a tuple; [0] is the last hidden state
        emb = text_encoder(inputs.input_ids.to(device))[0]
        return emb

    # Encode positive base prompt
    embeddings['pos'] = encode_text_string(prompt)
    
    # Encode negative base prompt (assuming a standard negative prompt or empty)
    # Note: The source code snippet implies 'neg' is stored, but does not specify 
    # the exact negative prompt string. We assume a standard empty or negative prompt.
    # [G] Standard practice uses a generic negative prompt like "ugly, blurry, low quality"
    # or an empty string if not specified. Here we assume an empty string for neutrality 
    # unless a specific negative prompt is provided by the caller.
    negative_prompt = "" 
    embeddings['neg'] = encode_text_string(negative_prompt)
    
    # Encode directional variants
    for direction in directions:
        # Append view descriptor to prompt
        # Format: "prompt, direction view"
        directional_prompt = f"{prompt}, {direction} view"
        embeddings[direction] = encode_text_string(directional_prompt)
        
    return embeddings
```

**Parameters:**
*   `max_length`: 77 (CLIP text encoder sequence length) [S1, unofficial].
*   `embedding_dim`: 768 (CLIP text encoder output dimension) [S1, unofficial].
*   `directions`: `['front', 'side', 'back']` for general use; `['top-down', 'front', 'side']` for forward-facing scenes like LLFF [S2].

**Edge Cases and Pitfalls:**
*   **Janus Problem:** View-specific prompting does not fully solve the "Janus problem" (where an object has multiple faces or ambiguous orientation), as the loss may still encourage matching input image appearance across all views, leading to conflicting semantic signals [S3].
*   **Resolution Limitations:** While higher rendering resolutions (e.g., >128px) might theoretically benefit from more detailed semantic priors, experiments showed no noticeable quality difference over 96px or 128px for the prior loss [S3].
*   **Prompt Syntax:** The exact string concatenation format (e.g., comma placement) must be consistent with the CLIP model's training data distribution to ensure valid embeddings [S1, unofficial][S2].

## Subtopics

### [TexGS-VolVis Representation and Optimization](11105-texgs-volvis-representation-and-optimization.md)
TexGS-VolVis is a method for representing and editing volume visualization (VolVis) scenes using textured 2D Gaussian Splatting (2DGS). It solves the problem of decoupling geometry from appearance in text-driven non-photorealistic style editing (NPSE), allowing for geometry-consistent stylization without the elliptical artifacts common in coupled representations. Unlike methods that freeze geometry to prevent distortion, TexGS-VolVis uses explicit 2D texture maps to store appearance, preserving geometric fidelity while enabling rich visual expressiveness.

### [View-Dependent Prompting](19229-view-dependent-prompting.md)
View-Dependent Prompting augments text prompts with directional suffixes based on the camera's position relative to the scene to guide diffusion-based 3D generation. It differs from sibling methods like [TexGS-VolVis Representation and Optimization](11105-texgs-volvis-representation-and-optimization.md) by explicitly conditioning the text embedding on the viewing angle rather than relying solely on volumetric or geometric consistency.

### [Multimodal Object Embedding](21344-multimodal-object-embedding.md)
Multimodal Object Embedding creates a unified semantic representation for 3D objects by fusing vision-based CLIP embeddings with optional text-based CLIP embeddings. It solves the problem of limited semantic grounding in open-vocabulary querying by capturing both visual features and high-level attribute descriptions in a single vector space. It differs from [Text Embedding Generation with Directional Views](8239-text-embedding-generation-with-directional-views.md) by fusing instance-level visual and LLM-generated attribute embeddings rather than generating directional view embeddings.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of directional views $N_v$ and the sequence length $L$. Encoding one prompt takes $O(L \cdot D)$ where $D$ is the encoder dimension. Total time is $O(N_v \cdot L \cdot D)$. Since the encoder is frozen and batch size is 1, this is negligible compared to the Gaussian rasterization and optimization steps.
*   **Memory Complexity:** $O(N_v \cdot L \cdot D)$. For standard settings ($N_v=3$, $L=77$, $D=768$), this is approximately $3 \times 77 \times 768 \times 4$ bytes $\approx 710$ KB, which is minimal.
*   **Strengths:** Simple to implement; leverages robust pre-trained CLIP embeddings; enables view-specific semantic control without retraining the vision encoder.
*   **Limitations:** Does not resolve the Janus problem [S3]; relies on the quality of the frozen CLIP encoder; directional prompts are discrete and may not capture continuous view-dependent semantic variations smoothly.
*   **When to use:** When view-specific semantic guidance is required for 3D generation or editing, and the scene has distinct front/side/back orientations.
*   **When not to use:** When continuous view-dependent semantics are needed, or when the Janus problem is a critical failure mode for the specific object.

## Background
The method originates from the integration of CLIP-based text embeddings into 3D Gaussian Splatting pipelines for semantic guidance [S1, unofficial]. It builds upon earlier work in view-dependent prompting for 3D generation, such as Blended-NeRF [S2] and RealFusion [S3], which introduced directional suffixes to text prompts to guide diffusion models. The specific implementation of storing directional embeddings in a dictionary structure for efficient access during optimization is detailed in the DreamGaussian repository [S1, unofficial].

## Sources
[S1] dreamgaussian/dreamgaussian, https://github.com/dreamgaussian/dreamgaussian, fetched 2026-10-27 (unofficial)
[S2] Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, https://arxiv.org/abs/2306.12760v2, fetched 2026-10-26
[S3] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30

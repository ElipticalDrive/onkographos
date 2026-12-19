# Single-Image Textual Inversion

Also called: auto-prompt generation

## Overview
Single-Image Textual Inversion is a technique to generate a custom prompt for a diffusion model by optimizing an embedding token $\langle e \rangle$ from a single input image prior to 3D reconstruction [S1]. It solves the severe ill-posedness of single-view reconstruction by conditioning the diffusion model on a prompt that specifically describes the input object, enabling the generation of plausible novel views [S1]. Unlike generic text-to-image approaches, this method optimizes a learnable token embedding to match the input image, which greatly alleviates artifacts such as "floaters" (disconnected geometry near the camera) that occur without image-specific prompts [S1]. It builds on [Style and Content Adaptation](19896-style-and-content-adaptation.md) and differs from [SKED](12268-sked.md) by directly optimizing a token embedding rather than using classifier-free guidance or score distillation sampling.

## How it works
**Inputs and Outputs:**
- Input: A single input image $I_0$ corresponding to an unknown camera pose $\pi_0$ [S1].
- Output: An optimized embedding vector $e$ (or token $\langle e \rangle$) that serves as a custom prompt for the diffusion model [S1].

**Data Structures:**
- The embedding $e$ is a learnable vector of the same dimension as the text encoder's token embeddings [G].
- The prompt template is a fixed string: "An image of a $\langle e \rangle$" [S1].

**Initialization:**
The embedding $e$ can be initialized in three ways [S1]:
1. **Random:** Initialize $e$ with random noise [S1].
2. **Manual:** Select a token from the vocabulary that semantically matches the object [S1].
3. **Automated:** Use CLIP to find the most similar noun token in the vocabulary (see "Automated Token Initialization" below) [S1].

**Algorithm Steps:**
1. **Prompt Configuration:** Configure the diffusion model's text prompt as "An image of a $\langle e \rangle$" [S1].
2. **Initialization:** Initialize $e$ using one of the three methods above [S1].
3. **Augmentation Setup:** Apply heavy image augmentations to the input image $I_0$ to prevent overfitting to the single view [S1].
4. **Optimization Loop:**
   - For $t = 1$ to $T_{steps}$ (typically 3000):
     a. Apply random augmentations to $I_0$ to produce $I_{aug}$ [S1].
     b. Compute the image embedding of $I_{aug}$ using the diffusion model's image encoder [G].
     c. Compute the text embedding of the prompt "An image of a $\langle e \rangle$" using the diffusion model's text encoder [G].
     d. Compute the loss $\mathcal{L}$ as the distance between the image embedding and the text embedding [G].
     e. Update $e$ using the Adam optimizer [S1].
5. **Result:** The optimized $e$ is used to condition the diffusion model during the subsequent radiance field optimization [S1].

**Parameters:**
- Optimization steps ($T_{steps}$): 3000 [S1].
- Optimizer: Adam [S1].
- Image size: 512px [S1].
- Batch size: 16 [S1].
- Learning rate: $5 \cdot 10^{-4}$ [S1].
- Weight decay: $1 \cdot 10^{-2}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from torchvision import transforms

def single_image_textual_inversion(input_image, text_encoder, steps=3000, lr=5e-4, weight_decay=1e-2):
    """
    Optimizes a token embedding <e> to match an input image using heavy augmentations.
    
    Args:
        input_image: Tensor of shape (3, H, W) normalized to [0, 1].
        text_encoder: Pre-trained diffusion model text encoder with .tokenizer, .encode_text, and .encode_image methods.
        steps: Number of optimization steps.
        lr: Learning rate for Adam optimizer.
        weight_decay: Weight decay for Adam optimizer.
        
    Returns:
        e: Optimized embedding tensor of shape (1, 768).
    """
    # Initialize embedding randomly [S1]
    e = torch.randn(1, 768, requires_grad=True)
    optimizer = torch.optim.Adam([e], lr=lr, weight_decay=weight_decay)
    
    # Define heavy image augmentations exactly as in the source [S1]
    transform = transforms.Compose([
        transforms.RandomApply([transforms.RandomRotation(degrees=10, fill=255)], p=0.75),
        transforms.RandomResizedCrop(512, scale=(0.70, 1.3)),
        transforms.RandomApply([transforms.ColorJitter(0.04, 0.04, 0.04, 0.04)], p=0.75),
        transforms.RandomGrayscale(p=0.10),
        transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 2))], p=0.10),
        transforms.RandomHorizontalFlip()
    ])
    
    for step in range(steps):
        optimizer.zero_grad()
        
        # Apply augmentations to input image [S1]
        aug_image = transform(input_image)
        
        # Compute target image embedding [G]
        target_emb = text_encoder.encode_image(aug_image)
        target_emb = F.normalize(target_emb, dim=-1)
        
        # Construct prompt and inject custom token [G]
        prompt = "An image of a <e>"
        tokens = text_encoder.tokenizer(prompt, return_tensors="pt").input_ids
        text_emb = text_encoder.encode_text(tokens)
        
        # Replace the embedding for the custom token placeholder with e [G]
        placeholder_id = text_encoder.tokenizer.convert_tokens_to_ids("<e>")
        mask = (tokens == placeholder_id)
        text_emb[mask] = e
        text_emb = F.normalize(text_emb, dim=-1)
        
        # Compute loss [G]
        loss = F.mse_loss(target_emb, text_emb)
        
        loss.backward()
        optimizer.step()
        
    return e
```

**Edge Cases and Pitfalls:**
- **Floaters:** Without image-specific prompts, disconnected parts of the scene (floaters) appear close to the camera in the majority of reconstructions [S1]. Using image-specific prompts greatly alleviates this issue [S1].
- **Janus Problem:** Reconstructions may exhibit two or more faces because the loss function tries to make the render of every view look like the input image [S1].
- **Overfitting:** Optimizing with a single image leads to severe overfitting if not for the heavy augmentations and the diffusion prior [S1].

## Subtopics

### Automated Token Initialization for Textual Inversion
This variant automates the initialization of the embedding token $\langle e \rangle$ using CLIP and WordNet [S1]. It filters the CLIP text tokenizer tokens to keep only nouns (based on the WordNet database) to reconstruct objects rather than styles [S1]. It generates caption embeddings for each noun token using the template "An image of a $\langle e \rangle$" [S1]. It computes the image embedding for the input image and selects the noun token with the highest similarity between its caption embedding and the input image embedding as the initialization for the textual inversion procedure [S1].

## Operating characteristics
- **Time Complexity:** The optimization runs for 3000 steps [S1]. Each step involves forward passes through the diffusion model's text encoder and image encoder [G].
- **Memory Complexity:** Requires memory for the diffusion model and the batch of augmented images (batch size 16) [S1].
- **Performance:** The method uses an image size of 512px and a batch size of 16 [S1].
- **Strengths:** It generates a specific prompt embedding that conditions the diffusion model to "dream up" plausible novel views of the specific input object, solving the ill-posed nature of single-view reconstruction [S1]. It greatly reduces floaters compared to generic prompts [S1].
- **Limitations:** It is not necessary in text-to-image-to-3D settings where images sampled from the 2D diffusion model are already well-aligned with their prompts [S1]. It requires careful tuning of augmentations to prevent overfitting [S1].
- **When to use:** When reconstructing a 3D model from a single input image and needing to condition a diffusion prior on the specific object content [S1].
- **When not to use:** When multiple views are available, or when using a text-to-image-to-3D pipeline where the initial image is already generated from a text prompt [S1].

## Background
Single-Image Textual Inversion is a variant of Textual Inversion [10] introduced in the RealFusion paper [S1]. It was developed to address the limitations of DreamFusion, which relies on generic text prompts and suffers from mode collapse when high guidance is applied [S1]. The method was proposed by the authors of RealFusion in 2023 [S1]. It is used in the RealFusion pipeline to substitute for missing multi-view data [S1].

## Sources
[S1] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30

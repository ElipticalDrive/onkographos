# Text-Driven Gaussian Editing

Also called: One-time IP2P Text Editing for Gaussians, TexGS-VolVis Text-Driven Editing, Text-Driven NPSE

## Overview
Text-Driven Gaussian Editing modifies the appearance of volume visualization (VolVis) scenes represented by textured Gaussian primitives using natural language text prompts, while preserving the underlying geometry and lighting [S1]. It distinguishes itself from iterative baseline methods by employing a one-time update strategy that applies image-to-image (IP2P) editing only once on a small subset of multi-view images, significantly reducing editing time [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-reconstructed textured Gaussian representation of a VolVis scene and a text prompt describing the desired style or appearance change [S1].
*   **Output:** An edited Gaussian representation where the texture attributes are updated to reflect the text prompt, while geometry remains fixed [S1].

**Data Structures:**
The method operates on textured Gaussian primitives [S1]. Each primitive stores geometry attributes (position, rotation, scale) and appearance attributes (opacity, base color, and texture attributes) [G]. The text-driven editing process specifically targets the texture attributes for appearance modification [S1].

**Steps:**
1.  **Subset Selection:** Select a small subset of multi-view images from the training set [S1].
2.  **IP2P Editing:** Apply an image-to-image (IP2P) diffusion model to the selected subset of images using the text prompt to generate edited target images [S1].
3.  **Texture Update:** Optimize only the texture attributes of the Gaussian primitives to match the edited target images from Step 2. The geometry is kept fixed to ensure geometry consistency [S1].
4.  **Rendering:** Render the edited Gaussian representation to verify the result [S1].

**Parameters:**
*   Number of primitives: 108,119 for 512×512 resolution [S1].
*   Editing Time: 1.6 minutes for 512×512 resolution [S1].
*   Rendering Resolution: 512×512 [S1].

**Edge Cases and Pitfalls:**
*   **Elliptical Artifacts:** IP2P editing results are not always geometry-consistent with scene content [S1]. While methods like DGE update their model on a small subset of multi-view images and amplify these inaccuracies into visible elliptical artifacts, TexGS-VolVis avoids this by keeping the geometry of the Gaussian primitives fixed while updating only the texture attribute [S1].
*   **Geometry Consistency:** Unlike methods that update geometry or require iterative multi-view consistency updates, this method relies on fixed geometry, which prevents geometric distortion but may limit expressiveness if the texture attribute alone cannot capture complex styles [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def text_driven_gaussian_editing(gaussians, text_prompt, multi_view_images, subset_indices):
    selected_images = [multi_view_images[i] for i in subset_indices]
    edited_images = apply_ip2p_diffusion(selected_images, text_prompt)
    for primitive in gaussians:
        primitive.texture = optimize_texture_attribute(primitive, edited_images, selected_images)
    return gaussians

def apply_ip2p_diffusion(images, prompt):
    edited = []
    for img in images:
        latent = encode_to_latent(img)
        latent = denoise_with_text(latent, prompt)
        edited.append(decode_from_latent(latent))
    return edited

def encode_to_latent(image):
    return image * 0.18215

def denoise_with_text(latent, prompt):
    text_emb = clip_encode(prompt)
    for t in reversed(range(1000)):
        noise_pred = predict_noise(latent, t, text_emb)
        latent = step_denoise(latent, noise_pred, t)
    return latent

def decode_from_latent(latent):
    return latent / 0.18215

def clip_encode(text):
    return tokenize_and_embed(text)

def optimize_texture_attribute(primitive, edited_images, original_images):
    lr = 0.01
    for step in range(100):
        rendered = render_primitive(primitive, original_images)
        loss = sum((r - e)**2 for r, e in zip(rendered, edited_images))
        gradient = compute_gradient(loss, primitive.texture)
        primitive.texture -= lr * gradient
    return primitive.texture

def render_primitive(primitive, images):
    rendered_views = []
    for view in images:
        coverage = compute_splat_coverage(primitive, view.camera)
        color = primitive.base_color * primitive.texture * coverage
        rendered_views.append(color)
    return rendered_views

def compute_splat_coverage(primitive, camera):
    return gaussian_2d_projection(primitive, camera)

def compute_gradient(loss, texture):
    return autograd_backward(loss, texture)

def tokenize_and_embed(text):
    return [embedding_lookup(token) for token in text.split()]

def gaussian_2d_projection(primitive, camera):
    return compute_2d_gaussian_mask(primitive.position, primitive.rotation, primitive.scale, camera)

def autograd_backward(loss, texture):
    return compute_gradient_of(loss, texture)

def predict_noise(latent, t, text_emb):
    return unet_predict(latent, t, text_emb)

def step_denoise(latent, noise_pred, t):
    return latent - noise_pred * scheduler_step(t)
```

## Subtopics

### [Text-Driven Non-Photorealistic Scene Editing](11108-text-driven-non-photorealistic-scene-editing.md)
Stylizes VolVis scenes using text instructions while keeping geometry fixed and updating only texture attributes. It sets itself apart from siblings like Image-Driven NPSE by embedding texture maps within Gaussian primitives to express complex style patterns, and distinguishes itself from iterative methods by using a one-time update strategy to avoid blurriness in semi-transparent scenes. Choose this when geometry consistency and detailed style patterns are required without iterative multi-view updates.

## Operating characteristics
**Time and Memory Complexity:**
*   **Editing Time:** TexGS-VolVis takes 1.6 minutes for 512×512 resolution, compared to 7.2 minutes for DGE, 38.3 minutes for IG2G, and 44.69 minutes for IN2N [S1].
*   **Rendering Time:** Mean/Max rendering time for TexGS-VolVis is 7.21/9.93 ms at 512×512 resolution [S1].
*   **Model Size:** TexGS-VolVis uses 221 MB for 108,119 primitives, which is larger than DGE (87 MB) and IG2G (57 MB) but smaller than IN2N (1,150 MB) [S1].

**Scaling:**
*   The method achieves significantly faster editing time than iterative methods by applying IP2P editing only once on a small subset of multi-view images, while rendering time scales with the number of primitives and resolution [S1].

**Strengths and Limitations:**
*   **Strengths:** High CLIP directional similarity (0.174) compared to IN2N (0.043), IG2G (0.134), and DGE (0.133) [S1]. Produces detailed and accurate 3D edits that align closely with text prompts [S1]. Geometry-consistent editing [S1].
*   **Limitations:** May exhibit elliptical artifacts if IP2P results are not geometry-consistent [S1]. Less expressive than methods that update geometry, potentially resulting in low-frequency appearances if the texture attribute cannot capture complex styles [S1].

**When to Use:**
*   Use when fast editing is required and geometry consistency is critical. Suitable for VolVis scenes where detailed style patterns are needed without iterative multi-view updates [S1].

## Background
Text-Driven Gaussian Editing is part of the TexGS-VolVis framework, which focuses on expressive scene editing for volume visualization using textured Gaussian splatting [S1]. It was introduced to address the limitations of iterative editing methods, which are slow [S1]. The method leverages the one-time update strategy to achieve faster editing times while maintaining high-quality results [S1].

## Sources
[S1] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30

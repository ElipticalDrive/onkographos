# SKED

Also called: Sketch-guided NeRF Editing

## Overview
SKED edits a NeRF scene using multi-view 2D sketches and a text prompt [S1, S2]. It is distinguished by its explicit use of multi-view sketches as spatial priors to confine edits, contrasting with text-only guidance or single-view mask methods like [Single-Image Textual Inversion](19221-single-image-textual-inversion.md) [S1, S2].

## How it works
**Inputs and outputs:**
*   **Input:** A pre-existing NeRF scene, a set of 2D sketches corresponding to specific camera views, and a text prompt describing the desired edit [S1, S2].
*   **Output:** An edited NeRF model where sketched regions reflect the text prompt and the rest of the scene remains unchanged [S1, S2].

**Data structures:**
*   **NeRF:** Pre-existing radiance field representation [S1, S2].
*   **Sketch masks:** Binary masks $M_v$ for each view $v$, indicating the target edit region [S1, S2].

**Numbered steps:**
1. Render images from the current NeRF state for each view containing a sketch [S1, S2].
2. Compute the Score Distillation Sampling (SDS) loss using the rendered images and the text prompt to steer the edit [S1, S2].
3. Compute silhouette loss to enforce geometric consistency with the sketch masks for object addition [S2].
4. Compute preservation loss to penalize modifications outside the sketched regions and maintain fidelity to the original scene [S1, S2].
5. Backpropagate the combined loss to update the NeRF parameters [S1, S2].
*Note: The exact procedural steps and implementation details are not provided in the sources [S1, S2].*

**Formulas:**
The sources do not provide explicit mathematical formulations [S1, S2]. The optimization combines three components:
1. **SDS Loss:** Score Distillation Sampling loss [50, 89] steers the rendered image toward the text prompt [S1, S2].
2. **Silhouette Loss:** Enforces geometric consistency with the sketch masks to facilitate adding new objects within the sketched region [S2].
3. **Preservation Loss:** Penalizes changes outside the sketched regions to maintain fidelity to the original scene [S1, S2].

**Parameters:**
*   Weights for silhouette and preservation losses: Not given in the sources [S1, S2].
*   Learning rate: Not given in the sources [S1, S2].

**Edge cases and pitfalls:**
*   **Sketch Accuracy:** The method relies on accurate multi-view sketches to guide the edit [S1, S2].
*   **Scene Blur:** Without sufficient preservation loss, the method may introduce blur or unintended texture and color changes to the entire scene [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1, S2].
*   **Measured Performance:** Not given in the sources [S1, S2].
*   **Strengths:** Effective for localized object insertion and replacement tasks on synthetic objects, such as adding hats, flowers, or glasses [S1].
*   **Limitations:** Primarily demonstrated on synthetic objects; real-world scenes may suffer from blur or unintended texture/color changes if preservation is not strictly enforced [S1].
*   **When to use:** When precise spatial control over the edit region is required via multi-view sketches, and the target is a synthetic object [S1].
*   **When not:** Not given in the sources.

## Background
SKED was introduced as a 3D editing method guided by sketches and text prompts [S1, S2]. It builds on the SDS loss framework [50, 89] and extends it with sketch-based spatial priors [S1, S2]. The method is used primarily for zero-shot object generation and blending in existing NeRF scenes, demonstrating applicability on object insertion and replacement tasks [S1].

## Sources
[S1] Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, https://arxiv.org/abs/2306.12760v2, fetched 2026-10-26
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28

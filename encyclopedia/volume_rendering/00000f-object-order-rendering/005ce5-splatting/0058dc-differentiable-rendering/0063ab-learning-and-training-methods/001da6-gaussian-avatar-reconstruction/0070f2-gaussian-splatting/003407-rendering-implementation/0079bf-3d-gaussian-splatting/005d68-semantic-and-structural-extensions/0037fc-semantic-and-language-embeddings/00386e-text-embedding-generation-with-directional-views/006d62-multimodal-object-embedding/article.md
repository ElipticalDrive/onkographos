# Multimodal Object Embedding

Also called: LLM-Enhanced Fusion, Multi-modal embedding fusion

## Overview
Multimodal Object Embedding creates a unified semantic representation for 3D objects by fusing vision-based CLIP embeddings with optional text-based CLIP embeddings [S1][S2, unofficial]. It solves the problem of limited semantic grounding in open-vocabulary querying by capturing both visual features and high-level attribute descriptions in a single vector space [S1]. It differs from [Text Embedding Generation with Directional Views](8239-text-embedding-generation-with-directional-views.md) by fusing instance-level visual and LLM-generated attribute embeddings rather than generating directional view embeddings [S1][S2, unofficial].

## How it works
**Inputs:**
1. A set of isolated image crops (frames) of a 3D object instance [S1][S2, unofficial].
2. Optional textual labels or descriptions associated with the object [S1].
3. A Large Language Model (LLM) for generating attribute descriptions [S2, unofficial].
4. A frozen CLIP text encoder [S1][S2, unofficial].
5. A fusion weight parameter $\lambda \in [0, 1]$ [S2, unofficial].

**Outputs:**
* A final multimodal object embedding $E_{object}$ (or $e_j^{fused}$) [S1][S2, unofficial].

**Data Structures:**
* $E_{frame_j}$: CLIP embedding of the $j$-th selected frame [S1].
* $E_{vision}$: Vision-based embedding vector [S1].
* $E_{text}$: Text-based embedding vector [S1].
* $e_j$: Vision embedding for instance $j$ [S2, unofficial].
* $e_j^{txt}$: CLIP-encoded description for instance $j$ [S2, unofficial].

**Steps:**
1. **Compute Vision Embedding ($E_{vision}$):**
   * If using the method from [S1]: Average the CLIP embeddings of $k$ selected frames.
     $$ E_{vision} = \frac{1}{k} \sum_{j=1}^{k} E_{frame_j} $$
     where $E_{frame_j}$ is the CLIP embedding of the $j$-th selected frame [S1].
   * If using the method from [S2, unofficial]: Use the instance-specific vision embedding $e_j$ derived from the same isolated crops [S2, unofficial].
2. **Generate and Encode Text Embedding ($E_{text}$):**
   * **If textual labels/descriptions are available (from [S1]):**
     * Use the provided textual description directly.
     * Encode it using the CLIP text encoder to obtain $E_{text}$ [S1].
   * **If textual labels are not available but LLM enhancement is used (from [S2, unofficial]):**
     1. Pass the isolated crops to an LLM with a fixed prompt [S2, unofficial].
     2. Obtain the attribute-rich text description $d_j$ [S2, unofficial].
     3. Encode $d_j$ using the CLIP text encoder to obtain $e_j^{txt}$ [S2, unofficial].
     4. Set $E_{text} = e_j^{txt}$ [S2, unofficial].
3. **Fuse Embeddings:**
   * **Case A: No textual information available:**
     $$ E_{object} = E_{vision} $$
     [S1]
   * **Case B: Textual information available (Simple Average from [S1]):**
     $$ E_{object} = \frac{E_{vision} + E_{text}}{2} $$
     [S1]
   * **Case C: LLM-Enhanced Fusion (Weighted from [S2, unofficial]):**
     $$ e_j^{fused} = \lambda e_j + (1 - \lambda) e_j^{txt} $$
     where $\lambda \in [0, 1]$ is a hyperparameter [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multimodal_embedding(crops, textual_labels=None, llm=None, clip_text_encoder=None, lambda_weight=0.5, use_weighted_fusion=False):
    """
    Computes the multimodal object embedding.
    Args:
        crops: List of image crops (tensors) of the object.
        textual_labels: Optional text string describing the object.
        llm: Optional LLM instance for generating descriptions.
        clip_text_encoder: Frozen CLIP text encoder with an encode method.
        lambda_weight: Fusion weight lambda in [0, 1] [S2, unofficial].
        use_weighted_fusion: If True, applies [S2, unofficial] weighted fusion; otherwise applies [S1] simple average.
    Returns:
        E_object: The final fused embedding vector.
    """
    # Step 1: Compute Vision Embedding
    # [S1] averages k frame embeddings; [S2, unofficial] uses instance embedding e_j
    # Assuming crops are processed by a standard CLIP visual encoder [G]
    vision_embeddings = [clip_visual_encode(crop) for crop in crops]
    E_vision = [sum(v) / len(vision_embeddings) for v in zip(*vision_embeddings)]

    # Step 2: Compute Text Embedding
    E_text = None
    if textual_labels is not None:
        # [S1] Use provided textual description directly
        E_text = clip_text_encoder.encode(textual_labels)
    elif llm is not None and clip_text_encoder is not None:
        # [S2, unofficial] Pass crops to LLM with fixed prompt to get description d_j
        description = llm.generate_description(crops, prompt="fixed_prompt")
        # Encode d_j into e_j^txt using CLIP text encoder
        E_text = clip_text_encoder.encode(description)

    # Step 3: Fuse Embeddings
    if E_text is None:
        # [S1] No textual information available
        E_object = E_vision
    else:
        if use_weighted_fusion:
            # [S2, unofficial] Weighted fusion: e_fused_j = lambda * e_j + (1 - lambda) * e_txt_j
            E_object = [lambda_weight * v + (1 - lambda_weight) * t for v, t in zip(E_vision, E_text)]
        else:
            # [S1] Simple average: E_object = (E_vision + E_text) / 2
            E_object = [(v + t) / 2.0 for v, t in zip(E_vision, E_text)]

    return E_object

def clip_visual_encode(crop):
    """Standard CLIP visual encoder forward pass [G]."""
    pass
```

**Parameters:**
* $\lambda$: Fusion weight. [S2, unofficial] specifies $\lambda \in [0, 1]$.
* $k$: Number of selected frames for averaging. Not given in the sources.

**Edge Cases and Pitfalls:**
* **Precision:** The cosine similarity formula inherently normalizes vectors via division by their norms, so explicit pre-normalization is not required [S1].
* **Boundary:** If no crops are available, the method cannot compute $E_{vision}$ [S1][S2, unofficial].
* **Degenerate Input:** Fallback behavior for LLM failure is not specified in the sources.

## Subtopics

### Text Embedding Generation with Directional Views
Generates directional view embeddings by appending view descriptors to prompts. Choose when view-dependent semantic cues are needed. [Text Embedding Generation with Directional Views](8239-text-embedding-generation-with-directional-views.md)

### TexGS-VolVis Representation and Optimization
Uses a volume-based representation for optimization. Choose when volumetric consistency is prioritized over splatting efficiency. [TexGS-VolVis Representation and Optimization](11105-texgs-volvis-representation-and-optimization.md)

### View-Dependent Prompting
Uses view-dependent prompts for segmentation. Choose when appearance changes significantly across views. [View-Dependent Prompting](19229-view-dependent-prompting.md)

## Operating characteristics
* **Time Complexity:** $O(k)$ for averaging $k$ frame embeddings [S1]. Retrieval is $O(|I_{stable}|)$ cosine computations per prompt [S2, unofficial]. LLM inference and CLIP encoding are per-instance [S2, unofficial].
* **Memory Complexity:** Stores one embedding vector per object instance [S1][S2, unofficial].
* **Strengths:** Enables accurate and efficient open-vocabulary querying by capturing visual and semantic cues in a single vector space [S1]. No second voting pass or re-optimization is required for LLM-enhanced fusion [S2, unofficial].
* **Limitations:** Relies on the quality of LLM-generated descriptions [S2, unofficial]. Requires isolated crops for LLM input [S2, unofficial].
* **When to use:** When open-vocabulary querying of 3D objects is required and textual attributes are beneficial [S1][S2, unofficial].
* **When not to use:** When computational resources for LLM inference are unavailable or when only visual cues are sufficient [S1].

## Background
The method originated from research into natural language interaction for volume visualization and open-vocabulary 3D segmentation [S1][S2, unofficial]. [S1] introduced the basic fusion of vision and text CLIP embeddings for NLI4VolVis. [S2, unofficial] extended this with LLM-enhanced fusion for DIGS, demonstrating gains in retrieval accuracy without re-optimization [S2, unofficial].

## Sources
[S1] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
[S2] DIGS: Distribution-Informed Gaussian Splatting for Training-Free Open-Vocabulary 3D Segmentation, https://doi.org/10.48550/arxiv.2610.16177, fetched 2026-10-26 (unofficial)

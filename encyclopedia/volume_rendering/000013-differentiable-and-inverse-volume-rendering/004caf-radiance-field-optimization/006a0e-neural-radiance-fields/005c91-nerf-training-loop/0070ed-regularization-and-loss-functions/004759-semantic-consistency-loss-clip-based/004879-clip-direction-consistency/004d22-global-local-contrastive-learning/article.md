# Global-Local Contrastive Learning

Also called: Global-Local Contrastive Loss Strategy, Glocal Contrastive Loss

## Overview
Global-Local Contrastive Learning is a regularization strategy for text-driven NeRF stylization that controls stylization strength by combining global and local contrastive terms in CLIP space [S1]. It ensures uniform stylization across the entire scene, overcoming the directional-only limitation of standard CLIP losses and the non-uniformity of global-only approaches [S1]. It builds on [CLIP Direction Consistency](12264-clip-direction-consistency.md) by adding magnitude control and local balance [S1].

## How it works
**Inputs:** Rendered image $I_{tgt}$, target text prompt $t_{tgt}$, set of negative text prompts $\mathcal{T}_{neg}$, patch size $p$ [S1].
**Outputs:** Scalar loss value $\mathcal{L}_{glocal}$ [S1].

**Data Structures:**
- CLIP embeddings for the rendered view, target text, negative texts, and image patches [S1].

**Steps:**
1. **Global Contrastive Loss ($\mathcal{L}_{gc}$):**
   - Treat the rendered view $I_{tgt}$ as the query target $v$ [S1].
   - Set the target text prompt $t_{tgt}$ as the positive sample $v^+$ [S1].
   - Sample negative text prompts from $\mathcal{T}_{neg}$ to form negative samples $v^-$ [S1].
   - Calculate $\mathcal{L}_{gc}$ using the contrastive loss formula:
     $$ \mathcal{L}_{gc} = -\log \frac{\exp(v \cdot v^+ / \tau)}{\exp(v \cdot v^+ / \tau) + \sum_{v^- \in \mathcal{T}_{neg}} \exp(v \cdot v^- / \tau)} $$
     where $\cdot$ denotes the dot product and $\tau$ is the temperature parameter [S1].
2. **Local Contrastive Loss ($\mathcal{L}_{lc}$):**
   - Inspired by PatchNCE loss [S1].
   - Extract non-overlapping patches $\{P_j\}$ from $I_{tgt}$ using patch size $p$ [S1].
   - For each patch $P_j$, compute its embedding $v_j$ [S1].
   - Use the same positive $v^+$ and negative samples $v^-$ as in the global loss [S1].
   - Compute the local loss for patch $j$ using the same formula:
     $$ \mathcal{L}_{lc}^{(j)} = -\log \frac{\exp(v_j \cdot v^+ / \tau)}{\exp(v_j \cdot v^+ / \tau) + \sum_{v^- \in \mathcal{T}_{neg}} \exp(v_j \cdot v^- / \tau)} $$
     [S1].
   - Aggregate local losses: $\mathcal{L}_{lc} = \frac{1}{|\mathcal{P}|} \sum_{j} \mathcal{L}_{lc}^{(j)}$ [S1].
3. **Combine:**
   - Sum the global and local losses to form the total regularization term [S1].

**Parameters:**
- Temperature $\tau = 0.07$ [S1].
- Patch size $p = \frac{1}{10}$ of the original input image dimensions (width and height) [S1].
- Number of negative samples $|\mathcal{T}_{neg}| \approx 200$, manually collected from external sources like Pinterest [S1].

**Edge Cases and Pitfalls:**
- **Global-only failure:** Using only $\mathcal{L}_{gc}$ leads to excessive stylization on parts with distinguishable features and insufficient stylization elsewhere, because CLIP focuses attention on local regions with distinct features rather than the entire scene [S1].
- **Local-only failure:** Using only $\mathcal{L}_{lc}$ may produce hallucinated attributes (e.g., extra eyes or ears) because local patches lack sufficient semantic context [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def global_local_contrastive_loss(rendered_view, target_text, negative_texts, patch_size, temperature=0.07):
    # Compute CLIP embeddings for query, positive, and negatives
    v = get_clip_embedding(rendered_view, type='image')  # Source does not specify encoder implementation
    v_plus = get_clip_embedding(target_text, type='text')
    v_negs = [get_clip_embedding(t, type='text') for t in negative_texts]

    # Global loss (InfoNCE formulation)
    sim_pos = dot(v, v_plus) / temperature
    sim_negs = [dot(v, vn) / temperature for vn in v_negs]
    l_gc = -log(exp(sim_pos) / (exp(sim_pos) + sum(exp(sn) for sn in sim_negs)))

    # Local loss (Patch-based)
    patches = extract_patches(rendered_view, patch_size)
    l_lc_sum = 0.0
    for patch in patches:
        v_patch = get_clip_embedding(patch, type='image')  # Source does not specify encoder implementation
        sim_pos_patch = dot(v_patch, v_plus) / temperature
        sim_negs_patch = [dot(v_patch, vn) / temperature for vn in v_negs]
        l_lc_sum += -log(exp(sim_pos_patch) / (exp(sim_pos_patch) + sum(exp(sn) for sn in sim_negs_patch)))
    l_lc = l_lc_sum / len(patches)

    return l_gc + l_lc
```

## Subtopics

### [View-invariant Contrastive Loss](17051-view-invariant-contrastive-loss.md)
Regularizes latent codes for 3D content invariance across viewpoints, building on this method by targeting latent representation stability rather than just stylization uniformity.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Ensures uniform stylization magnitude and distribution across the scene [S1].
- **Limitations:** Not given in the sources.
- **When to use:** Text-driven NeRF stylization requiring uniform style application [S1].
- **When not to use:** Not given in the sources.

## Background
Originated in "NeRF-Art: Text-Driven Neural Radiance Fields Stylization" (2023) [S1]. Developed to address limitations of directional CLIP losses in preserving stylization strength and uniformity [S1]. Inspired by PatchNCE loss [Park et al. 2020] for local attention [S1]. Uses approximately 200 negative text prompts collected from Pinterest to construct semantically irrelevant samples [S1].

## Sources
[S1] NeRF-Art: Text-Driven Neural Radiance Fields Stylization, https://doi.org/10.1109/tvcg.2023.3283400, fetched 2026-10-26

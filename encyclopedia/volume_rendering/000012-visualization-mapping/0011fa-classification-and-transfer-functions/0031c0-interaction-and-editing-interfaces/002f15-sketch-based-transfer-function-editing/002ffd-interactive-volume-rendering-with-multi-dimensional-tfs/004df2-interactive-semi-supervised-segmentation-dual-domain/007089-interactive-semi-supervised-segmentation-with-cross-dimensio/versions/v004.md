# Interactive Semi-supervised Segmentation with Cross-Dimension Guidance
Also called: SGISRF
## Overview
Interactive Semi-supervised Segmentation with Cross-Dimension Guidance (SGISRF) is an interactive segmentation method that reduces user effort by employing Cross-Dimension Guidance Propagation and Concealment-Revealed Learning schemes [S1]. It surpasses the labeling accuracy of conventional pre-trained semantic segmentation methods while requiring fewer user interactions [S1].
## How it works
**Inputs and Outputs:**
The method takes an RGB video sequence or scene data and sparse user annotations, such as brush strokes, as inputs [S1]. The system concurrently fits a model to the scene and the annotations [S1].
**Data Structures:**
Exact internal data layouts for the Cross-Dimension Guidance Propagation and Concealment-Revealed Learning modules are not given in the sources.
**Steps:**
1. The user provides annotations on the input frames [S1].
2. The system concurrently fits a model to the scene and the current annotations [S1].
3. The method applies Cross-Dimension Guidance Propagation and Concealment-Revealed Learning schemes to reduce user interactions for interactive segmentation [S1].
**Formulas:**
Not given in the sources.
**Parameters:**
Not given in the sources.
**Edge Cases and Pitfalls:**
Not given in the sources.
## Subtopics

### [NUI-VR2 Workflow](22128-nui-vr2-workflow.md)
NUI-VR2 is an end-to-end volume interaction, image segmentation, and volume rendering system designed for virtual reality environments. It addresses the dimensional limitations of traditional 2D input devices by integrating natural user interaction with interactive image segmentation to highlight target regions. Unlike methods relying on high-dimensional transfer function editing, NUI-VR2 transforms the original volume into a probability map via segmentation and renders it using a simple linear transfer function. It builds on [Interactive Semi-supervised Segmentation with Cross-Dimension Guidance](22095-interactive-semi-supervised-segmentation-with-cross-dimensio.md) but operates within an immersive VR space using voice and gesture inputs.

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Measured Performance:** Surpasses the labeling accuracy of conventional pre-trained semantic segmentation methods [S1].
**Scaling:** Not given in the sources.
**Strengths:** Requires fewer user interactions compared to traditional interactive segmentation methods [S1].
**Limitations:** Not given in the sources.
**When to use:** Suitable when high labeling accuracy is required with minimal user effort, surpassing conventional pre-trained semantic segmentation methods [S1].
## Background
SGISRF is referenced as citation [215] in a comprehensive review on semantically-aware Neural Radiance Fields for visual scene understanding [S1]. The method's specific origin (authors, year, and original publication venue) is not provided in the text [S1].
## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27

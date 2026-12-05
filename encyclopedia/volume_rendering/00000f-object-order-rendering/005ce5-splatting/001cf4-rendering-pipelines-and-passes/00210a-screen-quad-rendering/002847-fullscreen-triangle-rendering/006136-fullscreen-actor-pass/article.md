# Fullscreen Actor Pass

Also called: Single Fullscreen Actor Pass

## Overview
The Fullscreen Actor Pass renders a single selected 3D actor to a fullscreen quad using an internal rendering resolution when single fullscreen actor mode is enabled [S1]. It differs from the Multisampled 3-D Actors Pass by rendering only one actor instead of all enabled actors [S1].

## How it works
**Inputs and Outputs:**
- Input: A scene view configuration with single fullscreen actor mode enabled, and a specific actor selected in the scene view properties [S1].
- Output: A framebuffer containing the rendered geometry or volume of the selected actor at the internal rendering resolution [S1].

**Data Structures:**
- `MSceneViewGLWidget`: Manages the current render step state [S1].
- `MActor`: The actor instance to be rendered [S1].
- Internal Framebuffer: A render target with dimensions defined by the internal rendering resolution, not the viewport resolution [S1].
- Layouts, sizes, and bit packing: Not given in the sources. [S1]

**Steps:**
1. The rendering system sets the current render step to `RENDER_SCENE` by calling `MSceneViewGLWidget::renderStep()` [S1].
2. The scene view identifies the actor selected in the scene view properties [S1].
3. The scene view calls `MActor::renderToFullScreen()` on the selected actor [S1].
4. The actor is rendered into the internal framebuffer [S1].

**Formulas:**
- Not given in the sources. [S1]

**Parameters:**
- **Resolution:** The pass uses an internal rendering resolution instead of the viewport resolution, allowing rendering at a fixed resolution or using upscaling techniques to reach the target resolution [S1]. If upscaling is disabled, the original framebuffer is copied into a new framebuffer at the target resolution [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
RENDER_SCENE = 1  # Defined render step constant

def fullscreen_actor_pass(scene_view, selected_actor):
    # Step 1: Set render step to RENDER_SCENE
    scene_view.render_step = RENDER_SCENE
    # Step 2: Identify the selected actor (passed as argument)
    # Step 3: Render the selected actor to fullscreen
    selected_actor.render_to_fullscreen()
    # Step 4: The actor is rendered into the internal framebuffer
    # using an internal resolution, not the viewport resolution.
```

**Edge Cases and Pitfalls:**
- If single fullscreen actor mode is disabled, this pass is not executed [S1].
- The internal resolution may differ from the viewport resolution, requiring upscaling or copying [S1].

## Subtopics

### 2-D UI Actors Pass
This variant renders all actors participating in the `RENDER_UI` pass to a UI layer [S1]. It sets the render step to `RENDER_UI` and calls `MActor::renderToUiLayer()` for each actor [S1]. If single fullscreen actor mode is enabled, only the fullscreen actor is rendered during this pass [S1]. It is primarily used for rendering 2-D interface elements, such as colour bars, at the target resolution without upscaling [S1].

### Multisampled 3-D Actors Pass
This variant renders all enabled actors participating in the `RENDER_SCENE` pass when single fullscreen actor mode is disabled [S1]. It calls `MActor::render()` for each actor and uses an internal rendering resolution [S1]. It employs Order Independent Transparency for transparency rendering [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1]
- **Memory Complexity:** Not given in the sources. [S1]
- **Measured Performance:** Not given in the sources. [S1]
- **Scaling:** Not given in the sources. [S1]
- **Strengths:** Allows rendering at a fixed resolution or using upscaling techniques to reach the target resolution [S1].
- **Limitations:** Only one actor can be rendered in single fullscreen actor mode [S1]. Overlapping volumes are composited incorrectly if more than one actor is rendered in the DVR pass [S1].
- **When to use:** When a single actor requires upscaling or fixed-resolution rendering [S1].
- **When not to use:** When multiple actors need to be composited together in a single pass [S1].

## Background
The Fullscreen Actor Pass is part of the Met3D rendering pipeline [S1]. It is used in conjunction with other passes such as the Multisampled DVR pass and the Label pass to produce the final scene [S1]. The pass is designed to support internal rendering resolutions and upscaling techniques [S1].

## Sources
[S1] Rendering, https://met3d.readthedocs.io/en/latest/05_developer_manual/04_rendering/index.html, fetched 2026-10-27

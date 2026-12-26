# Scene-in-Hand Metaphor

Also called: World-in-Miniature, Eyeball-in-Hand

## Overview
The Scene-in-Hand Metaphor is a navigation technique where the three-dimensional world moves in correspondence with a six degree-of-freedom (6DoF) input device [S1, unofficial]. It is particularly useful for changing viewpoints in hierarchical scenes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 6DoF input device providing position and orientation data [S1, unofficial].
*   **Output:** A transformation applied to the scene such that the scene rotates or transforms in the same direction as the device [S1, unofficial].

**Data Structures:**
*   **Device State:** The current 6DoF pose from the input device [S1, unofficial].
*   **Scene Transform:** The current transformation matrix applied to the scene [S1, unofficial].
*   *Note:* Exact layouts, fields, sizes, and bit-packing are not given in the sources.

**Steps:**
1.  **Read Input:** Acquire the current 6DoF pose from the input device [S1, unofficial].
2.  **Map Motion:** Apply the device's rotation directly to the scene so that rotating the device clockwise rotates the scene clockwise [S1, unofficial].
3.  **Handle Large Movements:** If a button on the device is pressed, it acts as a clutch to ratchet through large movements [S1, unofficial].
4.  **Render:** Update the display with the transformed scene [G].

**Formulas:**
*   Not given in the sources.

**Parameters:**
*   **Clutch Button:** A boolean flag on the input device that, when pressed, enables ratcheting for large movements [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Hierarchy:** The metaphor is specifically noted as useful for hierarchical scenes, implying the transformation should respect the scene graph structure [S1, unofficial].

*Pseudocode:* Not given in the sources.

## Subtopics

### Bimanual Scale
A uniform scaling technique requiring both index fingers to be placed on and dragged along the display surface [S2]. Sliding fingers apart increases scale; sliding them together decreases it [S2]. Scaling is uniform along all dimensions and stops when either finger is lifted from the surface [S2]. It is chosen when precise, uniform scaling of a volumetric model is required using direct touch interaction [S2].

## Operating characteristics
*   **Strengths:** Intuitive mapping between device motion and scene motion; effective for hierarchical navigation [S1, unofficial].
*   **Limitations:** Requires 6DoF hardware [S1, unofficial].
*   **When to use:** When navigating complex, hierarchical 3D structures where direct manipulation of the scene is preferred over camera movement [S1, unofficial].
*   **Time and Memory Complexity:** Not given in the sources.

## Background
The technique was discussed in the context of volumetric display interaction, where earlier navigation methods were found confusing [S1, unofficial]. It builds on earlier work with the "chameleon" device, which provided "eyeball in hand" navigation [S1, unofficial]. Stoakley et al. extended this concept with the "World-in-Miniature" metaphor, allowing users to manipulate a hand-held miniature copy of the virtual environment [S1, unofficial].

## Sources
[S1] Interaction with volumetric displays, http://hdl.handle.net/1807/16733, fetched 2026-10-26 (unofficial)
[S2] Multi-finger gestural interaction with 3d volumetric displays, https://doi.org/10.1145/1029632.1029644, fetched 2026-10-28

# Projector with a Lenticular Mirror Sheet

Also called: Lenticular Mirror Sheet Projection, Reflective Lenticular Display

## Overview
A projection-based multiview display that uses a single projector and a reflective lenticular mirror sheet as the screen to direct reflected beams toward different viewing perspectives [S1, unofficial]. It differs from transmissive lenticular displays by relying on reflection rather than transmission, and from multiprojector systems by requiring only a single light source [S1, unofficial]. It builds on [Lenticular Sheet](22655-lenticular-sheet.md).

## How it works
**Inputs and Outputs:**
- Input: A single projector, a reflective lenticular mirror sheet, and multiview image content [S1, unofficial].
- Output: A multiview 3D display with different images for different viewing perspectives [S1, unofficial].

**Data Structures:**
- The lenticular sheet consists of a linear array of thick plano-convex cylindrical lenses (lenticules) with a reflective backing [S1, unofficial].
- The projector image is spatially partitioned into strips, where each strip corresponds to the field of view of one or more lenticules [S1, unofficial].

**Steps:**
1. **Image Preparation:** The multiview image content is split into horizontal strips, each containing pixel data for the angular range of a corresponding lenticule strip [S1, unofficial].
2. **Projection:** The projector generates a multipixel image projection on each strip of the lenticular sheet [S1, unofficial].
3. **Optical Path:** Light enters the curved surface of the cylindrical lenses, refracts, and is directed toward the reflective backing [S1, unofficial]. It reflects off the mirror layer and refracts again upon exiting the lenses [S1, unofficial].
4. **Viewpoint Separation:** The curvature of the lenticular strip directs the reflected beams toward different directions, creating distinct viewing zones [S1, unofficial].
5. **Calibration:** Careful calibration of the projection image and lenticular screen location produces the multiview 3D display [S1, unofficial].

**Formulas:**
- The sources do not provide exact formulas [S1, unofficial]. The optical mapping relies on the lens equation and Snell's Law applied to the cylindrical geometry [G].

**Parameters:**
- Typical parameters (e.g., lenticule pitch, focal length, projector throw distance) are not given in the sources [S1, unofficial].

**Pitfalls:**
- Misalignment between the projector and the lenticular sheet results in crosstalk between views or blurred images [S1, unofficial].
- The projection image must be carefully calibrated to the lenticular screen location to produce a multiview 3D display [S1, unofficial].

## Subtopics

### Multiview 3D Display Using Multiple Projectors and Lenticular Sheet
A variant using multiple projectors, each creating images for a single view, projected onto a special lenticular reflective screen [S1, unofficial]. In the vertical direction, diffuse light in all directions [S1, unofficial]. In the horizontal direction, light is focused onto the reflective diffuser screen and projected back to the projector direction [S1, unofficial]. Light passes through the vertically oriented lenticular screen twice: first, lenses focus projector pixels onto the diffuse screen; second, lenses redistribute pixels back to the same angular direction [S1, unofficial]. A transmissive screen can also be used together with a double lenticular sheet [S1, unofficial]. Compared with spatial multiplex methods, this approach preserves the resolution of projected images for each view and is scalable without increasing cost and complexity significantly due to the use of projectors [S1, unofficial]. However, the cost of having one projector per view becomes exorbitant for even a reasonable number of views, and maintaining optical calibration for many projectors is challenging [S1, unofficial]. Experimental systems have been produced with more than 100 views [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** The multiprojector variant preserves the resolution of projected images for each view without splitting resolution by the number of views [S1, unofficial].
- **Strengths:** Scalable screen size without significant cost increase compared to spatial multiplex methods; capable of producing experimental systems with more than 100 views [S1, unofficial].
- **Limitations:** Exorbitant expense for a reasonable number of views due to one projector per view; difficulty of calibration as maintaining optical alignment for many projectors is challenging [S1, unofficial].
- **When to use:** When high per-view resolution and scalable screen size are required, and the budget allows for multiple projectors [S1, unofficial].

## Background
This method was proposed by Krah at Apple [S1, unofficial]. Similar displays have since been demonstrated in various laboratories [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)

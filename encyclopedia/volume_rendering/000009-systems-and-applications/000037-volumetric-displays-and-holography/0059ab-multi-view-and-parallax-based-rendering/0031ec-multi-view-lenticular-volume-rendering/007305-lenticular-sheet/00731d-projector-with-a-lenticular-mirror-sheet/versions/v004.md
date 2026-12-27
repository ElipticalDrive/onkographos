# Projector with a Lenticular Mirror Sheet

Also called: Lenticular Mirror Sheet Projection, Reflective Lenticular Display

## Overview
A projection-based multiview display that uses a single projector and a reflective lenticular mirror sheet as the screen to direct reflected beams toward different viewing perspectives [S1, unofficial]. It differs from transmissive lenticular displays by relying on reflection rather than transmission, and from multiprojector systems by requiring only a single light source [S1, unofficial]. It builds on [Lenticular Sheet](22655-lenticular-sheet.md).

## How it works
**Inputs and Outputs:**
- Input: A single projector, a reflective lenticular mirror sheet, and multiview image content [S1, unofficial].
- Output: A multiview 3D display with different images for different viewing perspectives [S1, unofficial].

**Data Structures:**
- The lenticular sheet consists of a linear array of strips with curvature [S1, unofficial].
- The projector image is spatially partitioned to match these strips [S1, unofficial].

**Steps:**
1. **Projection:** The projector generates a multipixel image projection on each strip of the lenticular sheet [S1, unofficial].
2. **Viewpoint Separation:** Due to the curvature of the lenticular strip, the reflected beams are directed toward different directions [S1, unofficial].
3. **Calibration:** Careful calibration of the projection image and the location of the lenticular screen produces the multiview 3D display system [S1, unofficial].

**Formulas:**
- The sources do not provide exact formulas [S1, unofficial].

**Parameters:**
- Typical parameters are not given in the sources [S1, unofficial].

**Pitfalls:**
- Difficulty of calibration: the projection image and screen location must be carefully calibrated to produce the display [S1, unofficial].

## Subtopics

### Multiview 3D Display Using Multiple Projectors and Lenticular Sheet
A method using multiple projectors, each creating images for a single view, projected onto a special lenticular reflective screen [S1, unofficial]. In the vertical direction, diffuse light in all directions [S1, unofficial]. In the horizontal direction, focus light onto the reflective diffuser screen and project it back to the projector direction [S1, unofficial]. Pass light through the vertically oriented lenticular screen twice [S1, unofficial]. First pass: Lenticular lenses focus projector pixels onto the diffuse screen [S1, unofficial]. Second pass: Lenticular lenses redistribute pixels back to the same angular direction [S1, unofficial]. A transmissive screen can also be used, together with a double lenticular sheet [S1, unofficial]. Compared with spatial multiplex methods, the multiprojector approach can preserve the resolution of projected images for each view and is scalable without increasing cost and complexity significantly due to the use of projectors [S1, unofficial]. However, the cost of having one projector per view becomes exorbitant for even a reasonable number of views, and maintaining optical calibration for many projectors is challenging [S1, unofficial]. Despite these problems, experimental systems have been produced with more than 100 views [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** The multiprojector variant preserves the resolution of projected images for each view without splitting resolution by the number of views [S1, unofficial].
- **Strengths:** Screen size is scalable without significant cost increase compared to spatial multiplex methods [S1, unofficial].
- **Limitations:** Expense becomes exorbitant for a reasonable number of views due to one projector per view, and maintaining optical calibration for many projectors is challenging [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].

## Background
This method was proposed by Krah at Apple [S1, unofficial]. Similar displays have since been demonstrated in various laboratories [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)

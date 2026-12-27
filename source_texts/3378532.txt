# Bioluminescent Ocean: a procedural atlas

> **You are the disturbance.** The sea is dark, and nothing glows until you stir it.

![A painted jellyfish swimming between glowing kelp, with reef routes crossing the seafloor](docs/images/world.jpg)

**Live site:** https://bioluminescent-ocean.web.app · **Course:** Procedural World Building, final project

An explorable ocean planet that travels from the moon down to the seafloor. Terrain, tides, currents, caves, kelp, reef routes and creatures are all generated from rules, parameters and a seed. There are no 3D models, textures or recorded animations in the project.

It mirrors real bioluminescence. Dinoflagellates flash when the water around them moves, then go dark again. Procedural generation works in a similar way: small local rules add up to something large.

## Table of contents

| Page | What it contains |
|---|---|
| [1. Concept and structure](docs/01-concept.md) | The idea, the four levels of the atlas, how the systems feed each other, and where each course module appears |
| [2. The moon](docs/02-moon.md) | Four ways to build a sphere, measured; wrapping a map onto a planet; the lunar clock and the tides |
| [3. The bay](docs/03-bay.md) | Noise and heightmaps, particle erosion, and flood fill to find where the glow collects |
| [4. The water and the floor](docs/04-water-and-floor.md) | Currents as vector fields, the moonlight shader, voxel caves, kelp distribution, reef routes with A* |
| [5. The disturbance](docs/05-disturbance.md) | The one rule that makes everything glow, the procedural jellyfish, the kayak, the combined world |
| [6. Debug layers](docs/06-debug-layers.md) | What each debug view shows, and the mistakes the debug views exposed |
| [7. Learning journey](docs/07-learning-journey.md) | Where I started, what I learned, what went wrong, and where I ended up |
| [8. AI, libraries and assets](docs/08-ai-and-assets.md) | What AI generated, what was downloaded, and where the algorithms come from |

**Short on time?** Read [The bay](docs/03-bay.md) for the procedural work and [Learning journey](docs/07-learning-journey.md) for the process.

## Exploring the site

It needs a computer with a keyboard: the kayak and the jellyfish have no touch controls yet.

| Key | What it does |
|---|---|
| `Enter` / `Shift+Enter` | One level down / up: moon → bay → surface → below |
| `[` / `]` | Previous / next step |
| **`V`** | **Debug layer: shows the structure behind the picture** |
| **`O`** | **Sliders and algorithm dropdowns, with a tooltip on each** |
| `W` `A` `S` `D`, `E` `Q`, `Shift` | Paddle or swim; up and down; burst of speed (jellyfish) |
| `T` | Time-lapse: watch the moon and the tide change |
| `P` | Play the whole journey |

## Run it locally

```bash
npm install
npm run dev
```

Built with React, three.js (React Three Fiber), TypeScript and Vite, and hosted on Firebase.

## The process notes

[`vault/`](vault/00-index.md) holds the original working notes: a [journal](vault/journal) per session, [concept notes](vault/concepts) per algorithm and [design decisions](vault/decisions). They were written in Obsidian, so on GitHub their internal links and images don't display. The pages above are the finished version.

## References

The concept drew on an inspiration board of other artists' images. Those images are not in this repository or in the app. Algorithm sources are listed on the [AI, libraries and assets](docs/08-ai-and-assets.md) page.

<!-- ak-author -->
<p align="center">
  <a href="https://eng-amer-karim.vercel.app"><img src="author.png" width="88" height="88" alt="Eng. Amer Karim"></a><br>
  <a href="https://eng-amer-karim.vercel.app"><b>Eng. Amer Karim</b> — Senior 2027 · One Day or Day One</a>
</p>

---

# Procedural-Terrain

A 3D landscape generator that builds itself in the browser: no models, no textures, no images downloaded. Every mountain and valley is computed from value noise.

## What it does

- **fBm heightfield** - five octaves of interpolated value noise produce the base landscape
- **Ridged mountains** - a second pass folds the noise into sharp ridgelines for alpine terrain
- **Sea level** - everything below a threshold is flooded, giving coastlines and islands
- **Presets** - Islands, Mountains, Canyons, Plains, each with its own amplitude and frequency
- **Fly camera** - orbit, zoom and pan around the generated world
- **Live regeneration** - change the seed and the whole world is rebuilt in milliseconds

## Controls

- Drag to orbit, scroll to zoom, right-drag to pan
- Seed, octaves, amplitude and sea level sliders rebuild the terrain instantly

## Built with

JavaScript, Three.js and WebGL. The noise, the mesh generation and the shading are all written for this project.

## Author

Amer Karim

## Run it

Open index.html in a browser, or visit the GitHub Pages link.

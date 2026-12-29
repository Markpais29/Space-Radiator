# Unfinished work (delete this folder when done)

Decided so far:
- Page: Cockpit and Lab bench merged. Full-screen 3D with instruments docked around it. Built.
- Default 3D look: realistic Earth, with the satellite cut open and labelled. NOT built yet.
- "Heat vision" button that cross-fades to the temperature view, whole discs, in °C. NOT built yet.
- One pair of 10.8 m discs. Compute eases to 60% in Earth's shadow. MePh oil. Gutter spins with the disc.

Next, in order:
1. scene.js: cut-open front disc over the real Earth (draft in scene-cutaway-draft.js, look C's code is
   still in scene.js), slice fixed to the viewer while spokes and film turn behind it.
2. scene.js: setLook("real" | "heat"), setLabels(on), insets.avoid for the title. The page already
   calls these and hides its buttons until they exist.
3. Turn the default camera so no solar wing crosses the title.
4. Check orbit view, single disc and flat panels inside the docked panels, then a phone.
5. README pictures (docs/img), then GitHub Pages and a main branch, once approved.

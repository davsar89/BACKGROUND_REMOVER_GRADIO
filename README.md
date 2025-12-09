# Background Remover (Gradio)

Simple Gradio app to remove image backgrounds with tunable thresholds. Upload an image, adjust sliders, and download a transparent PNG along with a mask preview. A configurable preview background (solid color or checkerboard) helps visualize edges; the exported PNG always remains transparent.

<div style="max-width: 900px; margin: 1em 0;">
  <img src="screen.png" alt="App screenshot" style="width: 100%; height: auto; border: 1px solid #ddd; border-radius: 6px;" />
</div>

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python app.py
```
Open the local URL printed in the terminal.

## Controls
- Color distance threshold (Lab): raise to keep more, lower to remove more.
- Border sampling fraction: portion of the edge used to estimate background color.
- Edge feather: smooths mask edges.
- Mask contrast: harder vs. softer edges.
- Minimum foreground area: removes small blobs.
- Preview background: pick a color or toggle checkerboard (damier) and adjust square size.

## Outputs
- Foreground: transparent PNG with alpha.
- Mask preview: grayscale mask.
- Preview: composite over chosen background (visual aid only).

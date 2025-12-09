import cv2
import gradio as gr
import gradio_client.utils as grc_utils
import numpy as np
from PIL import Image


# Work around a Gradio 4.42.0 bug when JSON schema uses boolean additionalProperties.
if hasattr(grc_utils, "_json_schema_to_python_type"):
    _orig_json_schema_to_python_type = grc_utils._json_schema_to_python_type

    def _safe_json_schema_to_python_type(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_json_schema_to_python_type(schema, defs)

    grc_utils._json_schema_to_python_type = _safe_json_schema_to_python_type

    def _safe_json_schema_to_python(schema):
        if isinstance(schema, bool):
            return "Any"
        defs = schema.get("$defs") if isinstance(schema, dict) else None
        return _safe_json_schema_to_python_type(schema, defs)

    grc_utils.json_schema_to_python_type = _safe_json_schema_to_python


def _estimate_background(lab_image: np.ndarray, border_fraction: float) -> np.ndarray:
    """Estimate background color in Lab space by sampling the border."""
    height, width, _ = lab_image.shape
    margin = max(1, int(min(height, width) * border_fraction))

    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:margin, :] = True
    border_mask[-margin:, :] = True
    border_mask[:, :margin] = True
    border_mask[:, -margin:] = True

    border_pixels = lab_image[border_mask]
    if border_pixels.size == 0:
        return lab_image.reshape(-1, 3).mean(axis=0)
    return np.median(border_pixels, axis=0)


def _filter_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove small foreground blobs from the binary mask."""
    if min_area <= 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    keep = np.zeros_like(mask, dtype=bool)
    for label_idx in range(1, num_labels):  # skip background label 0
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_area:
            keep[labels == label_idx] = True
    return keep


def remove_background(
    image: Image.Image,
    color_threshold: float = 26,
    feather: float = 2.5,
    min_area: int = 500,
    border_fraction: float = 0.06,
    mask_contrast: float = 1.4,
    preview_bg: str = "#ffffff",
    checkerboard: bool = False,
    checker_size: int = 12,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    if image is None:
        return None, None, None

    rgb = image.convert("RGB")
    rgb_np = np.array(rgb, dtype=np.uint8)
    lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB).astype(np.float32)

    bg_color = _estimate_background(lab, border_fraction)
    distances = np.linalg.norm(lab - bg_color, axis=2)

    foreground_mask = distances > color_threshold
    foreground_mask = _filter_small_components(foreground_mask, int(min_area))

    alpha = foreground_mask.astype(np.float32) * 255.0
    if feather > 0:
        alpha = cv2.GaussianBlur(
            alpha, (0, 0), sigmaX=feather, sigmaY=feather, borderType=cv2.BORDER_REPLICATE
        )

    if mask_contrast > 0 and mask_contrast != 1:
        alpha = np.clip((alpha / 255.0) ** (1 / mask_contrast) * 255.0, 0, 255)

    alpha = alpha.astype(np.uint8)
    rgba = np.dstack([rgb_np, alpha])

    transparent = Image.fromarray(rgba, mode="RGBA")
    mask_preview = Image.fromarray(alpha, mode="L")

    def _hex_to_rgb(color_hex: str) -> tuple[int, int, int]:
        color_hex = color_hex.lstrip("#")
        if len(color_hex) == 3:
            color_hex = "".join(ch * 2 for ch in color_hex)
        return tuple(int(color_hex[i : i + 2], 16) for i in (0, 2, 4))

    def _checkerboard(h: int, w: int, size: int) -> np.ndarray:
        size = max(2, size)
        y_idx = np.arange(h) // size
        x_idx = np.arange(w) // size
        board = (y_idx[:, None] + x_idx[None, :]) % 2
        light = np.full((h, w, 3), 220, dtype=np.uint8)
        dark = np.full((h, w, 3), 180, dtype=np.uint8)
        return np.where(board[..., None] == 0, light, dark)

    if checkerboard:
        bg_rgb = _checkerboard(rgb_np.shape[0], rgb_np.shape[1], int(checker_size))
    else:
        bg_rgb = np.array(_hex_to_rgb(preview_bg), dtype=np.uint8)
        bg_rgb = np.tile(bg_rgb, (rgb_np.shape[0], rgb_np.shape[1], 1))

    alpha_norm = alpha.astype(np.float32) / 255.0
    preview_np = rgb_np * alpha_norm[..., None] + bg_rgb * (1.0 - alpha_norm[..., None])
    preview = Image.fromarray(preview_np.astype(np.uint8), mode="RGB")

    return transparent, mask_preview, preview


with gr.Blocks(title="Background Remover") as demo:
    gr.Markdown(
        """
        # Background Remover
        Upload an image and tune the thresholds to separate the subject from the background.
        The result is a PNG with a transparent background plus a mask preview.
        Preview background (color or checkerboard) is only for visualization; the saved PNG stays transparent.
        """
    )

    with gr.Row():
        input_image = gr.Image(type="pil", label="Input image")
        output_image = gr.Image(
            type="pil",
            image_mode="RGBA",
            format="png",
            label="Foreground (transparent PNG)",
        )
        output_mask = gr.Image(type="pil", image_mode="L", format="png", label="Mask preview")
        output_preview = gr.Image(type="pil", label="Preview (on chosen background)")

    with gr.Row():
        color_threshold = gr.Slider(
            minimum=5,
            maximum=80,
            value=26,
            step=1,
            label="Color distance threshold (Lab)",
            info="Higher values keep more of the image; lower values remove more background near the sampled color.",
        )
        border_fraction = gr.Slider(
            minimum=0.01,
            maximum=0.2,
            value=0.06,
            step=0.005,
            label="Border sampling fraction",
            info="Portion of the image edge used to estimate the background color.",
        )

    with gr.Row():
        feather = gr.Slider(
            minimum=0,
            maximum=12,
            value=2.5,
            step=0.5,
            label="Edge feather (px)",
            info="Softens edges of the mask for smoother cutouts.",
        )
        mask_contrast = gr.Slider(
            minimum=0.5,
            maximum=3.0,
            value=1.4,
            step=0.1,
            label="Mask contrast",
            info="Pushes mask toward solid edges (higher) or softer edges (lower).",
        )
        min_area = gr.Slider(
            minimum=0,
            maximum=20000,
            value=500,
            step=50,
            label="Minimum foreground area (px)",
            info="Filters out small specks; set to 0 to disable.",
        )

    with gr.Row():
        preview_bg = gr.ColorPicker(value="#ffffff", label="Preview background color")
        checkerboard = gr.Checkbox(
            label="Use checkerboard preview",
            value=False,
            info="Toggle to see the cutout over a damier/checkerboard background.",
        )
        checker_size = gr.Slider(
            minimum=4,
            maximum=40,
            value=12,
            step=1,
            label="Checker size (px)",
            visible=True,
        )

    process_btn = gr.Button("Remove background", variant="primary")
    process_btn.click(
        fn=remove_background,
        inputs=[
            input_image,
            color_threshold,
            feather,
            min_area,
            border_fraction,
            mask_contrast,
            preview_bg,
            checkerboard,
            checker_size,
        ],
        outputs=[output_image, output_mask, output_preview],
    )

    gr.Examples(
        examples=["all.jpeg", "cloud.jpeg", "EAS2.png"],
        inputs=input_image,
        outputs=[output_image, output_mask, output_preview],
        fn=remove_background,
        cache_examples=False,
    )

if __name__ == "__main__":
    demo.launch()

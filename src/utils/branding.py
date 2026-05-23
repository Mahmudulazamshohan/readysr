"""Logo and window icon loading for the ReadySR GUI."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

_BRANDING_MARKER = ".branding_initialized"


def get_assets_dir() -> Path:
    from paths import get_project_root
    from config import get_config

    root = get_project_root()
    return root / get_config().paths.assets_dir


def get_logo_svg_path() -> Path:
    return get_assets_dir() / "logos" / "readysr-logo.svg"


def get_icon_svg_path() -> Path:
    return get_assets_dir() / "logos" / "readysr-icon.svg"


def get_logo_png_path() -> Path:
    return get_assets_dir() / "logos" / "readysr-logo.png"


def get_icon_png_path(size: int = 256) -> Path:
    if size <= 64:
        return get_assets_dir() / "logos" / "readysr-icon-64.png"
    return get_assets_dir() / "logos" / "readysr-icon-256.png"


def get_macos_icns_path() -> Path:
    return get_assets_dir() / "icons" / "readysr.icns"


def _branding_marker_path() -> Path:
    return get_assets_dir() / _BRANDING_MARKER


def _branding_assets_complete() -> bool:
    return (
        get_logo_png_path().exists()
        and get_icon_png_path(256).exists()
        and get_icon_png_path(64).exists()
        and (_branding_marker_path().exists())
        and (sys.platform != "darwin" or get_macos_icns_path().exists())
    )


def mask_icon_round(image: Image.Image, squircle: bool = True) -> Image.Image:
    """
    Clip icon to a round shape for macOS dock/window display.

    Uses Apple-like squircle when squircle=True, else a perfect circle.
    """
    from PIL import ImageDraw

    size = min(image.size)
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.LANCZOS)

    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    inset = max(1, size // 64)
    bounds = [inset, inset, size - inset - 1, size - inset - 1]
    if squircle:
        # Continuous corner radius ~22% matches macOS app icon silhouette
        radius = int(size * 0.223)
        draw.rounded_rectangle(bounds, radius=radius, fill=255)
    else:
        draw.ellipse(bounds, fill=255)

    rounded = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rounded.paste(image.convert("RGBA"), (0, 0), mask)
    return rounded


def _rasterize_svg(svg_path: Path, png_path: Path, width: int) -> bool:
    """Rasterize SVG to PNG when cairosvg is available."""
    try:
        import cairosvg  # type: ignore[import-untyped]
    except (ImportError, OSError):
        return False
    if not svg_path.exists():
        return False
    try:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        cairosvg.svg2png(
            url=str(svg_path),
            write_to=str(png_path),
            output_width=width,
        )
        return png_path.exists()
    except Exception as exc:
        logger.debug("SVG rasterize failed for %s: %s", svg_path, exc)
        return False


def _draw_fallback_icon(size: int) -> Image.Image:
    """Simple branded icon when PNG assets are missing."""
    from PIL import ImageDraw

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    inset = size // 16
    draw.ellipse(
        [inset, inset, size - inset, size - inset],
        fill=(20, 24, 20, 255),
        outline=(8, 203, 0, 255),
        width=max(2, size // 64),
    )
    cell = size // 10
    ox, oy = size // 4, size // 3
    for row in range(2):
        for col in range(2):
            draw.rectangle(
                [ox + col * cell, oy + row * cell, ox + (col + 1) * cell - 2, oy + (row + 1) * cell - 2],
                fill=(58, 69, 64, 255),
            )
    ex, ey = size // 2 + cell, size // 4
    for row in range(2):
        for col in range(2):
            draw.rectangle(
                [ex + col * cell, ey + row * cell, ex + (col + 1) * cell - 2, ey + (row + 1) * cell - 2],
                fill=(8, 203, 0, 255),
            )
    return mask_icon_round(img)


def _draw_fallback_logo(width: int, height: int) -> Image.Image:
    """Horizontal logo fallback with app name."""
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    icon = _draw_fallback_icon(height - 8)
    img.paste(icon, (0, 4), icon)
    text_x = height + 4
    try:
        font = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", max(14, height // 2))
    except OSError:
        font = ImageFont.load_default()
    draw.text((text_x, height // 4), "Ready", fill=(232, 236, 232, 255), font=font)
    bbox = draw.textbbox((0, 0), "Ready", font=font)
    sr_x = text_x + (bbox[2] - bbox[0])
    draw.text((sr_x, height // 4), "SR", fill=(8, 203, 0, 255), font=font)
    return img


def _load_icon_source(size: int = 256) -> Image.Image:
    """Load icon from SVG rasterize or Pillow fallback (unmasked)."""
    tmp = get_assets_dir() / "logos" / "_icon_raster_tmp.png"
    if _rasterize_svg(get_icon_svg_path(), tmp, 256) and tmp.exists():
        img = Image.open(tmp).convert("RGBA")
        tmp.unlink(missing_ok=True)
        return img.resize((size, size), Image.Resampling.LANCZOS)
    return _draw_fallback_icon(size)


def _build_macos_icns(icon_256: Path) -> None:
    """Build readysr.icns from the 256px PNG (macOS only)."""
    if sys.platform != "darwin":
        return
    if not shutil.which("iconutil") or not shutil.which("sips"):
        logger.info("Skip .icns (iconutil/sips not available)")
        return

    icons_dir = get_assets_dir() / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    iconset = icons_dir / "readysr.iconset"
    icns_out = get_macos_icns_path()

    if iconset.exists():
        shutil.rmtree(iconset)
    iconset.mkdir(parents=True, exist_ok=True)

    for size in (16, 32, 64, 128, 256):
        out = iconset / f"icon_{size}x{size}.png"
        subprocess.run(
            ["sips", "-z", str(size), str(size), str(icon_256), "--out", str(out)],
            check=True,
            capture_output=True,
        )
        out2 = iconset / f"icon_{size}x{size}@2x.png"
        subprocess.run(
            ["sips", "-z", str(size * 2), str(size * 2), str(icon_256), "--out", str(out2)],
            check=True,
            capture_output=True,
        )

    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset), "-o", str(icns_out)],
        check=True,
        capture_output=True,
    )
    shutil.rmtree(iconset, ignore_errors=True)
    logger.info("Generated macOS icon: %s", icns_out.name)


def initialize_branding_assets() -> None:
    """
    Generate PNG/logo and macOS .icns from SVG on first app launch.

    Skipped on subsequent launches when the marker file exists and assets are present.
    """
    if _branding_assets_complete():
        return

    logos_dir = get_assets_dir() / "logos"
    logos_dir.mkdir(parents=True, exist_ok=True)

    logger.info("First launch: generating branding assets from SVG...")

    logo_path = get_logo_png_path()
    logo_img = load_pil_image(logo_path)
    if logo_img is None:
        if _rasterize_svg(get_logo_svg_path(), logo_path, 320):
            logo_img = load_pil_image(logo_path)
        if logo_img is None:
            logo_img = _draw_fallback_logo(280, 56)
    logo_img.save(logo_path)

    icon_raw = _load_icon_source(256)
    icon = mask_icon_round(icon_raw, squircle=True)
    icon64 = icon.resize((64, 64), Image.Resampling.LANCZOS)

    icon_path = get_icon_png_path(256)
    icon64_path = get_icon_png_path(64)
    icon.save(icon_path)
    icon64.save(icon64_path)

    try:
        _build_macos_icns(icon_path)
    except (subprocess.CalledProcessError, OSError) as exc:
        logger.warning("Could not build .icns: %s", exc)

    _branding_marker_path().write_text("ok\n", encoding="utf-8")
    logger.info("Branding assets ready")


def load_pil_image(path: Path) -> Optional[Image.Image]:
    if not path.exists():
        return None
    try:
        return Image.open(path).convert("RGBA")
    except Exception as exc:
        logger.warning("Could not load image %s: %s", path, exc)
        return None


def get_logo_image() -> Image.Image:
    """Logo for sidebar (PNG on disk after first-launch generation)."""
    png = get_logo_png_path()
    img = load_pil_image(png)
    if img is not None:
        return img
    return _draw_fallback_logo(280, 56)


def get_icon_image(size: int = 256, *, round_mask: Optional[bool] = None) -> Image.Image:
    """App icon for window / dock (PNG includes squircle mask after first-launch generation)."""
    png = get_icon_png_path(size if size <= 64 else 256)
    img = load_pil_image(png)
    if img is not None:
        return img.resize((size, size), Image.Resampling.LANCZOS)

    img = _draw_fallback_icon(size)
    if round_mask is True or (round_mask is None and sys.platform == "darwin"):
        img = mask_icon_round(img, squircle=True)
    return img


def apply_window_icon(window) -> None:
    """Set Tk/CTk window and taskbar icon from branded PNG."""
    try:
        import tkinter as tk
        from PIL import ImageTk

        icon = get_icon_image(256)
        photos = []
        for s in (256, 128, 64, 32, 16):
            resized = icon.resize((s, s), Image.Resampling.LANCZOS)
            photos.append(ImageTk.PhotoImage(resized))
        if photos:
            window.iconphoto(True, *photos)
            window._readysr_icon_photos = photos  # prevent GC
        if sys.platform == "darwin":
            _set_macos_dock_icon(icon)
            _apply_macos_icns_file(window)
    except Exception as exc:
        logger.debug("Window icon not applied: %s", exc)


def _apply_macos_icns_file(window) -> None:
    """Use bundled .icns for window icon on macOS when present."""
    icns = get_macos_icns_path()
    if not icns.exists():
        return
    try:
        window.iconbitmap(default=str(icns))
    except Exception:
        pass


def _set_macos_dock_icon(icon: Image.Image) -> None:
    """macOS dock icon via PyObjC when available."""
    try:
        from Cocoa import NSImage, NSApplication  # type: ignore[import-untyped]
    except ImportError:
        return
    import io
    import tempfile

    buf = io.BytesIO()
    icon.save(buf, format="PNG")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(buf.getvalue())
        tmp_path = tmp.name
    ns_image = NSImage.alloc().initWithContentsOfFile_(tmp_path)
    if ns_image is not None:
        NSApplication.sharedApplication().setApplicationIconImage_(ns_image)


def logo_display_size() -> Tuple[int, int]:
    """Width, height for sidebar logo CTkImage."""
    return (260, 52)

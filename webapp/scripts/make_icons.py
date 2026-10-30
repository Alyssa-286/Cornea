"""Generate the PWA icons in webapp/frontend/public/icons (run once; uses Pillow)."""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "frontend" / "public" / "icons"


def icon(size: int, maskable: bool = False) -> Image.Image:
    im = Image.new("RGB", (size, size), (11, 26, 51))
    d = ImageDraw.Draw(im)
    s, c = size / 512, size / 2
    r_out = (150 if maskable else 190) * s
    d.ellipse([c - r_out, c - r_out * 0.62, c + r_out, c + r_out * 0.62], outline=(45, 212, 191), width=int(22 * s))
    r = (70 if maskable else 88) * s
    d.ellipse([c - r, c - r, c + r, c + r], fill=(56, 189, 248))
    r2 = (32 if maskable else 40) * s
    d.ellipse([c - r2, c - r2, c + r2, c + r2], fill=(11, 26, 51))
    d.ellipse([c + r2 * 0.1, c - r2 * 0.9, c + r2 * 0.9, c - r2 * 0.1], fill=(226, 232, 240))
    return im


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    icon(192).save(OUT / "icon-192.png")
    icon(512).save(OUT / "icon-512.png")
    icon(512, True).save(OUT / "icon-maskable-512.png")
    print("icons written to", OUT)

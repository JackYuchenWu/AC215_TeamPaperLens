"""Render synthetic restaurant menus with known ground truth.

Real menu photos are the eventual target, but for a reproducible pipeline we need menus whose
dish list we know exactly. These renders vary fonts, layout, prices, section headers,
descriptions and distractor lines so that OCR + extraction are exercised realistically.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_DIRS = [
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype/liberation"),
    Path("C:/Windows/Fonts"),
]
FONT_FAMILIES = [
    ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
    ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"),
    ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
    ("georgia.ttf", "georgiab.ttf"),
    ("arial.ttf", "arialbd.ttf"),
]

RESTAURANT_NAMES = [
    "The Copper Kettle", "Harbor & Vine", "Maple Street Kitchen", "Casa Luna", "Blue Door Bistro",
    "Juniper Table", "The Brass Fork", "Olive & Ash", "Northside Grill", "Saffron House",
]
SECTIONS = ["Starters", "Mains", "Desserts", "Specials", "Small Plates", "From the Kitchen", "Sweets"]
DESCRIPTIONS = [
    "served with seasonal vegetables", "house made, slow cooked", "with a side of greens",
    "chef's recipe, lightly spiced", "finished with fresh herbs", "topped with aged parmesan",
    "with crispy shallots and lemon", "comes with warm bread", "a guest favourite",
    "roasted, with garlic butter", "drizzled with olive oil and sea salt",
]
FOOTERS = [
    "Open daily 11am - 10pm", "Please inform your server of any allergies", "All prices include tax",
    "42 Maple Street, Cambridge MA", "Ask about our daily specials", "A 18% gratuity is added for parties of 6+",
    "Tel 617-555-0142", "Thank you for dining with us",
]


@dataclass
class MenuSpec:
    menu_id: str
    restaurant: str
    sections: list[dict] = field(default_factory=list)  # {"header": str, "items": [{name, price, description}]}
    style: dict = field(default_factory=dict)

    @property
    def dish_names(self) -> list[str]:
        return [it["name"] for s in self.sections for it in s["items"]]

    def to_dict(self) -> dict:
        return {
            "menu_id": self.menu_id,
            "restaurant": self.restaurant,
            "sections": self.sections,
            "style": self.style,
            "dish_names": self.dish_names,
        }


def _find_font(filename: str) -> Path | None:
    for d in FONT_DIRS:
        p = d / filename
        if p.exists():
            return p
    return None


def _load_fonts(rng: random.Random, size: int):
    """Pick a font family available on this machine; fall back to PIL's bitmap font."""
    families = FONT_FAMILIES[:]
    rng.shuffle(families)
    for regular, bold in families:
        r, b = _find_font(regular), _find_font(bold)
        if r and b:
            return (
                regular,
                ImageFont.truetype(str(r), size),
                ImageFont.truetype(str(b), size),
                ImageFont.truetype(str(b), int(size * 1.9)),
                ImageFont.truetype(str(b), int(size * 1.25)),
                ImageFont.truetype(str(r), int(size * 0.8)),
            )
    f = ImageFont.load_default()
    return ("default", f, f, f, f, f)


def make_menu_spec(menu_id: str, dish_names: list[str], rng: random.Random) -> MenuSpec:
    names = dish_names[:]
    rng.shuffle(names)
    n_sections = 1 if len(names) <= 4 else rng.choice([2, 3])
    headers = rng.sample(SECTIONS, n_sections)
    chunks = [names[i::n_sections] for i in range(n_sections)]
    sections = []
    for header, chunk in zip(headers, chunks):
        items = []
        for name in chunk:
            items.append(
                {
                    "name": name,
                    "price": f"{rng.randint(6, 34)}.{rng.choice(['00', '50', '95', '99'])}",
                    "description": rng.choice(DESCRIPTIONS) if rng.random() < 0.55 else "",
                }
            )
        sections.append({"header": header, "items": items})
    style = {
        "font_size": rng.choice([26, 28, 30, 32]),
        "background": rng.choice(["#FFFFFF", "#FFFDF5", "#FAF5E6", "#F7F7F7"]),
        "ink": rng.choice(["#111111", "#1E1E1E", "#2A1F14"]),
        "uppercase_headers": rng.random() < 0.6,
        "uppercase_names": rng.random() < 0.25,
        "price_style": rng.choice(["dollar", "leader", "plain"]),
        "blur": rng.random() < 0.3,
        "rotate_deg": round(rng.uniform(-1.5, 1.5), 2) if rng.random() < 0.5 else 0.0,
        "footer_lines": rng.sample(FOOTERS, rng.choice([1, 2, 3])),
    }
    return MenuSpec(menu_id=menu_id, restaurant=rng.choice(RESTAURANT_NAMES), sections=sections, style=style)


def render_menu(spec: MenuSpec, rng: random.Random, width: int = 1000) -> Image.Image:
    st = spec.style
    font_name, f_reg, f_bold, f_title, f_header, f_small = _load_fonts(rng, st["font_size"])
    st["font"] = font_name
    margin, y = 70, 60
    line_h = int(st["font_size"] * 1.5)
    n_lines = sum(2 + 2 * len(s["items"]) for s in spec.sections) + 6 + len(st["footer_lines"])
    height = max(900, y + n_lines * line_h)
    img = Image.new("RGB", (width, height), st["background"])
    draw = ImageDraw.Draw(img)
    ink = st["ink"]

    title = spec.restaurant.upper() if st["uppercase_headers"] else spec.restaurant
    tw = draw.textlength(title, font=f_title)
    draw.text(((width - tw) / 2, y), title, fill=ink, font=f_title)
    y += int(line_h * 2.4)

    for section in spec.sections:
        header = section["header"].upper() if st["uppercase_headers"] else section["header"]
        draw.text((margin, y), header, fill=ink, font=f_header)
        y += int(line_h * 1.5)
        for item in section["items"]:
            name = item["name"].upper() if st["uppercase_names"] else item["name"]
            price = item["price"]
            draw.text((margin + 20, y), name, fill=ink, font=f_bold)
            if st["price_style"] == "dollar":
                ptxt = f"${price}"
            elif st["price_style"] == "plain":
                ptxt = price
            else:
                ptxt = f"${price}"
                nw = draw.textlength(name, font=f_bold)
                pw = draw.textlength(ptxt, font=f_reg)
                dots_w = width - margin - (margin + 20 + nw) - pw - 30
                if dots_w > 40:
                    dot_w = draw.textlength(".", font=f_reg)
                    draw.text((margin + 20 + nw + 12, y), "." * int(dots_w / dot_w), fill=ink, font=f_reg)
            pw = draw.textlength(ptxt, font=f_reg)
            draw.text((width - margin - pw, y), ptxt, fill=ink, font=f_reg)
            y += line_h
            if item["description"]:
                draw.text((margin + 40, y), item["description"], fill=ink, font=f_small)
                y += int(line_h * 0.9)
            y += int(line_h * 0.25)
        y += int(line_h * 0.6)

    y += line_h
    for footer in st["footer_lines"]:
        fw = draw.textlength(footer, font=f_small)
        draw.text(((width - fw) / 2, y), footer, fill=ink, font=f_small)
        y += int(line_h * 0.9)

    if st["rotate_deg"]:
        img = img.rotate(st["rotate_deg"], resample=Image.BICUBIC, expand=False, fillcolor=st["background"])
    if st["blur"]:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    return img


def menu_lines(spec: MenuSpec) -> list[str]:
    """The text lines a perfect OCR engine would read from the rendered menu."""
    st = spec.style
    lines = [spec.restaurant.upper() if st.get("uppercase_headers") else spec.restaurant]
    for s in spec.sections:
        lines.append(s["header"].upper() if st.get("uppercase_headers") else s["header"])
        for it in s["items"]:
            name = it["name"].upper() if st.get("uppercase_names") else it["name"]
            lines.append(f"{name} ${it['price']}")
            if it["description"]:
                lines.append(it["description"])
    lines.extend(st.get("footer_lines", []))
    return lines

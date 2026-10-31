"""Food-101 label helpers."""

import re
import unicodedata

# A few labels whose naive title-casing reads oddly on a menu.
_SPECIAL = {
    "cup_cakes": "Cupcakes",
    "hot_and_sour_soup": "Hot and Sour Soup",
    "fish_and_chips": "Fish and Chips",
    "macaroni_and_cheese": "Macaroni and Cheese",
    "huevos_rancheros": "Huevos Rancheros",
    "pho": "Pho",
    "foie_gras": "Foie Gras",
    "creme_brulee": "Creme Brulee",
    "prime_rib": "Prime Rib",
}


def label_to_name(label: str) -> str:
    """Convert a Food-101 label such as baby_back_ribs into Baby Back Ribs."""
    if label in _SPECIAL:
        return _SPECIAL[label]
    words = label.replace("-", "_").split("_")
    return " ".join(w if w in {"and", "with", "of"} else w.capitalize() for w in words)


def normalize_name(name: str) -> str:
    """Lower-case, strip accents, keep alphanumerics, collapse whitespace."""
    name = unicodedata.normalize("NFKD", name)
    name = "".join(ch for ch in name if not unicodedata.combining(ch)).lower()
    name = re.sub(r"[^a-z0-9 ]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()

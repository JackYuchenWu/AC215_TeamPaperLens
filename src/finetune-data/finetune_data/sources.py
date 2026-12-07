"""Enumerate the raw datasets and give every class its training names.

Sources
    bd33       BD-Food33: one folder per class under DATASETS_DIR/BD-Food33. Web-scraped, mixed
               formats (jpg, webp, avif, png, gif, files without extension).
    cnfood241  CNFOOD-241: read directly from DATASETS_DIR/CNFOOD-241.zip (train600x600/<idx>,
               val600x600/<idx>, class-name CSV with Chinese and English names). The official val
               split has labels and becomes our test split; the official test split is unlabelled
               and not in the archive.
    ccap       The 720-photo Chinese Food Caption set used since MS2. Evaluation only: it checks
               that fine-tuning does not hurt the photos the app was tuned on.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

CN_ZIP = "CNFOOD-241.zip"
CN_CLASSES_MEMBER = "class_names.xlsx - Sheet1.csv"
# Bump when any naming rule below changes: it is part of the stage config, so the data is rebuilt.
NAMING_VERSION = 2
# Fallback for copies of the dataset whose class-name CSV stops at 239 (class 240 is claypot rice
# with Chinese sausage, 375 train / 46 val photos; checked against the photos).
CN_MISSING_NAMES = {240: ("claypot rice", "煲仔饭")}
# The CSV gives two pairs of different dishes the same English name. Identical texts for different
# classes would be labelled both "match" and "no match" in one batch, so one of each pair is renamed
# to a faithful translation of its Chinese name.
CN_NAME_FIXES = {
    57: "steamed pork ribs with rice powder",     # 粉蒸排骨 (vs 214 粉蒸肉, steamed pork with rice powder)
    229: "hand torn chicken",                     # 手撕鸡 (vs 73 鸡丝, shredded chicken)
}

BD_DIR = "BD-Food33"
CCAP_DIR = "chinese_food_caption/chinese_foods"


@dataclass
class ClassInfo:
    source: str
    key: str                                   # source-local id: folder name, CNFOOD index, caption
    names_en: list[str]
    names_zh: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def name(self) -> str:
        return self.names_en[0]


@dataclass
class Item:
    source: str
    class_key: str
    ref: str                                   # path relative to DATASETS_DIR, or "zip:<member>"
    origin_split: str                          # train / val / all (as shipped by the dataset)


def clean_name(text: str) -> str:
    text = text.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


# --- BD-Food33 ----------------------------------------------------------------------------------

def file_prefix(filename: str) -> str:
    """'alu_bhorta_001.jpg' -> 'alu bhorta'; 'dal-036.jpg' -> 'dal'; 'chomchom_018' -> 'chomchom'."""
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    stem = re.sub(r"[_-]\d+$", "", stem)
    return clean_name(stem)


def bd33(root: Path) -> tuple[list[ClassInfo], list[Item]]:
    base = root / BD_DIR
    if not base.is_dir():
        raise FileNotFoundError(f"{base} not found (unzip the BD-Food33 archive there)")
    classes, items = [], []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(p for p in d.iterdir() if p.is_file())
        prefixes: dict[str, int] = defaultdict(int)
        for f in files:
            prefixes[file_prefix(f.name)] += 1
        folder = clean_name(d.name)
        # The folder name and the dominant file prefix are two spellings of the same dish
        # ("alu vorta" / "alu bhorta", "bhapa" / "bhapa pitha"): both become training texts.
        names = [folder]
        top = max(prefixes, key=prefixes.get) if prefixes else folder
        if top != folder:
            names.append(top)
        classes.append(ClassInfo("bd33", d.name, names))
        items += [Item("bd33", d.name, f.relative_to(root).as_posix(), "all") for f in files]
    return classes, items


# --- CNFOOD-241 ---------------------------------------------------------------------------------

def cnfood241(root: Path) -> tuple[list[ClassInfo], list[Item]]:
    zpath = root / CN_ZIP
    if not zpath.is_file():
        raise FileNotFoundError(f"{zpath} not found")
    with zipfile.ZipFile(zpath) as z:
        rows = list(csv.reader(io.TextIOWrapper(z.open(CN_CLASSES_MEMBER), encoding="utf-8-sig")))
        members = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
    names = {int(r[0]): (clean_name(r[2]), r[1].strip()) for r in rows[1:] if r and r[0].strip().isdigit()}
    by_class: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for m in members:
        parts = m.split("/")
        if len(parts) != 3:
            continue
        split = {"train600x600": "train", "val600x600": "val"}.get(parts[0])
        if split and parts[1].isdigit():
            by_class[int(parts[1])].append((split, m))
    classes, items = [], []
    for idx in sorted(by_class):
        note = ""
        if idx in names:
            en, zh = names[idx]
        elif idx in CN_MISSING_NAMES:
            en, zh = CN_MISSING_NAMES[idx]
            note = "name not in the dataset's class list; assigned from the photos"
        else:
            raise ValueError(f"CNFOOD-241 class {idx} has no name")
        if idx in CN_NAME_FIXES:
            note = f"english name '{en}' shared with another class; renamed from the chinese name"
            en = CN_NAME_FIXES[idx]
        classes.append(ClassInfo("cnfood241", f"{idx:03d}", [en], [zh], note))
        items += [Item("cnfood241", f"{idx:03d}", f"zip:{m}", split) for split, m in sorted(by_class[idx])]
    return classes, items


def check_unique_names(classes: list[ClassInfo]) -> None:
    """Every class of a training source needs its own primary text (ccap is eval-only: exempt)."""
    seen: dict[tuple[str, str], str] = {}
    clashes = []
    for c in classes:
        if c.source == "ccap":
            continue
        for lang, names in (("en", c.names_en), ("zh", c.names_zh)):
            for n in names:
                prev = seen.setdefault((c.source, n), c.key)
                if prev != c.key:
                    clashes.append(f"{c.source} {lang} '{n}': classes {prev} and {c.key}")
    if clashes:
        raise ValueError("duplicate class names (add a fix in sources.py): " + "; ".join(clashes))


# --- Chinese Food Caption (eval only) -----------------------------------------------------------

def caption_from_filename(filename: str) -> str:
    """The dataset's own rule (same as the MS2 collector): stem, '-' -> ' ', strip stray numbers."""
    text = Path(filename).stem.replace("-", " ")
    text = re.sub(r"^\d+\s|\s\d+\s|\s\d+$", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def ccap(root: Path) -> tuple[list[ClassInfo], list[Item]]:
    base = root / CCAP_DIR
    if not base.is_dir():
        return [], []
    classes: dict[str, ClassInfo] = {}
    items = []
    for f in sorted(base.glob("*.jpg")):
        cap = caption_from_filename(f.name)
        classes.setdefault(cap, ClassInfo("ccap", cap, [cap]))
        items.append(Item("ccap", cap, f.relative_to(root).as_posix(), "all"))
    return list(classes.values()), items

"""Prompts for the menu reader and question builders for the decision model.

``PROMPT_VERSION`` is reported by ``/api/version``, used in cache keys and written to manifests;
bump it whenever any text in this file changes.
"""

from __future__ import annotations

from dishmatch_core.schemas import Candidate

PROMPT_VERSION = "2.1"
NONE_OPTION = "none_of_these"
NONE_TEXT = "None of these dishes is in the photo"

# --- SigLIP scorer texts ------------------------------------------------------------------------
# SigLIP's text tower was trained on lower-cased captions; Title Case names score near chance.
FOOD_TEMPLATE = "a photo of {}, a type of food."
SCORER_GATE_PROMPTS = [
    "a photo of a restaurant menu, a printed list of dishes with prices",   # index 0 -> p_menu
    "a photo of a plate of food, a dish or a meal",                        # index 1 -> p_food
    "a photo of something else",
]


def scorer_text(c: Candidate, variant: str = "name+desc") -> str:
    """Candidate text for the scorer. 'name' or 'name+desc' (the latter won with So400m)."""
    core = c.name_english.strip()
    if variant == "name+desc" and c.description_visual:
        core = f"{core}, {c.description_visual.strip()}"
    return FOOD_TEMPLATE.format(core.lower())


# Two-option gates for the VLM judge (id, text): P("yes") is the gate probability.
GATE_OPTIONS = {
    "menu": [("yes", "a restaurant menu: a printed, displayed or handwritten list of dishes, usually with prices"),
             ("no", "not a menu (food, people, a street, a document that is not a menu, anything else)")],
    "dish": [("yes", "food, a dish or a meal"),
             ("no", "not food (a menu, people, a place, an object, anything else)")],
}

MENU_SYSTEM_PROMPT = (
    "You read restaurant menus from photos and return them as JSON.\n"
    "Rules:\n"
    "- Return every line that is a dish as one item. Do not include drinks as food (set is_food=false "
    "for drinks), and never include section headers, addresses, phone numbers, opening hours or "
    "marketing text as items.\n"
    "- name_original: the dish name exactly as printed, in its original script.\n"
    "- name_english: an English translation; if the name is a proper name (e.g. Pad Thai, Mapo Tofu) "
    "keep it and add a short gloss.\n"
    "- description_visual: at most 12 English words on how the dish looks when served: main "
    "ingredients, colour, shape, sauce. No taste, no history, no full sentences.\n"
    "- price: the printed number, or null. currency: ISO 4217 code if printed or inferable, else null.\n"
    "- section: the heading the item sits under (e.g. Starters), or null.\n"
    "- menu_language: ISO 639-1 code of the menu text (en, zh, ja, th, ...). cuisine_hint: the cuisine "
    "(e.g. Chinese, Thai), or null.\n"
    "Return compact JSON only, no extra text."
)
MENU_USER_PROMPT = "Extract the menu."

EXPLAIN_SYSTEM_PROMPT = (
    "You compare a food photo with two menu items and explain in one sentence (at most 40 words) "
    "which visual details make the first item the better match than the second. "
    "Answer with the sentence only."
)


def explain_user_prompt(winner: Candidate, runner_up: Candidate | None) -> str:
    text = f"Winner: {winner.name_english} ({winner.description_visual})."
    if runner_up is not None:
        text += f" Runner-up: {runner_up.name_english} ({runner_up.description_visual})."
    return text + " Why does the photo match the winner better?"


# --- d1 questions ------------------------------------------------------------------------------

def gate_question(kind: str) -> dict[str, dict]:
    """Yes/no gate questions for stage 0. ``kind`` is 'menu' or 'dish'."""
    if kind == "menu":
        return {"is_menu": {"type": "noul",
                            "instructions": "Is this a photo of a restaurant menu: a printed, displayed or "
                                            "handwritten list of dishes, usually with prices?"}}
    if kind == "dish":
        return {"is_food": {"type": "noul", "instructions": "Is this a photo of food, a dish or a meal?"}}
    raise ValueError(kind)


def match_questions(cands: list[Candidate]) -> dict[str, dict]:
    """One independent yes/no question per candidate: P(the photo shows this item)."""
    return {
        f"match_{c.id}": {
            "type": "noul",
            "instructions": f"Does the photo show {c.name_english} ({c.description_visual})?",
        }
        for c in cands
    }


def choice_question(cands: list[Candidate]) -> dict[str, dict]:
    """One choice over the candidates plus a none-of-these option."""
    criteria = {c.id: f"{c.name_english}: {c.description_visual}" for c in cands}
    criteria[NONE_OPTION] = "None of these dishes is in the photo"
    return {"dish": {"type": "choice",
                     "instructions": "Which menu item does the photo show?",
                     "criteria": criteria}}


def candidates_state(cands: list[Candidate], cuisine_hint: str | None, menu_language: str | None) -> dict:
    """The JSON state the decision model reads before the questions."""
    return {
        "task": "Identify which menu item the dish photo shows.",
        "cuisine_hint": cuisine_hint,
        "menu_language": menu_language,
        "items": [
            {"id": c.id, "name_original": c.name_original, "name_english": c.name_english,
             "description_visual": c.description_visual, "section": c.section, "price": c.price}
            for c in cands
        ],
    }

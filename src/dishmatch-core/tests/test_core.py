import json
import random

from dishmatch_core import labels, metrics, synth_menu, versioning
from dishmatch_core.menu_parser import RuleBasedMenuParser, strip_price


def test_label_to_name():
    assert labels.label_to_name("baby_back_ribs") == "Baby Back Ribs"
    assert labels.label_to_name("fish_and_chips") == "Fish and Chips"
    assert labels.normalize_name("Crème Brûlée!") == "creme brulee"


def test_strip_price():
    assert strip_price("Beef Tartare ........ $14.50") == "Beef Tartare"
    assert strip_price("Churros 6.95") == "Churros"
    assert strip_price("Club Sandwich") == "Club Sandwich"


def test_rule_parser_filters_noise():
    lines = [
        "THE COPPER KETTLE",
        "STARTERS",
        "Beef Carpaccio $14.50",
        "served with seasonal vegetables",
        "Clam Chowder ........ 9.00",
        "MAINS",
        "Chicken Curry 18.95",
        "chef's recipe, lightly spiced",
        "Open daily 11am - 10pm",
        "42 Maple Street, Cambridge MA",
    ]
    names = RuleBasedMenuParser().extract(lines)
    assert names == ["Beef Carpaccio", "Clam Chowder", "Chicken Curry"]


def test_recall_metric_fuzzy():
    truth = ["Beef Carpaccio", "Clam Chowder", "Chicken Curry"]
    pred = ["Beef Carpacio", "Clam Chowder", "Totally Different"]
    r = metrics.recall_at_threshold(truth, pred)
    assert r["n_truth"] == 3 and r["recall"] > 0.6 and len(r["extras"]) == 1


def test_rank_metrics():
    ranks = [1, 3, None, 2]
    s = metrics.summarize_ranks(ranks)
    assert s["top1_acc"] == 0.25 and s["top3_acc"] == 0.75 and s["not_in_candidates"] == 1


def test_synth_menu_roundtrip(tmp_path):
    rng = random.Random(7)
    spec = synth_menu.make_menu_spec("menu_000", ["Apple Pie", "Baklava", "Churros", "Donuts", "Edamame"], rng)
    img = synth_menu.render_menu(spec, rng)
    assert img.size[0] == 1000 and img.size[1] >= 900
    # The rule-based parser should recover every dish name from the ideal line list.
    names = RuleBasedMenuParser().extract(synth_menu.menu_lines(spec))
    r = metrics.recall_at_threshold(spec.dish_names, names)
    assert r["recall"] == 1.0, r
    json.dumps(spec.to_dict())  # serialisable


def test_manifest_roundtrip(tmp_path):
    cfg = {"a": 1, "b": "x"}
    p = tmp_path / "manifest.json"
    versioning.write_manifest(p, {"config_hash": versioning.config_hash(cfg)})
    assert versioning.manifest_is_current(p, cfg)
    assert not versioning.manifest_is_current(p, {"a": 2})

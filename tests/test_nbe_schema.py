"""pytest: the published nbe.json satisfies the player schema; the validator catches breakage."""
import json
import os
from pathlib import Path

from validate_nbe import validate

ROOT = Path(__file__).resolve().parents[1]
NBE = Path(os.environ.get("NBE_JSON", ROOT / "output" / "nbe.json"))


def test_published_file_is_valid():
    doc = json.loads(NBE.read_text(encoding="utf-8"))
    errors, _ = validate(doc)
    assert errors == []
    assert 2 <= len(doc["sessions"]) <= 4
    for s in doc["sessions"]:
        assert 10 <= len(s["lines"]) <= 40


def test_validator_rejects_bad_events_and_long_lines():
    doc = {"generated": "x", "date": "2026-10-12",
           "graph": {"nodes": [{"id": "A", "label": "A", "views": 1}], "links": [], "clusters": []},
           "sessions": [{"title": "t", "lines": [["out", "x" * 61], ["hi", "y", {"type": "pulse", "id": "B"}],
                                                 ["nope", "z"]]}]}
    errors, _ = validate(doc)
    assert any("chars" in e for e in errors)
    assert any("unknown node" in e for e in errors)
    assert any("unknown kind" in e for e in errors)


def test_page_with_one_day_of_views_gets_no_curve():
    """A page created on the day analysed has a single day of views: not a curve."""
    import sys
    sys.path.insert(0, str(ROOT))
    from nbe.story import build_graph

    R = {"stories": ["New", "Old"], "views_today": {"New": 239004, "Old": 50000},
         "hist_len": {"New": 1, "Old": 3}, "hist_tail": {"New": [239004], "Old": [10, 20, 50000]}}
    nodes = {n["id"]: n for n in build_graph(R)["nodes"]}
    assert "curve" not in nodes["New"]
    assert nodes["New"]["info"] == "new page · 1 day of views · too new to model"
    assert nodes["Old"]["curve"] == [10, 20, 50000]
    doc = {"generated": "x", "date": "2026-12-28", "graph": build_graph(R),
           "sessions": [{"title": "t", "lines": [["out", "x"]]}]}
    assert validate(doc)[0] == []


def test_a_link_never_replaces_the_storys_own_info():
    """In a cluster, ' · via X' is added only if it fits beside the story's first fact."""
    import sys
    sys.path.insert(0, str(ROOT))
    from nbe.story import build_graph

    long_fact = "a first fact too long to share its line with a link"
    ties = [{"pair": ["New", "Old"], "after": [["Geographic_coordinate_system", 99, False]]},
            {"pair": ["Long", "Old"], "after": [["Geographic_coordinate_system", 99, False]]},
            {"pair": ["Newer", "Old"], "after": [["Florida", 99, False]]}]
    R = {"stories": ["New", "Newer", "Old", "Long"],
         "views_today": {"New": 239004, "Newer": 9, "Old": 50000, "Long": 7},
         "hist_len": {"New": 1, "Newer": 2}, "hist_tail": {"New": [239004], "Old": [10, 20, 50000]},
         "analysis": {"Old": {"fresh": False, "shape": "step change"}, "Long": {"fresh": False, "shape": long_fact}},
         "net": {"clusters": [{"id": "c1", "label": "", "members": ["New", "Newer", "Old", "Long"], "ties": ties}],
                 "links": []}}
    nodes = {n["id"]: n for n in build_graph(R)["nodes"]}
    # a long link takes the place of the last detail; a short one fits beside all three
    assert nodes["New"]["info"] == "new page · 1 day of views · via Geographic coordina…"
    assert nodes["Newer"]["info"] == "new page · 2 days of views · too new to model · via Florida"
    assert nodes["Old"]["info"].startswith("step change · via ")
    assert nodes["Long"]["info"] == long_fact
    assert all(len(n["info"]) <= 60 for n in nodes.values())

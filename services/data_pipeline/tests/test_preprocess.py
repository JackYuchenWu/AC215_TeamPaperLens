from paperlens_data.config import DatasetConfig
from paperlens_data.preprocess import preprocess, reconstruct_abstract

LONG = " ".join(f"w{i}" for i in range(30))


def _inv(text: str) -> dict:
    inv: dict[str, list[int]] = {}
    for i, w in enumerate(text.split()):
        inv.setdefault(w, []).append(i)
    return inv


def _work(wid, title, abstract=LONG, doi=None, refs=(), cites=0, year=2020):
    return {
        "id": f"https://openalex.org/{wid}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "title": title,
        "publication_year": year,
        "abstract_inverted_index": _inv(abstract) if abstract else None,
        "referenced_works": [f"https://openalex.org/{r}" for r in refs],
        "cited_by_count": cites,
        "authorships": [{"author": {"display_name": "A. Author"}}],
        "primary_location": {"source": {"display_name": "ACL"}},
    }


def test_reconstruct_abstract_orders_words_and_strips_prefix():
    inv = {"Abstract": [0], "world": [2], "hello": [1], "<b>again</b>": [3]}
    assert reconstruct_abstract(inv) == "hello world again"
    assert reconstruct_abstract(None) == ""


def test_dedup_merges_and_remaps_citations():
    works = [
        _work("W1", "Attention Is All You Need: Transformers", cites=100, refs=["W9"]),
        _work("W2", "Attention is all you need - transformers", abstract=None, cites=5, refs=["W8"]),
        _work("W3", "A Paper Citing The Duplicate", refs=["W2", "W1", "W3"]),
        _work("W4", "Same DOI as W3 but fewer cites", doi="10.1/x", cites=0),
        _work("W5", "Same DOI winner record here", doi="10.1/x", cites=9),
        _work("W6", "Proceedings of the 2015 Conference of NAACL"),
        _work("W7", ""),
    ]
    papers, cites, stats = preprocess(works, DatasetConfig())
    ids = set(papers.paper_id)
    assert ids == {"W1", "W3", "W5"}
    assert stats["dup_same_title"] == 1 and stats["dup_same_doi"] == 1
    assert stats["dropped_front_matter"] == 1 and stats["dropped_no_title"] == 1
    # W3 cited W1 and its duplicate W2 -> one in-corpus edge to W1; self-citation dropped
    w3 = cites[cites.citing_id == "W3"]
    assert list(w3.cited_id) == ["W1"] and w3.cited_in_corpus.all()
    # W1 inherits W2's references
    assert set(cites[cites.citing_id == "W1"].cited_id) == {"W8", "W9"}
    assert papers.set_index("paper_id").loc["W1", "n_in_corpus_citations"] == 1


def test_short_abstract_counts_as_missing():
    papers, _, stats = preprocess([_work("W1", "A reasonably long title here", abstract="too short")],
                                  DatasetConfig())
    row = papers.iloc[0]
    assert not row.has_abstract and row.text == "A reasonably long title here"
    assert stats["abstract_too_short"] == 1

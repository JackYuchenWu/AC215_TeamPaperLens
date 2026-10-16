from paperlens_data.config import PROFILES, DatasetConfig
from paperlens_processor.preprocess import preprocess, reconstruct_abstract

V2 = PROFILES["openalex_nlp_v2"]

LONG = " ".join(f"w{i}" for i in range(30))


def _inv(text: str) -> dict:
    inv: dict[str, list[int]] = {}
    for i, w in enumerate(text.split()):
        inv.setdefault(w, []).append(i)
    return inv


def _work(wid, title, abstract=LONG, doi=None, refs=(), cites=0, year=2020, language="en", pdf=None):
    return {
        "id": f"https://openalex.org/{wid}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "title": title,
        "publication_year": year,
        "language": language,
        "abstract_inverted_index": _inv(abstract) if abstract else None,
        "referenced_works": [f"https://openalex.org/{r}" for r in refs],
        "cited_by_count": cites,
        "authorships": [{"author": {"display_name": "A. Author"}}],
        "primary_location": {"source": {"display_name": "ACL"}},
        "best_oa_location": {"pdf_url": pdf} if pdf else None,
    }


def test_v1_output_has_no_v2_columns():
    papers, _, _ = preprocess([_work("W1", "A reasonably long title here", language=None)], DatasetConfig())
    assert not {"language", "pdf_url", "doi_aliases"} & set(papers.columns)
    assert len(papers) == 1  # v1 filters language in the API query, not locally


def test_v2_keeps_english_and_missing_language_and_links():
    works = [
        _work("W1", "BERT pre-training of deep bidirectional transformers", doi="10.18653/v1/n19-1423",
              language=None, cites=30000, pdf="https://aclanthology.org/N19-1423.pdf"),
        _work("W2", "BERT: Pre-training of Deep Bidirectional Transformers", doi="10.48550/arxiv.1810.04805", cites=100),
        _work("W3", "Un article en francais sur la traduction", language="fr"),
    ]
    papers, _, stats = preprocess(works, V2)
    assert list(papers.paper_id) == ["W1"]          # W2 merged into W1 by title, W3 dropped (French)
    row = papers.iloc[0]
    assert row.language is None and row.pdf_url == "https://aclanthology.org/N19-1423.pdf"
    assert list(row.doi_aliases) == ["10.48550/arxiv.1810.04805"]
    assert stats["dropped_other_language"] == 1 and stats["kept_missing_language"] == 1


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

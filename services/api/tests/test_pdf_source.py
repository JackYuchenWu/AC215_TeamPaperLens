import pytest

from paperlens_api.cards import pdf_source, snippet


@pytest.mark.parametrize("oa_url,doi,expected", [
    ("https://arxiv.org/pdf/2312.07559", None, "https://arxiv.org/pdf/2312.07559"),
    ("https://aclanthology.org/2020.acl-main.1.pdf", None, "https://aclanthology.org/2020.acl-main.1.pdf"),
    ("https://www.mdpi.com/1996-1073/10/3/406/pdf?version=1", None, "https://www.mdpi.com/1996-1073/10/3/406/pdf?version=1"),
    ("https://dl.acm.org/doi/pdf/10.1145/2740908.2745401", None, "https://dl.acm.org/doi/pdf/10.1145/2740908.2745401"),
    ("https://ojs.aaai.org/index.php/ICWSM/article/download/18621/18400", None,
     "https://ojs.aaai.org/index.php/ICWSM/article/download/18621/18400"),
    ("https://doi.org/10.18653/v1/d15-1200", "10.18653/v1/d15-1200", "https://aclanthology.org/D15-1200.pdf"),
    (None, "10.18653/v1/2020.acl-main.463", "https://aclanthology.org/2020.acl-main.463.pdf"),
    ("https://doi.org/10.1371/journal.pone.0133715", "10.1371/journal.pone.0133715", None),
    (None, None, None),
])
def test_pdf_source(oa_url, doi, expected):
    assert pdf_source({"oa_url": oa_url, "doi": doi}) == expected


def test_explicit_pdf_url_wins():
    paper = {"pdf_url": "https://example.org/x.pdf", "oa_url": "https://arxiv.org/pdf/1", "doi": "10.18653/v1/n19-1423"}
    assert pdf_source(paper) == "https://example.org/x.pdf"


def test_snippet_is_at_most_300_chars():
    text = "word " * 200
    s = snippet(text)
    assert len(s) <= 300 and s.endswith("...")
    assert snippet("short") == "short"

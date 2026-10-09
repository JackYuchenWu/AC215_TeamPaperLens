import pandas as pd

from paperlens_retrieval.evaluate import _align_to_corpus


def test_committed_eval_set_tolerates_a_slightly_different_snapshot():
    es = {"eval_set_version": "t", "queries": [
        {"paper_id": "W1", "year": 2020, "relevant": ["W2", "W9"]},  # W9 missing from corpus
        {"paper_id": "W8", "year": 2020, "relevant": ["W2"]},        # query paper missing
        {"paper_id": "W3", "year": 2020, "relevant": ["W9"]},        # no relevant left
    ]}
    out = _align_to_corpus(es, pd.DataFrame({"paper_id": ["W1", "W2", "W3"]}))
    assert out["queries"] == [{"paper_id": "W1", "year": 2020, "relevant": ["W2"]}]
    assert out["alignment"] == {"queries_dropped": 2, "relevant_ids_dropped": 2}

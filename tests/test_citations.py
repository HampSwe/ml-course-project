import pytest

from spp_mvp.citations import normalize_citations


def test_code_arrays_remain_intact_and_prose_citations_are_checked():
    articles = {"1.1", "2.2"}
    for code in (
        "kf.R = np.diag([0.1, 0.1])",
        "weights = [1.1, 2.2]",
        "`[0.1, 0.1]`",
        "```python\nprint([1.1, 2.2])\n```",
    ):
        assert normalize_citations(f"{code}\nFairness [1.1, 2.2].", articles) == f"{code}\nFairness [1.1] [2.2]."
    with pytest.raises(ValueError, match="Unknown constitution article: 0.1"):
        normalize_citations("The constitution protects this right [0.1].", articles)

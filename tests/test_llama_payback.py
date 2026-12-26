import re

import pytest

from benchmarks.llama_cpp.payback import scenario as s

pytestmark = pytest.mark.integration


def test_disjoint_orders_and_distinct_settings():
    seen = set()
    for stage in s.ROOTS:
        for block in range(s.BLOCKS if stage == "holdout" else 1):
            items = s.documents(stage, block)
            assert items == s.documents(stage, block)
            assert len(items) == (2 if stage == "warm" else 32)
            for x in items:
                assert re.findall(r"\b\d{8}\b", x["text"]) == [x["answer"]]
                assert x["answer"] not in seen
                seen.add(x["answer"])
                assert s.payload(x["text"])["cache_prompt"] is False
    options = s.design(8)["options"]
    assert len(set(map(tuple, options))) == len(s.POINTS) == 24
    assert s.setting(s.BASE, 8) is None and s.setting(s.HAND, 8).batch == 256

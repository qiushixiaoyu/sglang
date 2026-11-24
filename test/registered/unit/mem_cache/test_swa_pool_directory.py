from unittest.mock import patch
from sglang.srt.mem_cache.storage.swa_pool.catalog import Catalog


def test_reader_holds_retired_generation(tmp_path):
    clock = "sglang.srt.mem_cache.storage.swa_pool.catalog.time.time"
    catalog = Catalog(tmp_path / "catalog.sqlite", ["a", "b"])
    key = f"{'a' * 64}/256/{'b' * 64}"
    nodes = {"a": "a" * 32, "b": "b" * 32}
    for n, epoch in nodes.items():
        catalog.join(n, epoch)

    def call(op, n, **fields):
        return catalog.operation(op, n, nodes[n], fields)

    with patch(clock, return_value=20):
        old = call("reserve", "a", key=key, size=1, digest="1" * 64)["gen"]
        assert call("commit", "a", gen=old)["expires"] == 200
        ticket = call("acquire", "b", key=key)["ticket"]
    with patch(clock, return_value=200):
        assert call("acquire", "b", key=key)["result"] == "miss"
        new = call("reserve", "a", key=key, size=1, digest="2" * 64)["gen"]
        assert new != old
        call("commit", "a", gen=new)
        assert old not in catalog.garbage()
        assert call("acquire", "a", key=key)["gen"] == new
        call("release", "b", gen=old, ticket=ticket)
        assert catalog.garbage() == [old]
        catalog.collected(old)
        assert call("inspect", "a", gen=new)["status"] == "ready"

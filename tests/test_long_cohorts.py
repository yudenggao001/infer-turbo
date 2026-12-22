import pytest

from tests import long_parity


@pytest.mark.parametrize("errors", [[0, 0, 0], [2, 0, 3], [0, 0, 1]])
def test_check_all_cohorts(monkeypatch, errors):
    checked = []

    def compare(args, device, model, graph, selected):
        checked.append(selected)
        return errors[selected]

    monkeypatch.setattr(long_parity, "compare_group", compare)

    def run():
        long_parity.compare_all(None, None, None, None, range(len(errors)))

    if sum(errors):
        with pytest.raises(AssertionError, match=f"at {sum(errors)} positions"):
            run()
    else:
        run()
    assert checked == list(range(len(errors)))


def test_stop_on_runtime_error(monkeypatch):
    checked = []

    def compare(args, device, model, graph, selected):
        checked.append(selected)
        if selected == 1:
            raise RuntimeError("test graph unavailable")
        return 1

    monkeypatch.setattr(long_parity, "compare_group", compare)
    with pytest.raises(RuntimeError, match="test graph unavailable"):
        long_parity.compare_all(None, None, None, None, range(3))
    assert checked == [0, 1]

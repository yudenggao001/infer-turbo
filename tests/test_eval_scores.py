import pytest

from tools.evaluation.score import final_answer


@pytest.mark.parametrize(
    ("text", "answer", "state"),
    [
        ("  def f():\n    pass", "  def f():\n    pass", "plain"),
        ("", "", "plain"),
        ("x <think> y", "x <think> y", "plain"),
        ("\n<think>\n\n</think>\n\nA", "A", "closed"),
        ("<think>notes\nmore</think>  B\nC", "B\nC", "closed"),
        ("<think>notes</think>", "", "closed"),
        ("<think>notes", "", "unfinished"),
        ("<think>one</think>code</think>", "code</think>", "closed"),
    ],
)
def test_longbench_extraction(text, answer, state):
    assert final_answer(text) == (answer, state)

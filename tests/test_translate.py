import pytest

from translation_gateway.translate import MODEL_MAX_TOKENS, Job, best_cut

from .conftest import WordTokenizer


def job(text, max_segment_tokens=200, max_batch_tokens=1024, max_batch_size=32):
    return Job(text, WordTokenizer(), max_segment_tokens, max_batch_tokens, max_batch_size)


def translate(j):
    """Puts a fake translation (the words in capitals) for every batch, the way the engine does."""
    for batch in j.batches():
        j.put(batch, [[t.upper() for t in j.segments[i][:-1]] for i in batch.segments])
    return j.take()


def test_segments_end_with_the_end_of_sentence_token():
    j = job("Guten Morgen. Wie geht es?")
    assert j.segments == [["▁Guten", "▁Morgen.", "</s>"], ["▁Wie", "▁geht", "▁es?", "</s>"]]
    assert j.prompt_tokens == 7


def test_the_layout_and_the_paragraphs_are_kept():
    text = "\n  Erster Satz. Zweiter Satz.\n\nZweiter Absatz.\n- Punkt\n***\n"
    assert translate(job(text)) == "\n  ERSTER SATZ. ZWEITER SATZ.\n\nZWEITER ABSATZ.\n- PUNKT\n***\n"


def test_take_returns_the_text_in_order_as_it_is_complete():
    j = job("Eins. Zwei.\n\nDrei.", max_batch_tokens=200, max_batch_size=1)
    batches = list(j.batches())
    assert len(batches) == 3
    assert j.take() == ""
    j.put(batches[0], [["▁EINS."]])
    assert j.take() == "EINS. "
    assert j.take() == ""
    j.put(batches[2], [["▁DREI."]])
    assert j.take() == ""  # Zwei. is still missing
    j.put(batches[1], [["▁ZWEI."]])
    assert j.take() == "ZWEI.\n\nDREI."


def test_text_without_anything_to_translate():
    j = job("  \n***\n")
    assert j.segments == []
    assert j.take() == "  \n***\n"
    assert list(j.batches()) == []


def test_a_long_sentence_is_cut_at_a_clause_near_its_middle():
    words = [f"w{i}" for i in range(30)]
    text = " ".join(words[:14]) + "; " + " ".join(words[14:]) + "."
    j = job(text, max_segment_tokens=20)
    assert [len(s) for s in j.segments] == [15, 17]
    assert j.layout == [0, " ", 1]
    assert translate(j) == text.upper()


def test_a_long_sentence_without_clauses_is_cut_between_words_and_nothing_is_lost():
    text = " ".join(f"wort{i}" for i in range(1000))
    j = job(text, max_segment_tokens=50)
    assert all(len(s) <= 50 for s in j.segments)
    assert sum(len(s) - 1 for s in j.segments) == 1000
    assert translate(j) == text.upper()


def test_a_long_text_without_white_space_is_cut_into_token_runs():
    class Characters(WordTokenizer):
        def encode(self, text):
            return list(text)

        def decode(self, tokens):
            return "".join(t for t in tokens if t != "</s>")

    j = Job("x" * 450, Characters(), 200, 1024, 32)
    assert [len(s) for s in j.segments] == [200, 200, 53]
    assert translate(j) == "X" * 450


def test_batches_are_bounded_by_size_and_padded_tokens():
    text = " ".join(f"Satz{i} " + "wort " * (i % 7) + "Ende." for i in range(100))
    j = job(text, max_segment_tokens=20, max_batch_tokens=60, max_batch_size=5)
    batches = list(j.batches())
    assert [i for b in batches for i in b.segments] == list(range(len(j.segments)))
    for b in batches:
        longest = max(len(j.segments[i]) for i in b.segments)
        assert len(b.segments) <= 5
        assert len(b.segments) * longest <= 60
        assert b.max_decoding_length == min(MODEL_MAX_TOKENS, 2 * longest + 16)
    assert translate(j) == text.upper()


def test_usage_counts_the_tokens():
    j = job("Eins zwei. Drei.")
    translate(j)
    assert (j.prompt_tokens, j.completion_tokens) == (2 + 1 + 1 + 1, 3)


def test_put_checks_the_number_of_translations():
    j = job("Eins. Zwei.")
    batch = next(j.batches())
    with pytest.raises(ValueError, match="1 translations for 2 segments"):
        j.put(batch, [["▁EINS."]])


def test_the_limits_must_fit():
    with pytest.raises(ValueError):
        job("x", max_segment_tokens=300, max_batch_tokens=200)


@pytest.mark.parametrize(
    ("text", "cut"),
    [
        ("aaaa bbbb; cccc dddd", (10, 11)),  # the clause
        ("aaaa bbbb, cccc dddd", (10, 11)),  # the comma
        ("aaaa, bbbb cccc dddd eeee ffff gggg", (15, 16)),  # the comma is too far from the middle: a word
        ("aaaabbbbccccdddd", None),
    ],
)
def test_best_cut(text, cut):
    assert best_cut(text) == cut

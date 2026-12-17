import pytest

from translation_gateway.segment import split


def sentences(text):
    return [p.text for p in split(text) if p.translate]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hallo.",
        "Erster Absatz. Zweiter Satz!\n\nZweiter Absatz?\n",
        "\n\n  Eingerückt.\r\n\tTab.  \n\n\n",
        "- eins\n- zwei\n\n1. Punkt\n2) Punkt\n## Überschrift\n",
        "***\n---\n12345\n",
        "Ohne Satzende",
        "Zeile Trenner\fSeite",
    ],
)
def test_the_parts_give_back_the_text(text):
    assert "".join(p.text for p in split(text)) == text


def test_sentences():
    assert sentences("Hallo Welt. Wie geht es dir? Gut! Na… Und dann") == [
        "Hallo Welt.",
        "Wie geht es dir?",
        "Gut!",
        "Na…",
        "Und dann",
    ]


def test_white_space_between_sentences_is_kept():
    parts = split("Eins.   Zwei.")
    assert [(p.text, p.translate) for p in parts] == [("Eins.", True), ("   ", False), ("Zwei.", True)]


def test_paragraphs_and_line_breaks_are_kept():
    text = "Erster Absatz, erste Zeile.\nZweite Zeile.\n\nZweiter Absatz.\n\n\nDritter Absatz."
    parts = split(text)
    assert [p.text for p in parts if not p.translate] == ["\n", "\n\n", "\n\n\n"]
    assert sentences(text) == ["Erster Absatz, erste Zeile.", "Zweite Zeile.", "Zweiter Absatz.", "Dritter Absatz."]


@pytest.mark.parametrize(
    "text",
    [
        "Das gilt z. B. für Äpfel und Birnen.",
        "Das gilt z.B. für Äpfel, d.h. für Obst.",
        "Am 3. Oktober ist ein Feiertag.",
        "Dr. Müller und Prof. Schmidt kommen um 10 Uhr.",
        "Das Werk von J. S. Bach ist bekannt.",
        "Siehe Abs. 2 und Nr. 5 sowie vgl. Kap. 3 ff. Text.",
        "Es kostet ca. 5 Euro bzw. 6 Dollar.",
        "Wir sehen uns um 3.30 Uhr.",
        "Er sagte: »Komm her.« und ging.",
        "Die Datei heißt bericht.pdf und liegt auf www.example.org bereit.",
    ],
)
def test_no_cut_after_abbreviations_numbers_and_initials(text):
    assert sentences(text) == [text]


def test_quotes_and_brackets_close_a_sentence():
    assert sentences("Er sagte: „Ja.“ Dann ging er. (Das war gut.) Danach »Nein!« Ende.") == [
        "Er sagte: „Ja.“",
        "Dann ging er.",
        "(Das war gut.)",
        "Danach »Nein!«",
        "Ende.",
    ]


def test_a_lowercase_start_is_no_new_sentence():
    assert sentences("Es ist 5 Uhr. das ist spät.") == ["Es ist 5 Uhr. das ist spät."]


def test_list_markers_and_headings_are_kept():
    parts = split("- Erster Punkt.\n  * Zweiter Punkt\n3. Dritter Punkt\nb) Vierter\n## Titel")
    kept = [p.text for p in parts if not p.translate]
    assert kept == ["- ", "\n  * ", "\n3. ", "\nb) ", "\n## "]
    assert sentences("- Erster Punkt.\n## Titel") == ["Erster Punkt.", "Titel"]


def test_lines_without_letters_are_kept():
    text = "Ergebnis:\n12 345,67\n---\n:-)\n"
    assert sentences(text) == ["Ergebnis:"]


def test_a_sentence_over_several_lines_is_cut_at_the_line_break():
    assert sentences("Dieser Satz geht\nüber zwei Zeilen.") == ["Dieser Satz geht", "über zwei Zeilen."]

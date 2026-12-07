from rag.text_clean import clean_text


def test_strips_control_and_zero_width_characters():
    assert clean_text("hello​world\x00") == "helloworld"


def test_normalises_ligatures_and_whitespace():
    assert clean_text("the  ﬁnal   draft") == "the final draft"


def test_survives_lone_surrogates():
    assert clean_text("bad \ud835 pdf") == "bad pdf"


def test_non_string_input():
    assert clean_text(42) == "42"

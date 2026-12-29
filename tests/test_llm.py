from rag.llm import text_of


class Response:
    def __init__(self, content):
        self.content = content


def test_plain_string_content():
    assert text_of(Response("  hello  ")) == "hello"


def test_block_list_content():
    blocks = [{"type": "text", "text": "RETRIEVE"}]
    assert text_of(Response(blocks)) == "RETRIEVE"


def test_block_list_joins_text_and_skips_other_types():
    blocks = [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "part one "},
        {"type": "text", "text": "part two"},
    ]
    assert text_of(Response(blocks)) == "part one part two"


def test_objects_with_a_text_attribute():
    class Block:
        text = "from attribute"

    assert text_of(Response([Block()])) == "from attribute"


def test_bare_string_response():
    assert text_of("just text") == "just text"

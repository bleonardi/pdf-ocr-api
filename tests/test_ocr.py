from app.ocr import resolve_model, split_pages


def test_resolve_model_alias():
    assert resolve_model("balanced") == "claude-sonnet-5"
    assert resolve_model("fast") == "claude-haiku-4-5"
    assert resolve_model("quality") == "claude-opus-4-8"


def test_resolve_model_full_id_passthrough():
    assert resolve_model("claude-opus-4-8") == "claude-opus-4-8"


def test_resolve_model_unknown_raises():
    try:
        resolve_model("gpt-4")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_split_pages_with_markers():
    text = "--- page 1 ---\nHello\n--- page 2 ---\nWorld"
    pages = split_pages(text)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[0].text == "Hello"
    assert pages[1].page_number == 2
    assert pages[1].text == "World"


def test_split_pages_without_markers():
    pages = split_pages("just some text")
    assert len(pages) == 1
    assert pages[0].page_number == 1

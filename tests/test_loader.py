from data.loader import parse_lexicon_text


def test_basic_parsing():
    text = "cat = a small domesticated animal\ndog = a loyal domesticated animal"
    entries = parse_lexicon_text(text)
    words = {e.word: e.definition for e in entries}
    assert words["cat"] == "a small domesticated animal"
    assert words["dog"] == "a loyal domesticated animal"


def test_last_line_without_trailing_newline():
    text = "cat = a small domesticated animal\ndog = a loyal domesticated animal"
    assert not text.endswith("\n")
    entries = parse_lexicon_text(text)
    assert {e.word for e in entries} == {"cat", "dog"}


def test_means_corruption_is_repaired():
    text = "instrument = a tool or = used to perform an action\nmeans = the method, instrument, or way something is done"
    entries = parse_lexicon_text(text)
    words = {e.word: e.definition for e in entries}
    assert words["instrument"] == "a tool or means used to perform an action"


def test_multiple_means_corruptions_in_different_entries():
    text = (
        "medium = a = or channel through which something is transmitted\n"
        "means = the method, instrument, or way something is done\n"
        "solutions = answers or = of resolving problems\n"
    )
    entries = parse_lexicon_text(text)
    words = {e.word: e.definition for e in entries}
    assert words["medium"] == "a means or channel through which something is transmitted"
    assert words["solutions"] == "answers or means of resolving problems"


def test_glued_record_is_split_using_known_vocabulary():
    text = (
        "question = a request for information or inquiryquestions = multiple requests for information or inquiries\n"
        "questions = sentences or expressions used to seek information\n"
        "quick = moving or acting with speed\n"
    )
    entries = parse_lexicon_text(text)
    words = {e.word: e.definition for e in entries}
    # 'question' keeps its own clean definition (the trailing 'inquiry' from the glued run).
    assert words["question"] == "a request for information or inquiry"
    # 'questions' had two candidate definitions (one glued into 'question' line, one
    # standalone); first occurrence produced by the split wins per the documented policy.
    assert words["questions"] == "multiple requests for information or inquiries"
    assert "quick" in words


def test_tokens_only_contain_word_characters():
    text = "closed = having no openings; complete or finished"
    entries = parse_lexicon_text(text)
    entry = entries[0]
    assert entry.tokens == ("having", "no", "openings", "complete", "or", "finished")


def test_hyphenated_word_kept_as_single_token():
    text = "back-and-forth = movement or exchange alternately in opposite directions"
    entries = parse_lexicon_text(text)
    assert entries[0].word == "back-and-forth"


def test_apostrophe_normalized_in_definition():
    text = "air = the invisible mixture of gases forming Earth’s atmosphere"
    entries = parse_lexicon_text(text)
    assert "earth's" in entries[0].definition


def test_blank_lines_are_skipped():
    text = "cat = a small domesticated animal\n\n\ndog = a loyal domesticated animal\n"
    entries = parse_lexicon_text(text)
    assert len(entries) == 2


def test_line_without_delimiter_is_skipped_not_crashed():
    text = "cat = a small domesticated animal\nthis line is garbage\ndog = a loyal domesticated animal"
    entries = parse_lexicon_text(text)
    assert {e.word for e in entries} == {"cat", "dog"}


def test_duplicate_word_keeps_first_occurrence():
    text = "cat = first definition\ncat = second definition\n"
    entries = parse_lexicon_text(text)
    assert len(entries) == 1
    assert entries[0].definition == "first definition"


def test_unresolvable_embedded_equals_is_kept_not_dropped():
    # Neither corruption signature matches: no known-vocab glued suffix, and the
    # 'means' fix still leaves an '=' only if there were more than one stray '=' --
    # here we simulate an entry with an '=' that has no vocabulary-based resolution
    # for the glued-record path, so it should fall through to the means-fix path.
    text = "gadget = a small tool or = for a specific purpose\n"
    entries = parse_lexicon_text(text)
    assert entries[0].word == "gadget"
    assert "means" in entries[0].definition

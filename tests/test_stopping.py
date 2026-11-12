from alc.nestful.stopping import find_first_top_level, truncate_to_first_top_level, _top_level_array_complete


def test_text_after_closing_bracket_still_complete():
    assert _top_level_array_complete('[{"name":"a"}]\nuser: more text')


def test_prefill_plus_suffix():
    # the official path prefills "[" — the stopper must scan prefill + generated text
    suffix = '{"name": "a", "arguments": {"x": [1, 2]}, "label": "$var_1"}] trailing'
    assert not _top_level_array_complete(suffix)  # suffix alone has no top-level array
    assert _top_level_array_complete("[" + suffix)


def test_nested_and_strings_do_not_close_early():
    assert not _top_level_array_complete('[{"a": [1, 2]}, {"b": "]"}')
    assert find_first_top_level('[{"a": [1, 2]}, {"b": "]"}]') == (0, 27)


def test_objects():
    s = 'xx {"name":"f","arguments":{"a":{"b":1}},"label":"$var_1"}\nuser\n{"x":1}'
    span = find_first_top_level(s, "{")
    assert s[span[0]:span[1]].endswith('"$var_1"}')
    assert find_first_top_level('{"a": 1', "{") is None


def test_array_inside_object_is_not_top_level():
    assert not _top_level_array_complete('{"a": [1]}')
    assert _top_level_array_complete('{"a": [1]} [2]')


def test_truncate():
    assert truncate_to_first_top_level('[1, [2]] junk') == '[1, [2]]'
    assert truncate_to_first_top_level('[1, 2') == '[1, 2'

from alc.interfaces.policy import GenerationConfig, merge_gen_config
from alc.nestful.official_eval import DEFAULT_OFFICIAL_GEN
from alc.nestful.interactive import DEFAULT_INTERACTIVE_GEN


def test_override_keeps_untouched_defaults():
    g = merge_gen_config(DEFAULT_OFFICIAL_GEN, GenerationConfig(max_new_tokens=100))
    assert g.max_new_tokens == 100
    assert g.stop_on_complete_json_array is True  # was silently turned off before the fix


def test_explicit_value_equal_to_dataclass_default_still_overrides():
    g = merge_gen_config(DEFAULT_OFFICIAL_GEN, GenerationConfig(stop_on_complete_json_array=False))
    assert g.stop_on_complete_json_array is False


def test_dict_override_and_none():
    g = merge_gen_config(DEFAULT_INTERACTIVE_GEN, {"max_new_tokens": 128, "not_a_field": 1})
    assert g.max_new_tokens == 128 and g.stop_on_complete_json_object is True
    assert merge_gen_config(DEFAULT_INTERACTIVE_GEN, None).max_new_tokens == DEFAULT_INTERACTIVE_GEN["max_new_tokens"]

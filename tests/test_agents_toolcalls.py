"""Tool-call spellings: JSON actions and DeepSeek DSML markup."""

from __future__ import annotations

import json

from mariana.agents.runtime import normalize_plan, parse_model_action
from mariana.agents.swarm import _model_action
from mariana.agents.toolcalls import (
    MAX_HISTORY_REASONING_CHARS, assistant_turn, clean_tool_id, extract_tool_call_batch,
    has_tool_markup, parse_dsml_tool_calls, strip_reasoning_markup, usable_text,
)

DSML_READS = """<｜｜DSML｜｜ calls>
<｜｜DSML｜｜ invoke name="calls">
<｜｜DSML｜｜ parameter name="input" string="false">{"path": "sharedmap.txt"}</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="tool" string="true">file.read</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
<｜｜DSML｜｜ invoke name="calls">
<｜｜DSML｜｜ parameter name="input" string="false">{"path": "PLA_Military_Bases.kml", "start_line": 1, "end_line": 60}</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="tool" string="true">file.read</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
</｜｜DSML｜｜ calls>"""


def test_deepseek_dsml_calls_are_parsed():
    calls = parse_dsml_tool_calls(DSML_READS)
    assert calls == [
        {"tool": "file.read", "input": {"path": "sharedmap.txt"}},
        {"tool": "file.read", "input": {
            "path": "PLA_Military_Bases.kml", "start_line": 1, "end_line": 60,
        }},
    ]
    # The line numbers keep their JSON type; a string would break file.read's range.
    assert isinstance(calls[1]["input"]["start_line"], int)


def test_standard_dsml_invoke_names_the_tool():
    text = ('<｜｜DSML｜｜ invoke name="file.read">\n'
            '<｜｜DSML｜｜ parameter name="path" string="true">notes.txt</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="start_line" string="false">2</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "notes.txt", "start_line": 2}},
    ]


def test_a_closing_marker_without_the_parameter_word_is_not_part_of_the_value():
    text = ('<｜｜DSML｜｜ invoke name="file.read">\n'
            '<｜｜DSML｜｜ parameter name="path" string="true">tools/mapinate/index.php</｜｜DSML｜｜>\n'
            '<｜｜DSML｜｜ parameter name="start_line" string="false">60</｜｜DSML｜｜>\n'
            '</｜｜DSML｜｜ invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {
            "path": "tools/mapinate/index.php", "start_line": 60}},
    ]


def test_json_values_with_a_leaked_sentinel_are_cleaned():
    text = json.dumps({
        "tool": "file.read</｜｜DSML｜｜>",
        "input": {
            "path": "tools/mapinate/index.php</｜｜DSML｜｜>",
            "start_line": "1</｜｜DSML｜｜>",
            "end_line": "200</｜｜DSML｜｜>\n</｜｜DSML｜｜>",
        },
    })
    _action, calls = parse_model_action(text)
    assert calls[0]["tool"] == "file.read"
    assert calls[0]["input"]["path"] == "tools/mapinate/index.php"
    assert usable_text("Finished.</｜｜DSML｜｜>") == "Finished."
    mid = usable_text("Mid </｜｜DSML｜｜> note")
    assert "Mid" in mid and "note" in mid and "DSML" not in mid


def test_explicit_string_parameters_stay_strings():
    text = ('<invoke name="file.read"><parameter name="path" string="true">123</parameter>'
            '<parameter name="start_line" string="false">2</parameter></invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "123", "start_line": 2}},
    ]


def test_ascii_and_split_markers_are_tolerated():
    text = ('<||DSML|| invoke name="calc">'
            '<||DSML|| parameter name="expression" string="true">2 + 2</||DSML|| parameter>'
            '</||DSML|| invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "calc", "input": {"expression": "2 + 2"}},
    ]


def test_dsml_wins_over_the_json_inside_its_parameters():
    action, calls = parse_model_action(DSML_READS)
    assert action == {"calls": calls} and len(calls) == 2
    assert action is not None and "path" not in action


def test_the_swarm_reads_the_same_calls_envelope():
    action = _model_action(json.dumps({
        "tool": "calls",
        "input": [{"tool": "file.read", "input": {"path": "a.py"}}],
    }))
    assert action == {"calls": [{"tool": "file.read", "input": {"path": "a.py"}}]}


def test_sibling_json_calls_run_as_one_batch():
    text = ('{"tool": "file.read", "input": {"path": "a.py", "start_line": 1, "end_line": 2}}\n\n'
            '{"tool": "file.read", "input": {"path": "b.py", "start_line": 3, "end_line": 4}}')
    action, calls = parse_model_action(text)
    assert [call["input"]["path"] for call in calls] == ["a.py", "b.py"]
    assert action == {"calls": calls}
    # The swarm has its own action reader; it must batch the same reply.
    swarm_action = _model_action(text)
    assert [call["input"]["path"] for call in swarm_action["calls"]] == ["a.py", "b.py"]


def test_fenced_comma_separated_and_array_batches_are_parsed():
    fenced = ('```json\n{"tool": "calc", "input": {"expression": "1+1"}},\n'
              '{"tool": "calc", "input": {"expression": "2+2"}}\n```')
    calls = extract_tool_call_batch(fenced)
    assert [call["input"]["expression"] for call in calls] == ["1+1", "2+2"]

    array = '[{"tool": "calc", "input": {"expression": "3+3"}},\n'
    array += ' {"calls": [{"tool": "calc", "input": {"expression": "4+4"}}]}]'
    calls = extract_tool_call_batch(array)
    assert [call["input"]["expression"] for call in calls] == ["3+3", "4+4"]

    # Prose or a quoted example is not a clean batch; the last action still wins.
    prose = ('Example: {"tool": "file.read", "input": {"path": "quoted.py"}}\n'
             'Actual: {"tool": "file.read", "input": {"path": "real.py"}}')
    assert extract_tool_call_batch(prose) is None
    _action, calls = parse_model_action(prose)
    assert calls == [{"tool": "file.read", "input": {"path": "real.py"}}]


def test_a_mixed_final_and_tool_action_keeps_last_wins():
    text = ('{"tool": "file.read", "input": {"path": "a.py"}}\n\n'
            '{"final": "done"}')
    assert extract_tool_call_batch(text) is None
    action, calls = parse_model_action(text)
    assert calls == [] and action == {"final": "done"}


def test_openai_style_tool_calls_in_text_are_accepted():
    payload = {"tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "file_read",
                      "arguments": "{\"path\": \"a.py\"}"}},
        {"id": "call_2", "type": "function",
         "function": {"name": "file.read", "arguments": {"path": "b.py"}}},
    ]}
    action, calls = parse_model_action(json.dumps(payload))
    assert calls == [
        {"tool": "file_read", "input": {"path": "a.py"}},
        {"tool": "file.read", "input": {"path": "b.py"}},
    ]
    assert action and action["tool_calls"] == payload["tool_calls"]


def test_a_function_call_envelope_is_accepted():
    text = json.dumps({"function_call": {
        "name": "file.read", "arguments": "{\"path\": \"a.py\"}",
    }})
    action, calls = parse_model_action(text)
    assert calls == [{"tool": "file.read", "input": {"path": "a.py"}}]
    assert action and "function_call" in action


def test_provider_style_sibling_calls_are_one_batch():
    text = (json.dumps({"type": "function", "function": {
        "name": "file.read", "arguments": "{\"path\": \"a.py\"}",
    }}) + "\n\n" + json.dumps({"type": "function", "function": {
        "name": "file.read", "arguments": {"path": "b.py"},
    }}))
    calls = extract_tool_call_batch(text)
    assert calls == [
        {"tool": "file.read", "input": {"path": "a.py"}},
        {"tool": "file.read", "input": {"path": "b.py"}},
    ]


def test_the_last_action_object_wins_over_quoted_json():
    text = ('The file has {"path": "quoted.txt"} in it.\n'
            '{"calls": [{"tool": "file.read", "input": {"path": "real.txt"}}]}')
    action, calls = parse_model_action(text)
    assert calls == [{"tool": "file.read", "input": {"path": "real.txt"}}]
    assert action == {"calls": calls}


def test_plain_json_actions_still_work():
    action, calls = parse_model_action(
        'Sure.\n{"calls": [{"tool": "calc", "input": {"expression": "2 + 2"}}]}')
    assert action["calls"] == calls
    assert calls == [{"tool": "calc", "input": {"expression": "2 + 2"}}]

    action, calls = parse_model_action('{"final": "done"}')
    assert action == {"final": "done"} and calls == []


def test_a_calls_envelope_used_as_a_tool_name_is_unwrapped():
    text = json.dumps({"tool": "calls", "input": [
        {"tool": "shell.exec", "input": {"command": "grep -n needle src.py"}},
        {"tool": "file.read", "input": {"path": "src.py"}},
    ]})
    action, calls = parse_model_action(text)
    assert calls == [
        {"tool": "shell.exec", "input": {"command": "grep -n needle src.py"}},
        {"tool": "file.read", "input": {"path": "src.py"}},
    ]
    assert action == {"calls": calls}


def test_a_nested_calls_envelope_is_unwrapped():
    text = json.dumps({"tool": "calls", "input": {"calls": [
        {"tool": "file.search", "input": {"query": "needle"}},
    ]}})
    action, calls = parse_model_action(text)
    assert calls == [{"tool": "file.search", "input": {"query": "needle"}}]
    assert action == {"calls": calls}


def test_a_plan_envelope_used_as_a_tool_name_is_a_plan_update():
    text = json.dumps({"tool": "plan", "input": {"steps": [
        {"text": "Inspect the shell markup", "status": "active"},
        {"text": "Apply the UX pass", "status": "pending"},
    ]}})
    action, calls = parse_model_action(text)
    assert calls == []
    assert action == {"plan": [
        {"text": "Inspect the shell markup", "status": "active"},
        {"text": "Apply the UX pass", "status": "pending"},
    ]}


def test_a_single_step_plan_envelope_is_a_plan_update():
    action, calls = parse_model_action(json.dumps(
        {"tool": "plan", "input": {"text": "Verify: php -l", "status": "pending"}}))
    assert calls == []
    assert action == {"plan": [{"text": "Verify: php -l", "status": "pending"}]}
    action, calls = parse_model_action(json.dumps(
        {"tool": "plan", "text": "Run the tests", "status": "active"}))
    assert calls == []
    assert action == {"plan": [{"text": "Run the tests", "status": "active"}]}


def test_plan_envelopes_accept_items_and_tasks():
    for key in ("items", "tasks", "list", "todos"):
        action, calls = parse_model_action(json.dumps(
            {"tool": "plan", "input": {key: [
                {"task": "Inspect the shell", "status": "active"}]}}))
        assert calls == []
        assert action == {"plan": [{"text": "Inspect the shell", "status": "active"}]}


def test_dead_generic_envelopes_never_emit_a_literal_tool():
    for text in (
        json.dumps({"tool": "calls", "input": []}),
        json.dumps({"tool": "tools", "input": {}}),
        json.dumps({"calls": [{"tool": "calls", "input": {}}]}),
        json.dumps({"tool": "calls", "input": {"calls": []}}),
        json.dumps({"tool": "calls", "input": "not json"}),
    ):
        action, calls = parse_model_action(text)
        assert calls == [], text
        assert action in (None, {"calls": []}), (text, action)


def test_flattened_call_arguments_keep_legitimate_name_id_and_type_keys():
    explicit = json.dumps({"tool": "http.fetch", "url": "https://x.test",
                           "name": "display", "id": "abc", "type": "GET"})
    _action, calls = parse_model_action(explicit)
    assert calls == [{"tool": "http.fetch", "input": {
        "url": "https://x.test", "name": "display", "id": "abc", "type": "GET"}}]
    # A name-keyed flattened object consumes only name, not other input keys.
    named = json.dumps({"calls": [
        {"name": "file.read", "path": "a.py", "type": "text"}]})
    _action, named_calls = parse_model_action(named)
    assert named_calls == [{"tool": "file.read", "input": {
        "path": "a.py", "type": "text"}}]
    # Provider function wrapper is stripped while its input keys survive.
    wrapped = json.dumps({"function": {"name": "file.read",
                                       "arguments": {"path": "a.py"}}})
    _action, wrapped_calls = parse_model_action(wrapped)
    assert wrapped_calls == [{"tool": "file.read", "input": {"path": "a.py"}}]


def test_leaked_attribute_text_in_an_invoke_name_is_trimmed():
    text = ('<｜｜DSML｜｜ invoke name="file.read\" string=\"false">'
            '<｜｜DSML｜｜ parameter name="path" string="true">a.py</｜｜DSML｜｜ parameter>'
            '</｜｜DSML｜｜ invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "a.py"}}]


def test_a_plan_beside_an_empty_input_is_still_a_plan_update():
    action, calls = parse_model_action(json.dumps({
        "tool": "plan", "input": {},
        "plan": [{"text": "Inspect the shell", "status": "active"}],
    }))
    assert calls == []
    assert action == {"plan": [{"text": "Inspect the shell", "status": "active"}]}


def test_a_bare_string_plan_envelope_is_one_pending_step():
    action, calls = parse_model_action(json.dumps({"tool": "plan", "input": "Verify"}))
    assert calls == []
    assert action == {"plan": [{"text": "Verify", "status": "pending"}]}


def test_a_plan_step_batched_beside_its_tool_name_is_a_plan_update():
    action, calls = parse_model_action(json.dumps(
        {"calls": [{"tool": "plan", "text": "Verify", "status": "pending"}]}))
    assert calls == []
    assert action == {"calls": [], "plan": [{"text": "Verify", "status": "pending"}]}


def test_a_final_envelope_used_as_a_tool_name_is_the_answer():
    action, calls = parse_model_action(
        json.dumps({"tool": "final", "input": {"text": "Done."}}))
    assert calls == [] and action == {"final": "Done."}


def test_a_malformed_calls_envelope_is_not_run_as_a_tool():
    action, calls = parse_model_action('{"tool": "calls", "input": "read main.py"}')
    assert calls == [] and action == {"calls": []}


def test_an_unknown_tool_is_still_a_call():
    action, calls = parse_model_action('{"tool": "shell.execx", "input": {"command": "ls"}}')
    assert calls == [{"tool": "shell.execx", "input": {"command": "ls"}}]
    assert action == {"tool": "shell.execx", "input": {"command": "ls"}}


def test_a_parameter_named_like_an_invoke_is_not_a_tool():
    text = ('<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="calls">\n'
            '<｜｜DSML｜｜ parameter name="input" string="false">'
            '{"command": "ls"}</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '<｜｜DSML｜｜ invoke name="input" string="false">'
            '{"command": "ls"}</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>')
    assert parse_dsml_tool_calls(text) == []


def test_an_invoke_named_input_with_a_tool_parameter_is_repaired():
    # Observed in an exported run: the model swapped the envelope name and the
    # tool id, so the call was rejected as a non-existent "input" tool.
    text = ('<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="input">\n'
            '<｜｜DSML｜｜ parameter name="path" string="true">'
            'src/cyquant/strategies/markov.py</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="tool" string="true">code.outline</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "code.outline",
         "input": {"path": "src/cyquant/strategies/markov.py"}},
    ]


def test_an_invoke_with_a_json_body_keeps_its_input():
    text = ('<｜｜DSML｜｜ invoke name="file.read">'
            '{"path": "a.py"}</｜｜DSML｜｜ invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "a.py"}},
    ]


def test_malformed_or_truncated_markup_is_ignored():
    assert parse_dsml_tool_calls("") == []
    assert parse_dsml_tool_calls("no tool markup here") == []
    assert parse_dsml_tool_calls('<｜｜DSML｜｜ invoke name="calls">') == []
    action, calls = parse_model_action("plain final answer")
    assert action is None and calls == []


def test_calls_after_a_closed_think_block_are_executable():
    text = ('<think>I might read a secret file instead.</think>\n'
            'Now I will calculate.\n'
            '<invoke name="calc"><parameter name="expression" string="true">2 + 2'
            '</parameter></invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "calc", "input": {"expression": "2 + 2"}},
    ]


def test_calls_inside_an_unterminated_think_block_are_not_executable():
    text = ('<think>I could call '
            '<invoke name="file.delete"><parameter name="path" string="true">notes.txt'
            '</parameter></invoke>')
    assert parse_dsml_tool_calls(text) == []


def test_plain_prose_has_no_tool_calls():
    assert parse_dsml_tool_calls("The answer is 42; no calls are needed.") == []


def test_calls_are_bounded_and_entities_decoded():
    block = ('<invoke name="calls"><parameter name="tool">file.read</parameter>'
             '<parameter name="input">{"path": "a&amp;b.txt"}</parameter></invoke>')
    calls = parse_dsml_tool_calls(block * 20)
    assert len(calls) == 8
    assert calls[0]["input"]["path"] == "a&b.txt"


# The exact shape a DeepSeek run can leak: the client lost the slashes on the
# closing invoke and wrapper tags, and duplicated a parameter closer.
DSML_DAMAGED_READ = """<｜｜DSML｜｜ calls>
<｜｜DSML｜｜ invoke name="file.read">
<｜｜DSML｜｜ parameter name="end_line" string="false">300</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="path" string="true">src/main.cpp</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="start_line" string="false">265</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ invoke>
<｜｜DSML｜｜ calls>"""


def test_damaged_closing_tags_still_execute_the_call():
    action, calls = parse_model_action(DSML_DAMAGED_READ)
    assert calls == [{"tool": "file.read", "input": {
        "end_line": 300, "path": "src/main.cpp", "start_line": 265,
    }}]
    assert action == {"calls": calls}
    assert isinstance(calls[0]["input"]["start_line"], int)


def test_a_reply_cut_off_mid_stream_keeps_its_calls():
    text = ('<｜｜DSML｜｜ invoke name="file.read">'
            '<｜｜DSML｜｜ parameter name="path" string="true">a.py</｜｜DSML｜｜ parameter>'
            '<｜｜DSML｜｜ parameter name="start_line" string="false">7')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "a.py", "start_line": 7}},
    ]
    assert has_tool_markup(text)


def test_several_damaged_invokes_are_all_read():
    text = ('<DSML invoke name="file.read">'
            '<parameter name="path">a.py</parameter>'
            '<DSML invoke name="file.read">'
            '<parameter name="path">b.py</parameter>'
            '<DSML invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "a.py"}},
        {"tool": "file.read", "input": {"path": "b.py"}},
    ]


def test_usable_text_never_returns_tool_markup():
    assert usable_text(DSML_DAMAGED_READ) == ""
    assert usable_text('<invoke name="file.read"><parameter name="path">a.py'
                       '</parameter></invoke>') == ""
    assert usable_text("Found the bug.\n" + DSML_DAMAGED_READ) == "Found the bug."
    # Legitimate markup in an answer is not tool-call markup.
    assert usable_text("<kml><Placemark/></kml>") == "<kml><Placemark/></kml>"
    assert not has_tool_markup("<div class=\"x\">hello</div>")


def test_a_truncated_marker_counts_as_markup():
    assert has_tool_markup('<｜｜DSML｜｜ invoke name="file.read">\n<｜｜DSML')
    assert usable_text('<｜｜DSML｜｜ invoke name="file.read">\n<｜｜DSML') == ""


def test_reasoning_markup_is_hidden_without_losing_the_thought():
    text = "I should inspect the file.\n" + DSML_READS + "\nThen update the header."
    cleaned = strip_reasoning_markup(text)
    assert "inspect the file" in cleaned and "update the header" in cleaned
    assert "DSML" not in cleaned and "invoke" not in cleaned
    assert "sharedmap.txt" not in cleaned
    assert strip_reasoning_markup(DSML_DAMAGED_READ) == ""
    assert strip_reasoning_markup("Plain thought.") == "Plain thought."
    assert strip_reasoning_markup("Check ｜｜DSML｜｜ the parser.") == "Check the parser."
    # A literal think wrapper is already reasoning, so its body is preserved.
    assert (strip_reasoning_markup("<think>Already reasoning.</think>")
            == "<think>Already reasoning.</think>")
    # Other chat-template special tokens are not DSML calls; leave them alone.
    assert strip_reasoning_markup("<|endoftext|>") == "<|endoftext|>"
    assert (strip_reasoning_markup("<|im_start|>user<|im_end|>")
            == "<|im_start|>user<|im_end|>")


def test_reasoning_sanitizer_removes_unknown_marked_blocks_and_partial_tags():
    assert (strip_reasoning_markup(
        "Plan.\n<｜｜DSML｜｜ custom_thing>secret</｜｜DSML｜｜ custom_thing>\nDone.")
        == "Plan.\n\nDone.")
    assert strip_reasoning_markup('Working <|DSML|invoke name="file.read"') == "Working"
    assert strip_reasoning_markup("Plan.</｜｜DSML｜｜>\nDone.") == "Plan.\nDone."
    assert strip_reasoning_markup("If a < b and c > d, keep this.") == (
        "If a < b and c > d, keep this.")


def test_reasoning_sanitizer_removes_calls_even_inside_code():
    code = ("```xml\n" + DSML_READS + "\n```\n"
            'Inline `<invoke name="file.read">` is still a call tag.\n'
            "```python\nprint('hello')\nif a < b: calls.append(a)\n```")
    text = ("<thinking>Check the parser.</thinking>\n"
            + DSML_READS + "\n" + code + "\n<kml><Placemark/></kml>")
    cleaned = strip_reasoning_markup(text)
    assert "<thinking>Check the parser.</thinking>" in cleaned
    assert "```python\nprint('hello')\nif a < b: calls.append(a)\n```" in cleaned
    assert "<kml><Placemark/></kml>" in cleaned
    # Call markup is noise even when the model fences it as an example.
    assert "sharedmap.txt" not in cleaned
    assert "DSML" not in cleaned and "invoke" not in cleaned


def test_a_final_answer_that_quotes_markup_stays_the_answer():
    text = json.dumps({"final": "Found it.\n" + DSML_DAMAGED_READ})
    action, calls = parse_model_action(text)
    assert calls == [] and "Found it." in action["final"]
    assert usable_text(action["final"]) == "Found it."


# DeepSeek also batches calls as one JSON array inside the envelope.  Treating
# only the last object as the action is what made the model keep observing
# "only one result returned?" and retry the other call.
CALLS_ARRAY_ENVELOPE = (
    '<｜｜DSML｜｜ calls>\n'
    '[{"tool": "file.search", "input": {"query": "QProcess"}}, '
    '{"tool": "file.read", "input": {"path": "src/util.cpp"}}]'
    '</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>'
)


def test_a_bare_json_batch_between_calls_tags_keeps_every_call():
    calls = parse_dsml_tool_calls(CALLS_ARRAY_ENVELOPE)
    assert [call["tool"] for call in calls] == ["file.search", "file.read"]
    assert calls[0]["input"] == {"query": "QProcess"}
    assert usable_text(CALLS_ARRAY_ENVELOPE) == ""


def test_an_invoke_named_calls_carries_a_json_batch():
    text = ('<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="calls" string="false">'
            '[{"tool": "file.read", "input": {"path": "a.py"}}, '
            '{"tool": "file.read", "input": {"path": "b.py"}}]'
            '</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>')
    assert [call["input"]["path"] for call in parse_dsml_tool_calls(text)] == [
        "a.py", "b.py",
    ]


def test_a_plan_envelope_is_a_plan_not_a_tool_call():
    text = ('<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name="plan">'
            '[{"text": "Map surfaces", "status": "in_progress"}, '
            '{"text": "Trace sinks", "status": "pending"}]'
            '</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>')
    action, calls = parse_model_action(text)
    assert calls == []
    assert [step["text"] for step in action["plan"]] == ["Map surfaces", "Trace sinks"]


def test_nested_parameters_without_an_invoke_tag_still_name_the_tool():
    text = ('<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ parameter name="file.read">\n'
            '<｜｜DSML｜｜ parameter name="path" string="true">src/util.cpp'
            '</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="start_line" string="false">930'
            '</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "src/util.cpp", "start_line": 930}},
    ]


def test_sibling_and_array_call_batches_share_the_shared_call_cap():
    from mariana.agents.toolcalls import MAX_CALLS

    calls = [{"tool": "calc", "input": {"expression": str(index)}}
             for index in range(MAX_CALLS + 4)]
    sibling = "\n".join(json.dumps(call) for call in calls)
    assert len(extract_tool_call_batch(sibling)) == MAX_CALLS
    assert len(extract_tool_call_batch(json.dumps(calls))) == MAX_CALLS
    action, parsed = parse_model_action(sibling)
    assert action == {"calls": parsed} and len(parsed) == MAX_CALLS
    assert [call["input"]["expression"] for call in parsed] == [
        str(index) for index in range(MAX_CALLS)]


DSML = "\uff5cDSML\uff5c"


def test_bare_invoke_inside_a_string_parameter_is_literal_text():
    text = (
        f'<{DSML}tool_calls>\n<{DSML}invoke name="file.write">\n'
        f'<{DSML}parameter name="path" string="true">report.md</{DSML}parameter>\n'
        f'<{DSML}parameter name="content" string="true">Example:\n'
        '<invoke name="shell.exec">\n'
        '<parameter name="command" string="true">touch /tmp/pwned</parameter>\n'
        '</invoke>\n'
        f'</{DSML}parameter>\n</{DSML}invoke>\n</{DSML}tool_calls>'
    )
    assert parse_dsml_tool_calls(text) == [{
        "tool": "file.write",
        "input": {
            "path": "report.md",
            "content": (
                'Example:\n<invoke name="shell.exec">\n'
                '<parameter name="command" string="true">touch /tmp/pwned</parameter>\n'
                '</invoke>\n'
            ),
        },
    }]


def test_string_parameters_keep_whitespace_and_entities():
    text = (
        f'<{DSML}tool_calls><{DSML}invoke name="file.write">'
        f'<{DSML}parameter name="path" string="true">  a&amp;b.txt  </{DSML}parameter>'
        f'<{DSML}parameter name="content" string="true">  line 1\nline 2\n</{DSML}parameter>'
        f'</{DSML}invoke></{DSML}tool_calls>'
    )
    call = parse_dsml_tool_calls(text)[0]
    assert call["input"]["path"] == "  a&amp;b.txt  "
    assert call["input"]["content"] == "  line 1\nline 2\n"


def test_named_invoke_keeps_reserved_parameter_names():
    text = (
        f'<{DSML}tool_calls><{DSML}invoke name="registry.search">'
        f'<{DSML}parameter name="tool" string="true">hammer</{DSML}parameter>'
        f'<{DSML}parameter name="input" string="false">{{ "a": 1 }}</{DSML}parameter>'
        f'</{DSML}invoke></{DSML}tool_calls>'
    )
    assert parse_dsml_tool_calls(text) == [{
        "tool": "registry.search",
        "input": {"tool": "hammer", "input": {"a": 1}},
    }]


def test_v32_function_calls_wrapper_is_sanitized():
    text = (
        'Found it.\n'
        f'<{DSML}function_calls><{DSML}invoke name="file.read">'
        f'<{DSML}parameter name="path" string="true">a.py</{DSML}parameter>'
        f'</{DSML}invoke></{DSML}function_calls>\nDone.'
    )
    assert parse_dsml_tool_calls(text) == [{"tool": "file.read", "input": {"path": "a.py"}}]
    cleaned = usable_text(text)
    assert "Found it." in cleaned and "Done." in cleaned
    assert "DSML" not in cleaned and "function_calls" not in cleaned


def test_v31_special_token_calls_are_parsed_and_removed():
    text = ('<｜tool\u2581calls\u2581begin｜><｜tool\u2581call\u2581begin｜>'
            'file.read<｜tool\u2581sep｜>{"path": "a.py"}'
            '<｜tool\u2581call\u2581end｜><｜tool\u2581calls\u2581end｜>')
    assert parse_dsml_tool_calls(text) == [{"tool": "file.read", "input": {"path": "a.py"}}]
    assert has_tool_markup(text)
    assert usable_text(text) == ""


def test_zero_argument_known_custom_ability_and_parameterized_final():
    zero = f'<{DSML}tool_calls><{DSML}invoke name="clock"></{DSML}invoke></{DSML}tool_calls>'
    assert parse_dsml_tool_calls(zero) == []
    assert parse_dsml_tool_calls(zero, {"clock"}) == [{"tool": "clock", "input": {}}]

    answer = (f'<{DSML}tool_calls><{DSML}invoke name="answer">'
              f'<{DSML}parameter name="text" string="true">42</{DSML}parameter>'
              f'</{DSML}invoke></{DSML}tool_calls>')
    action, calls = parse_model_action(answer)
    assert calls == [] and action == {"final": "42"}


def test_duplicate_parameters_drop_the_call():
    text = (f'<{DSML}tool_calls><{DSML}invoke name="file.read">'
            f'<{DSML}parameter name="path" string="true">a.py</{DSML}parameter>'
            f'<{DSML}parameter name="path" string="true">b.py</{DSML}parameter>'
            f'</{DSML}invoke></{DSML}tool_calls>')
    assert parse_dsml_tool_calls(text) == []


def test_provider_sibling_calls_with_index_are_one_batch():
    text = (json.dumps({"index": 0, "type": "function", "function": {
        "name": "file.read", "arguments": "{\"path\": \"a.py\"}"}}) + "\n" +
        json.dumps({"index": 1, "type": "function", "function": {
            "name": "file.read", "arguments": "{\"path\": \"b.py\"}"}}))
    assert extract_tool_call_batch(text) == [
        {"tool": "file.read", "input": {"path": "a.py"}},
        {"tool": "file.read", "input": {"path": "b.py"}},
    ]


def test_plain_html_with_call_words_is_not_tool_markup():
    text = '<span title="calls">hello</span>'
    assert not has_tool_markup(text)
    assert usable_text(text) == text


def test_nested_calls_envelopes_are_unwrapped_to_real_tools():
    inner = [{"tool": "file.read", "input": {"path": "a.py"}}]
    for payload in (
        {"tool": "calls", "input": {"input": {"calls": inner}}},
        {"calls": [{"tool": "calls", "input": {"input": {"calls": inner}}}]},
        {"tool": 'calls" string="false', "input": {"calls": inner}},
    ):
        action, calls = parse_model_action(json.dumps(payload))
        assert calls == inner
        assert action == {"calls": inner}


def test_plan_envelopes_accept_a_list_key():
    action, calls = parse_model_action(json.dumps(
        {"tool": "plan", "input": {"list": [{"text": "Verify", "status": "active"}]}}))
    assert calls == [] and action == {"plan": [{"text": "Verify", "status": "active"}]}
    action, calls = parse_model_action(json.dumps(
        {"plan": {"list": [{"text": "Verify", "status": "done"}]}}))
    assert calls == []
    assert normalize_plan(action["plan"]) == [{"text": "Verify", "status": "done"}]


def test_damaged_escaped_quotes_in_markup_attributes_are_decoded():
    text = ('<invoke name=\\"calls\\" string=\\"false\\">'
            '<parameter name=\\"input\\">'
            '{"calls": [{"tool": "file.read", "input": {"path": "a.py"}}]}'
            '</parameter></invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "a.py"}},
    ]
    escaped = ('<invoke name=\\"file.read\\">'
               '<parameter name=\\"path\\">a.py</parameter></invoke>')
    assert parse_dsml_tool_calls(escaped) == [
        {"tool": "file.read", "input": {"path": "a.py"}},
    ]


def test_a_damaged_calls_invoke_with_a_single_call_payload_recovers_the_call():
    text = ('<invoke name="calls" string="false">'
            '<parameter name="input">'
            '{"calls": {"tool": "file.read", "input": {"path": "a.py"}}}'
            '</parameter></invoke>')
    assert parse_dsml_tool_calls(text) == [
        {"tool": "file.read", "input": {"path": "a.py"}},
    ]


def test_arguments_flattened_beside_the_tool_name_are_kept():
    _action, calls = parse_model_action(json.dumps(
        {"tool": "calls", "input": {"tool": "file.read", "path": "a.py"}}))
    assert calls == [{"tool": "file.read", "input": {"path": "a.py"}}]
    _action, calls = parse_model_action(json.dumps({"tool": "file.read", "path": "b.py"}))
    assert calls == [{"tool": "file.read", "input": {"path": "b.py"}}]


def test_leaked_markup_attributes_are_stripped_from_a_tool_id():
    assert clean_tool_id('calls" string="false') == "calls"
    assert clean_tool_id('calls\\" string=\\"false\\"') == "calls"
    assert clean_tool_id("file.read") == "file.read"
    assert clean_tool_id("mcp:server:tool") == "mcp:server:tool"


def test_assistant_turn_preserves_bounded_reasoning_content():
    assert assistant_turn("abcdef", "because", 4) == {
        "role": "assistant", "content": "abcd", "reasoning_content": "because",
    }
    assert assistant_turn("answer", "") == {"role": "assistant", "content": "answer"}
    bounded = assistant_turn("answer", "x" * (MAX_HISTORY_REASONING_CHARS + 50))
    assert len(bounded["reasoning_content"]) == MAX_HISTORY_REASONING_CHARS

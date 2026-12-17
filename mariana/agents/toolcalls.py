"""Read tool-call spellings that models emit as text.

Mariana's agent loops ask models for one JSON action per turn (``{"tool": ...}``
or ``{"calls": [...]}``), which works with every backend.  Some chat templates
ignore that instruction and emit their native markup instead; DeepSeek V4, for
example, writes

    <｜｜DSML｜｜ invoke name="file.read">
    <｜｜DSML｜｜ parameter name="path" string="true">notes.txt</｜｜DSML｜｜ parameter>
    </｜｜DSML｜｜ invoke>

Both the standard shape and the ``invoke name="calls"`` shape (where the tool
and its input are parameters) are accepted and reduced to the same canonical
``{"tool": id, "input": {...}}`` calls.  Values keep their JSON types, so a
line number stays an integer.

Real replies are often damaged: a run that hits its output budget loses the
last closing tag, and some clients rewrite ``</invoke>`` as ``<invoke>``.  The
scanner therefore tolerates missing slashes, duplicated closers, unclosed
blocks, and marker variants, so a call still executes instead of being shown to
the user as a final answer.  :func:`usable_text` is the counterpart for the
answer path: it returns prose without markup, never markup itself.
"""

from __future__ import annotations

import html
import json
import re
from typing import NamedTuple

MAX_CALLS = 8
# ``length`` is the OpenAI/Anthropic token-limit reason; some compatible servers
# send ``max_tokens`` instead.  Both mean the same thing.
LENGTH_FINISH_REASONS = frozenset({"length", "max_tokens"})

_CALL_TAGS = frozenset({"invoke", "tool_call", "function_call"})
_WRAPPERS = frozenset({"calls", "tool_calls", "function_calls"})
_FINAL_INVOKES = frozenset({"final", "answer", "result", "summary"})
_GENERIC_INVOKES = frozenset({
    "call", "calls", "function", "function_call", "invoke", "tool_call", "tool_calls",
})
# An invoke can also be named after an envelope key when the model swaps the
# name and the ``tool`` parameter (``<invoke name="input">`` with
# ``<parameter name="tool">file.read</parameter>``).  It is generic only while
# that parameter is present, so a custom ability may still be called ``input``.
_DAMAGED_ENVELOPE_INVOKES = frozenset({"input", "arguments", "args"})
ACTION_KEYS = frozenset({
    "tool", "calls", "tools", "tool_calls", "function_call", "final", "plan", "say",
    "memory", "actions",
})

# A tag name may sit behind a chat-template marker ("<｜｜DSML｜｜ invoke") or a
# namespace ("<antml:invoke").  The keyword must be the tag name itself: a
# generic prefix would also match ordinary HTML such as
# ``<span title="calls">`` and could erase a legitimate answer.
_DSML_MARKER = r"(?:[|｜]{1,2}\s*DSML\s*[|｜]{1,2}|DSML)"
_TAG = re.compile(
    r"<\s*(?P<slash>/?)\s*"
    rf"(?:(?P<marker>{_DSML_MARKER})\s*)?"
    r"(?:(?P<namespace>[A-Za-z_][\w.-]*):)?"
    r"(?P<kind>function_calls|function_call|tool_calls|tool_call|invoke|parameter|calls)\b"
    r"(?P<attrs>[^<>]*)>",
    re.IGNORECASE,
)
# A DSML-marked tag whose element name is unknown is still protocol noise.  The
# parser only needs known kinds, but a thought row must not display the rest.
_MARKED_TAG = re.compile(
    rf"<\s*/?\s*{_DSML_MARKER}[^<>]*>", re.IGNORECASE)
_MARKED_BLOCK = re.compile(
    rf"<\s*{_DSML_MARKER}[^<>]*>.*?<\s*/\s*{_DSML_MARKER}[^<>]*>",
    re.IGNORECASE | re.DOTALL)
_MARKED_OPEN = re.compile(
    rf"<\s*{_DSML_MARKER}[^<>]*>.*$", re.IGNORECASE | re.DOTALL)
# DeepSeek V3.1 predates DSML and uses dedicated special tokens.  It is not part
# of the current format, but local open-weight deployments still emit it; parse
# it instead of silently erasing the block from the answer.
_V31_BLOCK = re.compile(
    r"<｜tool\u2581calls\u2581begin｜>(?P<body>.*?)(?:<｜tool\u2581calls\u2581end｜>|$)",
    re.DOTALL)
_V31_CALL = re.compile(
    r"<｜tool\u2581call\u2581begin｜>\s*(?P<name>[^<｜\s]+?)\s*"
    r"<｜tool\u2581sep｜>(?P<args>.*?)(?=<｜tool\u2581call\u2581end｜>|$)",
    re.DOTALL)
_V31_TOKEN = re.compile(r"<｜tool\u2581(?:calls|call|sep)\u2581(?:begin|end)｜>")
_THINK = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.IGNORECASE | re.DOTALL)
_ATTRIBUTE_KEY = re.compile(r"([A-Za-z_][\w:.-]*)\s*=\s*")
# A bare ``</｜｜DSML｜｜>`` closer can lose the ``parameter`` word while the
# payload itself is intact.  It still ends the current parameter value.
_BARE_DSML_CLOSER = re.compile(
    r"<\s*/\s*(?:[｜|]{2}\s*)?DSML(?:[｜|]{2})?\s*>", re.IGNORECASE)
# A marker or tag cut off mid-stream has no closing ">"; it is still markup.
_TRUNCATED_TAG = re.compile(r"<[^<>]{0,80}(?:dsml|invoke|parameter)[^<>]{0,80}$",
                            re.IGNORECASE)
_DSML_FRAGMENT = re.compile(r"<\s*[^<>]{0,40}dsml", re.IGNORECASE)
# Chat templates sometimes leave the sentinel in the payload itself, including
# when the ``parameter`` word is lost: ``</｜｜DSML｜｜>`` or
# ``｜｜DSML｜｜ parameter>``.  Only strip a trailing fragment, so file content
# that merely mentions the marker is not rewritten.
_DSML_RESIDUE = re.compile(
    r"(?:\s*(?:<\s*/?\s*)?[｜|]{2}\s*DSML\s*[｜|]{2}\s*(?:parameter\s*)?[<>/]*)+$",
    re.IGNORECASE | re.MULTILINE,
)
# A marker without tag syntax is still protocol noise in a thought row.
_DSML_MARKER_TOKEN = re.compile(
    r"[ \t]*[|｜]{1,2}[ \t]*DSML[ \t]*[|｜]{1,2}[ \t]*", re.IGNORECASE)
# A code span may quote the model's own call envelope.  Such a span is protocol
# noise, not a code example, so it is removed whole before the tag stripper can
# open an unclosed span and swallow the prose that follows.  Other code is
# protected while tags are removed, then restored unchanged.
_REASONING_CODE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
_REASONING_CODE_TOKEN = "\x00REASONING_CODE_{}\x00"
_REASONING_CODE_TOKEN_PATTERN = re.compile(r"\x00REASONING_CODE_(\d+)\x00")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_BLANK_LINES = re.compile(r"\n{3,}")
_THINK_OPEN = re.compile(r"<think\b", re.IGNORECASE)
_CALL_OBJECT_KEYS = frozenset({
    "tool", "input", "arguments", "args", "name", "id", "type", "function", "index",
})
_WRAPPER_OBJECT_KEYS = frozenset({"calls", "tools", "tool_calls"})


def clean_tool_text(value) -> str:
    """Remove leaked chat-template sentinels from one string value."""
    text = str(value or "")
    if not text or "dsml" not in text.lower():
        return text
    return _DSML_RESIDUE.sub("", text)


def clean_tool_value(value):
    """Recursively remove leaked sentinels from JSON-like tool input."""
    if isinstance(value, str):
        return clean_tool_text(value)
    if isinstance(value, list):
        return [clean_tool_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clean_tool_value(item) for item in value)
    if isinstance(value, dict):
        return {clean_tool_text(str(key)): clean_tool_value(item)
                for key, item in value.items()}
    return value


_LEAKED_ID_ATTRIBUTE = re.compile(
    r"""\s+[A-Za-z_][\w:.-]*\s*=\s*(?:\\?["'][^"']*\\?["']|\S+)""")
_ID_BREAK = re.compile(r"""[\s\\"']""")


def clean_tool_id(value) -> str:
    """A tool id with leaked markup attributes or quote fragments removed.

    A model copying a damaged ``<invoke name="calls" string="false">`` can put
    the attribute tail into the id itself (``calls" string="false``).  Tool
    ids never contain whitespace or quote characters, so the id ends at the
    first one and a leaked ``key=value`` tail is discarded whole.
    """
    text = clean_tool_text(value or "").strip()
    if not text:
        return ""
    if "=" in text:
        text = _LEAKED_ID_ATTRIBUTE.sub("", text)
    cut = _ID_BREAK.search(text)
    if cut:
        text = text[:cut.start()]
    return text.strip()[:200]


class _Tag(NamedTuple):
    kind: str
    closing: bool
    self_closing: bool
    attributes: dict[str, str]
    start: int
    end: int
    marked: bool = False

    @property
    def name(self) -> str:
        return clean_tool_id(self.attributes.get("name", ""))


def _read_attribute_value(text: str, pos: int) -> tuple[str, int]:
    """One attribute value and the position after it.

    Quoted values may be written with backslash-escaped delimiters
    (``name=\\"calls\\"``) by clients that JSON-escaped the markup twice; the
    escaped quote is still the delimiter, not part of the value.
    """
    length = len(text)
    escaped = (pos < length and text[pos] == "\\"
               and pos + 1 < length and text[pos + 1] in "\"'")
    if escaped:
        pos += 1
    if pos < length and text[pos] in "\"'":
        quote = text[pos]
        pos += 1
        if escaped:
            closer = "\\" + quote
            end = text.find(closer, pos)
            if end >= 0:
                return text[pos:end], end + len(closer)
            end = text.find(quote, pos)
            if end < 0:
                return text[pos:], length
            return text[pos:end], end + 1
        chars: list[str] = []
        while pos < length:
            char = text[pos]
            if char == "\\" and pos + 1 < length and text[pos + 1] in (quote, "\\"):
                chars.append(text[pos + 1])
                pos += 2
                continue
            if char == quote:
                pos += 1
                break
            chars.append(char)
            pos += 1
        return "".join(chars), pos
    start = pos
    while (pos < length and not text[pos].isspace()
           and text[pos] not in "\"'<>`\\"):
        pos += 1
    return text[start:pos], pos


def _attributes(raw: str) -> dict[str, str]:
    found: dict[str, str] = {}
    text = raw or ""
    index = 0
    while index < len(text):
        match = _ATTRIBUTE_KEY.search(text, index)
        if not match:
            break
        value, end = _read_attribute_value(text, match.end())
        found[match.group(1).lower()] = html.unescape(value) if "&" in value else value
        index = max(end, match.end())
    return found


def _iter_tags(text: str):
    """Every structural call tag, in order, with tolerant closing detection.

    Tags inside a parameter value are literal text, never structure.  Scanning
    them would let file content such as ``<invoke name="shell.exec">`` inject a
    second call; the DSML reference has no escape for delimiter text, so the
    only safe reading is that the next parameter closer ends the value.
    """
    found: list[_Tag] = []
    for match in _TAG.finditer(text):
        raw = match.group("attrs") or ""
        kind = match.group("kind").lower()
        attributes = _attributes(raw)
        closing = bool(match.group("slash"))
        if not closing and kind in {"invoke", "parameter"} and not attributes:
            # ``<invoke>`` / ``<parameter>`` with no attributes is a closer whose
            # slash was lost; an opening tag always carries a name.
            closing = True
        found.append(_Tag(kind, closing, raw.rstrip().endswith("/"), attributes,
                          match.start(), match.end(), bool(match.group("marker"))))
    for match in _BARE_DSML_CLOSER.finditer(text):
        found.append(_Tag("marker", True, False, {}, match.start(), match.end(), True))
    found.sort(key=lambda tag: tag.start)
    count = len(found)
    # Precompute the next closer once instead of scanning the tail of the tag
    # list for every parameter.  A parameter value may contain thousands of
    # literal tags, so rescanning made a large write quadratic.
    next_any = [count] * (count + 1)
    next_marked = [count] * (count + 1)
    for probe in range(count - 1, -1, -1):
        candidate = found[probe]
        closer = candidate.kind == "marker" or (
            candidate.kind == "parameter" and candidate.closing)
        if closer:
            next_any[probe] = probe
            next_marked[probe] = probe if candidate.marked else next_marked[probe + 1]
        else:
            next_any[probe] = next_any[probe + 1]
            next_marked[probe] = next_marked[probe + 1]

    in_invoke = False
    index = 0
    while index < count:
        tag = found[index]
        if tag.kind in _CALL_TAGS:
            in_invoke = not tag.closing
        if (tag.kind == "parameter" and not tag.closing and not tag.self_closing
                and in_invoke):
            yield tag
            # Skip every tag inside the value until its closer.  A bare marker
            # closer (``</｜｜DSML｜｜>``) also closes the current parameter.
            # In the documented format every structural tag carries the DSML
            # marker.  A bare ``</parameter>`` inside a string value is literal,
            # so prefer a marked closer and only fall back to a bare one for
            # damaged markup that has no markers at all.
            close_at = next_marked[index + 1]
            if close_at >= count:
                close_at = next_any[index + 1]
            if close_at < count:
                yield found[close_at]
                index = close_at + 1
            else:
                index = count
            continue
        yield tag
        index += 1


def _value(text: str, is_string: bool = False):
    """A parameter value with its JSON type, unless the tag marks it as a string.

    The public DSML reference treats ``string="true"`` content as literal bytes:
    leading/trailing whitespace, quotes and entities are part of the value.  That
    matters for file content and exact replacements.  JSON-typed values still
    tolerate XML entities because some clients escape the JSON text itself.
    """
    raw = str(text or "")
    cleaned = clean_tool_text(raw)
    if is_string:
        return cleaned
    if "&" in cleaned:
        cleaned = html.unescape(cleaned)
    stripped = cleaned.strip()
    if not stripped:
        return stripped
    try:
        return clean_tool_value(json.loads(stripped))
    except (TypeError, ValueError):
        return stripped


def _canonical_call(name: str,
                    parameters: dict[str, tuple[str, bool]]) -> dict | list[dict] | None:
    """One invoke reduced to ``{"tool": id, "input": {...}}``.

    ``tool``/``input``/``arguments`` are ordinary parameter names on a named
    invoke.  They only act as an envelope when the invoke itself is generic
    (``name="calls"`` or empty), which is Mariana's damaged-output spelling.
    The reverse damage names the invoke ``input`` and keeps ``tool`` as a
    parameter; that is treated as generic while the parameter is present.
    A generic invoke may also carry a whole ``{"calls": [...]}`` batch in its
    JSON payload; that expands to the list of calls.
    """
    generic = (not name or name.lower() in _GENERIC_INVOKES
               or (name.lower() in _DAMAGED_ENVELOPE_INVOKES and "tool" in parameters))
    tool_id = ""
    arguments: dict = {}
    if generic:
        raw_tool, _ = parameters.pop("tool", (None, True))
        tool_id = clean_tool_id(html.unescape(raw_tool or ""))
        raw_input, input_is_string = parameters.pop("input", (None, False))
        if raw_input is not None:
            parsed = _value(raw_input, input_is_string)
            if isinstance(parsed, dict):
                arguments = parsed
            elif parsed not in (None, ""):
                arguments = {"input": parsed}
            else:
                arguments = {"input": clean_tool_text(html.unescape(raw_input)).strip()}
        if not tool_id:
            nested_tool = arguments.get("tool")
            if isinstance(nested_tool, str) and nested_tool.strip():
                tool_id = clean_tool_id(nested_tool)
                arguments = {key: value for key, value in arguments.items()
                             if key != "tool"}
            if tool_id.lower() in _GENERIC_INVOKES:
                expanded = _calls_from_value({"tool": tool_id, "input": arguments})
                if expanded:
                    return expanded
                tool_id = ""
            if not tool_id:
                expanded = _calls_from_value(arguments) if arguments else []
                if expanded:
                    return expanded
    else:
        tool_id = clean_tool_id(name)
    for key, (raw, is_string) in parameters.items():
        if generic and key in {"arguments", "args"}:
            parsed = _value(raw, is_string)
            if isinstance(parsed, dict):
                arguments.update(parsed)
                continue
        if key not in arguments:
            arguments[key] = _value(raw, is_string)
    if not tool_id and isinstance(arguments.get("tool"), str):
        tool_id = clean_tool_id(arguments.pop("tool"))
    if not tool_id:
        return None
    return {"tool": tool_id[:200], "input": arguments}


def _direct_call(name: str, value, known_tools: set[str] | None = None) -> dict | None:
    """An invoke without parameters: a dotted id, or a known custom ability id.

    A damaged reply can turn ``<parameter name="input">`` into
    ``<invoke name="input">``.  Treating that as a tool produced a call to a
    non-existent ``input`` tool, so a dotless name is only accepted when the
    caller supplies the granted ability ids.  A JSON body is kept as the input.
    """
    name = clean_tool_id(name)
    if not name or any(character.isspace() for character in name):
        return None
    if "." not in name and name not in (known_tools or set()):
        return None
    if isinstance(value, dict):
        return {"tool": name[:200], "input": clean_tool_value(value)}
    return {"tool": name[:200], "input": {}}


def parse_dsml_action(text: str,
                      known_tools: set[str] | None = None) -> tuple[dict, list[dict]]:
    """Action hints and tool calls from DeepSeek-style tool markup.

    Models trained on the JSON protocol do not always spell the markup the way
    the chat template documents.  Observed shapes include a normal ``invoke``
    with parameters, one ``invoke name="calls"`` whose body is a JSON array of
    calls, a bare array between ``<calls>`` tags, nested ``parameter`` tags
    naming the tool, and an ``invoke name="plan"`` whose body is the plan array.
    All of them reduce to the same canonical calls, plus ``plan``/``final``
    hints when the envelope carries them.
    """
    if not isinstance(text, str):
        return {}, []
    if "<" not in text:
        return {}, []
    # DeepSeek puts reasoning in a separate field for API calls, but raw local
    # completions include ``<think>``.  Calls quoted in reasoning are examples;
    # only the content after the final ``</think>`` is executable.
    lowered = text.lower()
    if "</think" in lowered:
        text = _THINK.sub("", text)
        lowered = text.lower()
    # An unterminated reasoning tail never became prose; its calls are examples.
    if "<think" in lowered:
        unterminated = _THINK_OPEN.search(text)
        if unterminated:
            text = text[:unterminated.start()]
            lowered = text.lower()
    if not any(marker in lowered for marker in
               ("invoke", "tool_call", "function_call", "parameter", "calls")):
        if "<｜tool" not in text:
            return {}, []
        calls = _v31_calls(text)
        return {}, calls
    v31 = _v31_calls(text)
    action: dict = {}
    if v31:
        return action, v31
    calls: list[dict] = []
    invoke: dict | None = None
    param: dict | None = None
    wrapper: dict | None = None

    def body_of(start: int, end: int) -> str:
        raw = text[start:max(end, start)]
        return _TAG.sub("", html.unescape(raw)).strip()

    def close_parameter(end: int) -> None:
        nonlocal param
        if param is not None and invoke is not None and param["key"]:
            if param["key"] in invoke["parameters"]:
                # Duplicate parameter names are unparseable in the reference
                # implementation; dropping the call is safer than first-wins.
                invoke["duplicate"] = True
            else:
                invoke["parameters"][param["key"]] = (
                    text[param["start"]:max(end, param["start"])], param["string"])
        param = None

    def close_invoke(end: int) -> None:
        nonlocal invoke
        if invoke is None:
            return
        name = clean_tool_id(str(invoke["name"] or ""))
        lowered_name = name.lower()
        parameters = invoke["parameters"]
        if invoke.get("duplicate"):
            invoke = None
            return
        if parameters:
            if lowered_name in _FINAL_INVOKES:
                for key in ("text", "final", "answer", "result", "summary"):
                    if key in parameters:
                        raw, is_string = parameters[key]
                        value = _value(raw, is_string)
                        action["final"] = value if isinstance(value, str) else (
                            json.dumps(value, ensure_ascii=False) if value is not None else "")
                        break
            else:
                call = _canonical_call(name, parameters)
                if isinstance(call, list):
                    calls.extend(call)
                elif call:
                    calls.append(call)
        else:
            body = body_of(invoke["start"], end)
            value = _json_value(body)
            if lowered_name == "plan":
                plan = value.get("plan") if isinstance(value, dict) else value
                if isinstance(plan, dict):
                    plan = (plan.get("items") or plan.get("steps") or plan.get("list")
                            or plan.get("todos") or plan.get("tasks") or plan)
                if isinstance(plan, list) and plan:
                    action["plan"] = plan
            elif lowered_name in _FINAL_INVOKES:
                if body:
                    action["final"] = value if isinstance(value, str) else body
            else:
                expanded = _calls_from_value(value)
                if expanded:
                    calls.extend(expanded)
                elif name and lowered_name not in _GENERIC_INVOKES:
                    call = _direct_call(name, value, known_tools)
                    if call:
                        calls.append(call)
        invoke = None

    for tag in _iter_tags(text):
        if len(calls) >= MAX_CALLS:
            break
        if tag.kind == "marker":
            close_parameter(tag.start)
            continue
        if tag.kind in _CALL_TAGS:
            close_parameter(tag.start)
            close_invoke(tag.start)  # a new opening tag also ends an unclosed block
            if not tag.closing:
                invoke = {"name": tag.name, "parameters": {}, "start": tag.end,
                          "duplicate": False}
        elif tag.kind == "parameter":
            close_parameter(tag.start)
            if tag.closing:
                continue
            if invoke is None and "." in tag.name and " " not in tag.name:
                # ``<parameter name="file.read">`` with nested parameters is a
                # tool call whose opening tag lost the ``invoke`` spelling.
                invoke = {"name": tag.name, "parameters": {}, "start": tag.end,
                          "duplicate": False}
                continue
            if invoke is None:
                continue
            if tag.self_closing:
                if tag.name:
                    if tag.name in invoke["parameters"]:
                        invoke["duplicate"] = True
                    else:
                        invoke["parameters"][tag.name] = ("", False)
                continue
            param = {
                "key": tag.name,
                "string": tag.attributes.get("string", "").strip().lower() == "true",
                "start": tag.end,
            }
        else:  # a calls/tool_calls wrapper
            close_parameter(tag.start)
            if tag.closing:
                close_invoke(tag.start)
                if (wrapper is not None and len(calls) == wrapper["before"]
                        and not action):
                    # ``<calls>[{"tool": ...}, ...]</calls>``: the array itself
                    # is the batch, not a parameter of one call.
                    calls.extend(_calls_from_value(
                        _json_value(body_of(wrapper["start"], tag.start))))
                wrapper = None
            elif wrapper is None:
                wrapper = {"start": tag.end, "before": len(calls)}
    close_parameter(len(text))
    close_invoke(len(text))
    if wrapper is not None and len(calls) == wrapper["before"] and not action:
        calls.extend(_calls_from_value(
            _json_value(body_of(wrapper["start"], len(text)))))
    if not calls and not action and _DSML_FRAGMENT.search(text):
        # A wrapper tag may be missing entirely; a JSON array of call objects
        # beside DSML markers is still the batch the model meant to send.
        calls.extend(_call_array_in(text))
    return action, calls[:MAX_CALLS]


def parse_dsml_tool_calls(text: str,
                          known_tools: set[str] | None = None) -> list[dict]:
    """Canonical tool calls from DeepSeek-style DSML markup, or ``[]``."""
    return parse_dsml_action(text, known_tools)[1]


def _v31_calls(text: str) -> list[dict]:
    """DeepSeek V3.1 special-token calls, for local open-weight deployments."""
    if "<｜tool\u2581" not in text:
        return []
    calls: list[dict] = []
    blocks = _V31_BLOCK.finditer(text)
    bodies = [match.group("body") for match in blocks] or [text]
    for body in bodies:
        for match in _V31_CALL.finditer(body):
            name = clean_tool_id(match.group("name") or "")
            if not name:
                continue
            raw_args = (match.group("args") or "").strip()
            value = _json_value(raw_args)
            if not isinstance(value, dict):
                value = {"input": raw_args} if raw_args else {}
            calls.append({"tool": name[:200], "input": clean_tool_value(value)})
            if len(calls) >= MAX_CALLS:
                return calls
    return calls


def _json_value(text: str):
    """A JSON value, or ``None`` when the text is not JSON."""
    stripped = clean_tool_text(text).strip()
    if not stripped or stripped[0] not in "[{\"":
        return None
    try:
        return clean_tool_value(json.loads(stripped))
    except (TypeError, ValueError):
        return None


def _calls_from_value(value, depth: int = 0) -> list[dict]:
    """Expand a call object, a list of them, or a nested calls envelope.

    Envelopes nest: ``{"tool": "calls", "input": {"input": {"calls": [...]}}}``
    is still one batch.  Each layer is unwrapped so no literal tool named
    ``calls`` reaches the executor.
    """
    if depth > 5:
        return []
    if isinstance(value, str):
        text = clean_tool_text(value).strip()
        if text[:1] not in {"[", "{"}:
            return []
        try:
            value = json.loads(text)
        except (TypeError, ValueError):
            return []
    if isinstance(value, dict):
        name = clean_tool_id(value.get("tool") or value.get("name") or "").lower()
        if name in _GENERIC_INVOKES:
            payload = value.get("input", value.get("arguments", value.get("args")))
            if payload is None:
                payload = {key: value[key] for key in
                           ("calls", "tools", "tool_calls", "input") if key in value}
                payload = payload or None
            return _calls_from_value(payload, depth + 1) if payload is not None else []
        if name:
            return _calls_from_value([value], depth + 1)
        for key in ("calls", "tools", "tool_calls", "input", "arguments", "args"):
            if key in value:
                return _calls_from_value(value[key], depth + 1)
        return []
    if not isinstance(value, (list, tuple)):
        return []
    calls: list[dict] = []
    for item in value[:MAX_CALLS * 2]:
        if isinstance(item, dict):
            item_name = clean_tool_id(item.get("tool") or item.get("name") or "").lower()
            if not item_name or item_name in _GENERIC_INVOKES:
                # A generic envelope that expands to nothing is not a real
                # tool: never emit a literal "calls"/"tools" call.
                nested_calls = _calls_from_value(item, depth + 1)
                if nested_calls:
                    calls.extend(nested_calls)
                    if len(calls) >= MAX_CALLS:
                        break
                continue
        call = _call_from_object(item)
        if call:
            calls.append(call)
        if len(calls) >= MAX_CALLS:
            break
    return calls[:MAX_CALLS]


def _call_from_object(item) -> dict | None:
    """One ``{"tool": id, "input": {...}}`` object from a JSON batch."""
    if not isinstance(item, dict):
        return None
    tool_id = clean_tool_id(item.get("tool") or item.get("name") or "")
    if not tool_id:
        return None
    arguments = item.get("input", item.get("arguments", item.get("args")))
    if arguments is None:
        # A flattened object puts the input keys beside the tool name.  Strip
        # only the key that supplied the tool id and the provider's function
        # wrapper; name/id/type beside an explicit tool are legitimate inputs.
        consumed = {"function"}
        if item.get("tool"):
            consumed.add("tool")
        elif item.get("name"):
            consumed.add("name")
        arguments = {key: value for key, value in item.items()
                     if key not in consumed} or None
    if isinstance(arguments, str):
        arguments = _json_value(arguments) or clean_tool_text(arguments)
    if isinstance(arguments, dict):
        payload = arguments
    elif arguments in (None, ""):
        payload = {}
    else:
        payload = {"input": arguments}
    return {"tool": tool_id[:200], "input": clean_tool_value(payload)}


_JSON_WHITESPACE = " \t\r\n"


def _looks_like_json(text: str, start: int, opening: str) -> bool:
    """Cheap pre-screen so prose braces do not build JSONDecodeError objects.

    An object must continue with a quoted key or ``}``; an array must continue
    with a value start or ``]``.  Skipping impossible starts avoids O(n) error
    line/column calculation for every brace in a large prose reply.
    """
    position = start + 1
    length = len(text)
    while position < length and text[position] in _JSON_WHITESPACE:
        position += 1
    if position >= length:
        return False
    if opening == "{":
        return text[position] in '"}'
    return text[position] in '[]"{-0123456789tfn'


def _call_array_in(text: str) -> list[dict]:
    """The first JSON array of call objects in the text, or ``[]``."""
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        start = text.find("[", index)
        if start < 0:
            return []
        if not _looks_like_json(text, start, "["):
            index = start + 1
            continue
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        calls = _calls_from_value(value)
        if calls:
            return calls
        index = max(end, start + 1)
    return []


def has_tool_markup(value) -> bool:
    """Whether a reply contains native tool-call markup rather than only prose.

    Ordinary XML and HTML answers are not flagged: a tag must be a call tag,
    parameter or call wrapper, or carry a DSML-style marker for the reply to
    count as an attempted tool call.
    """
    if not isinstance(value, str) or not value:
        return False
    if "<｜tool" in value and (_V31_TOKEN.search(value) or _V31_CALL.search(value)):
        return True
    lowered = value.lower()
    markers = ("invoke", "tool_call", "function_call", "parameter", "calls", "dsml")
    if not any(marker in lowered for marker in markers):
        return False
    if "<" not in value:
        return bool(_DSML_RESIDUE.search(value))
    for tag in _iter_tags(value):
        if tag.kind in _CALL_TAGS or tag.kind in _WRAPPERS or tag.kind == "parameter":
            return True
    if "dsml" in lowered:
        return bool(_DSML_FRAGMENT.search(value) or _DSML_RESIDUE.search(value))
    return False


def _markup_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges covered by call blocks, wrappers and parameters, merged."""
    spans: list[tuple[int, int]] = []
    call_at: int | None = None
    param_at: int | None = None
    wrapper_at: int | None = None
    loose_at: int | None = None  # a top-level parameter that names its tool

    def close_parameter(at: int) -> None:
        nonlocal param_at
        if param_at is not None:
            spans.append((param_at, max(at, param_at)))
            param_at = None

    def close_loose(at: int) -> None:
        nonlocal loose_at
        if loose_at is not None:
            spans.append((loose_at, max(at, loose_at)))
            loose_at = None

    for tag in _iter_tags(text):
        if tag.kind == "marker":
            close_parameter(tag.start)
            continue
        if tag.kind in _CALL_TAGS:
            close_parameter(tag.start)
            if tag.closing:
                close_loose(tag.end)
                if call_at is not None:
                    spans.append((call_at, tag.end))
                    call_at = None
            else:
                close_loose(tag.start)
                if call_at is not None:
                    spans.append((call_at, tag.start))
                call_at = tag.start
        elif tag.kind == "parameter":
            close_parameter(tag.start)
            if not tag.closing and not tag.self_closing and tag.name:
                if call_at is None and loose_at is None:
                    loose_at = tag.start
                param_at = tag.start
        else:  # wrapper
            close_parameter(tag.start)
            if tag.closing:
                close_loose(tag.end)
                if call_at is not None:
                    spans.append((call_at, tag.start))
                    call_at = None
                if wrapper_at is not None:
                    spans.append((wrapper_at, tag.end))
                    wrapper_at = None
            elif wrapper_at is None:
                wrapper_at = tag.start
    close_parameter(len(text))
    close_loose(len(text))
    if call_at is not None:
        spans.append((call_at, len(text)))
    if wrapper_at is not None:
        spans.append((wrapper_at, len(text)))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _strip_markup(text: str, *, keep_think: bool) -> str:
    spans = _markup_spans(text)
    if spans:
        parts: list[str] = []
        cursor = 0
        for start, end in spans:
            if start > cursor:
                parts.append(text[cursor:start])
            if end > cursor:
                cursor = end
        parts.append(text[cursor:])
        text = "".join(parts)
    if "<｜tool" in text:
        text = _V31_BLOCK.sub("", text)
        text = _V31_TOKEN.sub("", text)
    if "dsml" in text.lower():
        for _ in range(4):
            updated = _MARKED_BLOCK.sub("", text)
            if updated == text:
                break
            text = updated
        text = _MARKED_OPEN.sub("", text)
        text = _MARKED_TAG.sub("", text)
    if "<" in text:
        text = _TAG.sub("", text)
        text = _BARE_DSML_CLOSER.sub("", text)
        text = _TRUNCATED_TAG.sub("", text)
    if "dsml" in text.lower():
        text = _DSML_RESIDUE.sub("", text)
    if not keep_think:
        lowered = text.lower()
        if "<think" in lowered and "</think" in lowered:
            text = _THINK.sub("", text)
    if " \n" in text or "\t\n" in text:
        text = _TRAILING_SPACE.sub("\n", text)
    if "\n\n\n" in text:
        text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def strip_tool_markup(value) -> str:
    """Text with every call block, parameter, and stray tag removed."""
    text = str(value or "")
    return _strip_markup(text, keep_think=False) if text else ""


def strip_reasoning_markup(value) -> str:
    """Thinking prose without native tool-call markup.

    The reasoning channel is display-only, but providers sometimes put their
    call envelope there.  A raw block is noise in the thought row and makes the
    saved transcript larger than the prose it contains, so remove whole call
    blocks and bare markers.  Unlike :func:`strip_tool_markup`, a literal
    ``<think>`` wrapper is left intact because its body is already the thought.
    """
    text = str(value or "").strip()
    if not text:
        return ""

    if "`" in text and ("<" in text or "dsml" in text.lower()):
        def drop_markup_code(match: re.Match) -> str:
            block = match.group(0)
            if not has_tool_markup(block) and not _DSML_MARKER_TOKEN.search(block):
                return block
            return "" if block.startswith("```") else " "

        text = _REASONING_CODE.sub(drop_markup_code, text)
    code: list[str] = []
    if "`" in text:
        def hold(match: re.Match) -> str:
            code.append(match.group(0))
            return _REASONING_CODE_TOKEN.format(len(code) - 1)

        protected = _REASONING_CODE.sub(hold, text)
    else:
        protected = text
    if has_tool_markup(protected):
        protected = _strip_markup(protected, keep_think=True)
    if "dsml" in protected.lower():
        protected = _DSML_MARKER_TOKEN.sub(" ", protected)
    if code:
        def restore(match: re.Match) -> str:
            index = int(match.group(1))
            return code[index] if index < len(code) else match.group(0)

        protected = _REASONING_CODE_TOKEN_PATTERN.sub(restore, protected)
    if " \n" in protected or "\t\n" in protected:
        protected = _TRAILING_SPACE.sub("\n", protected)
    if "\n\n\n" in protected:
        protected = _BLANK_LINES.sub("\n\n", protected)
    return protected.strip()


MAX_HISTORY_REASONING_CHARS = 24_000


def assistant_turn(content: str, reasoning: str = "", limit: int = 0) -> dict:
    """Build one assistant history message, preserving API reasoning content.

    DeepSeek's thinking mode requires the prior ``reasoning_content`` to be
    returned whenever a request carries native tools; providers that do not use
    it ignore the extra field.  ``limit`` bounds the visible content when the
    caller wants the historical truncation used by its loop.
    """
    text = str(content or "")
    if limit and limit > 0:
        text = text[:limit]
    message = {"role": "assistant", "content": text}
    reasoning_text = str(reasoning or "")
    if reasoning_text:
        message["reasoning_content"] = reasoning_text[:MAX_HISTORY_REASONING_CHARS]
    return message


def usable_text(value) -> str:
    """Prose from a reply, or ``""`` when the reply is only tool-call markup.

    A model that runs out of steps sometimes emits its native call syntax where
    an answer belongs; that text must never reach the user as a finding.
    """
    text = str(value or "").strip()
    if not text or not has_tool_markup(text):
        return text
    cleaned = strip_tool_markup(text)
    return cleaned


def extract_json_objects(text: str):
    """Every balanced JSON object in a reply, in order."""
    if not isinstance(text, str):
        return
    for value, _start, _end in _json_objects(text):
        yield value


def _json_objects(text: str):
    """Every balanced JSON object with its character span."""
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            return
        if not _looks_like_json(text, start, "{"):
            index = start + 1
            continue
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            yield value, start, end
        index = max(end, start + 1)


def extract_action_span(text: str) -> tuple[dict, int, int] | None:
    """The last action-shaped object and the span it occupies, or ``None``.

    Native tool calls are appended after any streamed commentary, so the last
    action wins over a JSON snippet the model quoted in its prose.
    """
    if not isinstance(text, str):
        return None
    last = None
    last_action = None
    for value, start, end in _json_objects(text):
        last = (value, start, end)
        if not ACTION_KEYS.isdisjoint(value):
            last_action = last
    return last_action or last


def _canonical_tool_call(value) -> dict | None:
    """One call object in canonical form, accepting the provider's function shape."""
    if not isinstance(value, dict):
        return None
    function = value.get("function") if isinstance(value.get("function"), dict) else {}
    name = clean_tool_id(function.get("name") or value.get("tool")
                         or value.get("name") or "")
    if not name:
        return None
    arguments = function.get(
        "arguments", value.get("input", value.get("arguments", value.get("args", {}))))
    if arguments is None:
        arguments = {}
    # A provider may double-encode ``function.arguments`` as a JSON string that
    # itself contains a JSON string.  Decode two layers, never a whole payload.
    for _ in range(2):
        if not isinstance(arguments, str):
            break
        text = clean_tool_text(arguments).strip()
        if text[:1] not in {"{", "[", '"'}:
            break
        try:
            arguments = json.loads(text)
        except (TypeError, ValueError):
            break
    return {"tool": name, "input": clean_tool_value(arguments)}


def _tool_calls_in(value) -> list[dict] | None:
    """The single calls in one action object, without a final answer or plan."""
    if not isinstance(value, dict):
        return None
    if "tool" in value or "function" in value:
        if _CALL_OBJECT_KEYS.issuperset(value):
            call = _canonical_tool_call(value)
            return [call] if call else None
        return None
    raw = value.get("calls", value.get("tools", value.get("tool_calls")))
    if (_WRAPPER_OBJECT_KEYS.issuperset(value) and isinstance(raw, list) and raw):
        calls = [_canonical_tool_call(item) for item in raw]
        if all(calls):
            return calls
    return None


def _is_tool_call_object(value) -> bool:
    return _tool_calls_in(value) is not None


def _batch_separator(text: str) -> bool:
    return not text.strip(" \t\r\n,")


def extract_tool_call_batch(text: str) -> list[dict] | None:
    """All tool calls when a reply is *only* a batch of sibling calls.

    Some models answer with two complete action objects instead of the
    documented ``{"calls": [...]}`` envelope::

        {"tool": "file.read", "input": {"path": "a.py"}}
        {"tool": "file.read", "input": {"path": "b.py"}}

    The ordinary last-action-wins rule would silently drop the first call.  A
    reply that contains only call objects (whitespace, commas or a code fence
    between them) is unambiguous, so it is returned as one batch.  Any prose or
    non-call JSON keeps the last-action rule, because that is how a model quotes
    an example inside an answer.
    """
    if not isinstance(text, str):
        return None
    body = text.strip()
    if body.startswith("```"):
        newline = body.find("\n")
        if newline < 0:
            return None
        body = body[newline + 1:]
    if body.endswith("```"):
        body = body[:-3]
    # A bare JSON array of calls is the same batch; the DSML reader already
    # accepts the array form inside a <calls> wrapper.
    try:
        value = json.loads(body)
    except (TypeError, ValueError):
        value = None
    if isinstance(value, list) and len(value) >= 2 and all(
            _is_tool_call_object(item) for item in value):
        return [call for item in value for call in _tool_calls_in(item)][:MAX_CALLS]
    found = list(_json_objects(body))
    if len(found) < 2 or not all(_is_tool_call_object(item) for item, _start, _end in found):
        return None
    cursor = 0
    for _item, start, end in found:
        if not _batch_separator(body[cursor:start]):
            return None
        cursor = end
    if not _batch_separator(body[cursor:]):
        return None
    return [call for item, _start, _end in found for call in _tool_calls_in(item)][:MAX_CALLS]


def extract_action_object(text: str) -> dict | None:
    """The last action-shaped JSON object; falls back to the last object."""
    found = extract_action_span(text)
    return found[0] if found else None


def first_call_span(text: str) -> tuple[int, int] | None:
    """Span of the first tool-call tag in a reply, if any."""
    for tag in _iter_tags(str(text or "")):
        if tag.kind in _CALL_TAGS:
            return tag.start, tag.end
    return None


def json_action_outranks_markup(text: str, action_span: tuple[int, int]) -> bool:
    """Whether the JSON action encloses the markup, so the JSON is the contract.

    A model that answers ``{"final": "…<invoke…>"}`` quoted markup inside its
    answer; a model that emits DSML writes the tags before any parameter JSON.
    """
    call = first_call_span(text)
    return bool(call and action_span[0] <= call[0] < action_span[1])


__all__ = [
    "extract_action_object", "extract_action_span", "extract_json_objects",
    "extract_tool_call_batch", "first_call_span", "has_tool_markup",
    "json_action_outranks_markup", "parse_dsml_action", "parse_dsml_tool_calls",
    "strip_tool_markup", "assistant_turn", "usable_text", "clean_tool_text",
    "clean_tool_value",
]

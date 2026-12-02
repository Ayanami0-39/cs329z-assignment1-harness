from __future__ import annotations

import base64
import json
import re

import jsonschema

from cs329z_hw1.types import ParsedResponse, ToolCall, ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self._order = list(tools)

    def schemas(self) -> list[dict]:
        return [
            {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
            for tool in self._order
        ]

    def validate(self, name: str, args: dict) -> ToolResult | None:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult("unknown_tool", f"Unknown tool: {name}")
        try:
            if not isinstance(args, dict):
                raise jsonschema.ValidationError("Arguments must be an object")
            jsonschema.validate(args, tool.parameters)
        except Exception as exc:
            return ToolResult("invalid_args", f"Invalid arguments for {name}: {exc}")
        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        checked = self.validate(name, args)
        if checked is not None:
            return checked
        tool = self._tools[name]
        try:
            value = tool.fn(**args)
            return ToolResult("ok", str(value))
        except Exception as exc:
            return ToolResult("tool_error", f"{type(exc).__name__}: {exc}")


def render_tools(schemas: list[dict]) -> str:
    lines = [
        "When you need to call a tool, put exactly one call at the end of your reply.",
        'Use this format: <tool_call>{"name": "tool_name", "args": {"parameter": "value"}}</tool_call>',
        "The payload is plain JSON: the tool's exact name and its arguments as a JSON object.",
        "Plain text before the call is allowed. JSON argument types must be preserved",
        "(numbers stay numbers, booleans stay booleans). Do not use base64.",
        "Inside JSON strings only \" and \\ need escaping: shell single quotes",
        "(jq -r '...') need no escaping at all.",
        "Exactly one call per reply. Do not use provider-specific DSML tags, XML invoke",
        "tags, or Markdown code fences.",
        "If you know the answer, give it directly instead of inventing another tool call.",
        "",
    ]
    for schema in schemas:
        name = schema["name"]
        params = schema.get("parameters", {})
        properties = params.get("properties", {})
        required = params.get("required", [])
        param_text = ", ".join(str(key) for key in properties)
        lines.append(f"- {name}: {schema['description']}")
        if param_text:
            lines.append(f"  parameters: {param_text}; required: {', '.join(required) or 'none'}")
    return "\n".join(lines)


_START = "<tool_call:"
_END = ">"
_JSTART = "<tool_call>"
_JEND = "</tool_call>"


def format_tool_call(text: str, call: ToolCall) -> str:
    payload = json.dumps({"name": call.name, "args": call.args}, ensure_ascii=False, separators=(",", ":"))
    prefix = text.strip()
    return f"{prefix}\n{_JSTART}{payload}{_JEND}" if prefix else f"{_JSTART}{payload}{_JEND}"


def _coerce_call(obj) -> ToolCall:
    """Accept {"name", "args"} and the {"tool_name": {...}} shorthand form."""
    if isinstance(obj, dict) and len(obj) == 1:
        name, args = next(iter(obj.items()))
        if isinstance(name, str) and isinstance(args, dict):
            return ToolCall(name, args)
    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
        # Common model variants: "arguments" as an alias for "args", and the
        # parameters flattened into the top-level object next to "name".
        args = obj.get("args")
        if args is None and isinstance(obj.get("arguments"), dict):
            args = obj["arguments"]
        if not isinstance(args, dict):
            rest = {k: v for k, v in obj.items() if k not in ("name", "args", "arguments")}
            if rest:
                args = rest
        if isinstance(args, dict):
            return ToolCall(obj["name"], args)
    raise ValueError('Invalid call object; expected {"name": "tool", "args": {...}}')


def _loads_lenient(text: str):
    """json.loads with fallbacks for two common model errors: literal
    newlines/tabs inside strings, and invalid escapes like \\' (JSON escaping
    confused with shell quoting). Only reached after the strict parse has
    failed, so valid input is untouched, and a brace-unbalanced (truncated)
    payload can never be repaired into a different call."""
    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        return json.loads(text, strict=False)
    except Exception:
        pass
    repaired = re.sub(r"\\(?![\"\\/bfnrtu])", "", text)
    repaired = re.sub(r"\\(?![\"\\/bfnrtu])", "", repaired)
    return json.loads(repaired, strict=False)


def _decode_call(payload: str) -> ToolCall:
    """Accept either our base64 payload or a raw JSON object from the model."""
    try:
        obj = _loads_lenient(payload)
    except Exception:
        # Base64 written by a model may contain stray whitespace (never inside
        # the JSON payload, which is tried first as-is).
        cleaned = re.sub(r"\s+", "", payload)
        padded = cleaned + "=" * (-len(cleaned) % 4)
        raw = base64.b64decode(padded.encode("ascii"), validate=True)
        obj = json.loads(raw.decode("utf-8"))
    return _coerce_call(obj)


def _json_end(text: str, brace: int) -> int:
    """Index of the brace closing the object opened at ``brace`` (string-aware:
    braces inside strings do not count); -1 when it never closes."""
    depth = 0
    in_string = False
    escaped = False
    for i in range(brace, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _extract_calls(reply: str) -> list[ToolCall]:
    """Best-effort list of the tool calls written in ``reply`` in any accepted
    shape (canonical JSON wrapper, Ling key-value tags). Used by the agent to
    recover from batched-call replies; not part of the graded contract."""
    calls = []
    pos = 0
    while True:
        j = reply.find(_JSTART, pos)
        if j == -1:
            break
        b = reply.find("{", j + len(_JSTART))
        if b == -1:
            break
        e = _json_end(reply, b)
        if e == -1:
            break
        try:
            calls.append(_coerce_call(_loads_lenient(reply[b:e + 1])))
        except Exception:
            pass
        pos = e + 1
    if calls:
        return calls
    for m in re.finditer(
        r"<tool_call>\s*([A-Za-z0-9_]+)\s*"
        r"((?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)+)</tool_call>",
        reply,
        re.DOTALL,
    ):
        args = {}
        for a in re.finditer(
            r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
            m.group(2),
            re.DOTALL,
        ):
            key, value = a.group(1).strip(), a.group(2).strip()
            try:
                args[key] = _loads_lenient(value)
            except Exception:
                args[key] = value
        calls.append(ToolCall(m.group(1), args))
    return calls


def parse_response(reply: str) -> ParsedResponse:
    if not isinstance(reply, str):
        return ParsedResponse("", None, "Model reply was not text.")

    # Canonical format: <tool_call>{"name": ..., "args": {...}}</tool_call>.
    # The payload is located with a string-aware brace scan instead of a tag
    # search, so an argument containing a complete formatted call (or a
    # literal "</tool_call>") cannot spoof the boundary, and a reply cut
    # inside the payload is always an error, never a different call.
    jstart = reply.find(_JSTART)
    if jstart != -1:
        before = reply[:jstart].strip()
        brace = reply.find("{", jstart + len(_JSTART))
        if brace != -1:
            obj_end = _json_end(reply, brace)
            if obj_end == -1:
                # Scan failed. The most common cause: the payload's last string
                # is missing its closing quote right before the final braces
                # (...\"}} instead of ...\""}}) - models conflate closing a
                # shell-quoted string with closing the JSON string. Insert one
                # quote before the trailing brace run and retry; a genuinely
                # truncated payload cannot be closed into a different call,
                # because the repair only adds a quote before braces the model
                # already wrote.
                m_end = reply.find(_JEND, brace)
                region = reply if m_end == -1 else reply[:m_end]
                rest_of_reply = "" if m_end == -1 else reply[m_end:]
                m = re.search(r"}+$", region)
                if m:
                    repaired = region[:m.start()] + '"' + region[m.start():] + rest_of_reply
                    obj_end = _json_end(repaired, brace)
                    if obj_end != -1 and _JSTART not in repaired[obj_end + 1:]:
                        payload = repaired[brace:obj_end + 1]
                        tail = repaired[obj_end + 1:]
                        call = None
                        try:
                            call = _coerce_call(_loads_lenient(payload))
                        except Exception:
                            pass
                        if call is not None:
                            rest = tail.lstrip()
                            if rest.startswith(_JEND):
                                rest = rest[len(_JEND):]
                            text = (before + "\n" + rest.strip()).strip()
                            return ParsedResponse(text, call, None)
                return ParsedResponse(
                    before or reply.strip(),
                    None,
                    "Tool call was cut off; write a complete <tool_call>{...}</tool_call> in one reply",
                )
            payload = reply[brace:obj_end + 1]
            tail = reply[obj_end + 1:]
            if _JSTART in tail:
                return ParsedResponse(reply.strip(), None, "More than one tool call was returned.")
            call = None
            try:
                call = _coerce_call(_loads_lenient(payload))
            except Exception:
                try:
                    call = _decode_call(payload)  # base64 payload in the JSON wrapper
                except Exception:
                    call = None
            if call is not None:
                rest = tail.lstrip()
                if rest.startswith(_JEND):
                    rest = rest[len(_JEND):]
                text = (before + "\n" + rest.strip()).strip()
                return ParsedResponse(text, call, None)
            # Common model slip: the payload's last string is missing its
            # closing quote right before the final braces (closing a shell-
            # quoted string is conflated with closing the JSON string, so
            # ...items()))\"}} should be ...items()))\""}}). One conservative
            # repair: insert a quote before the trailing brace run. It only
            # runs on payloads whose braces balance but whose JSON is invalid,
            # so a cut-off payload (unbalanced) can never be "repaired" into
            # a different call.
            brace_run = re.search(r"}+$", payload)
            if brace_run:
                try:
                    call = _coerce_call(
                        _loads_lenient(payload[:brace_run.start()] + '"' + payload[brace_run.start():])
                    )
                except Exception:
                    call = None
            if call is not None:
                rest = tail.lstrip()
                if rest.startswith(_JEND):
                    rest = rest[len(_JEND):]
                text = (before + "\n" + rest.strip()).strip()
                return ParsedResponse(text, call, None)
            return ParsedResponse(
                before or reply.strip(),
                None,
                'Tool call was malformed; the payload must be JSON {"name": "tool", "args": {...}}. '
                'Inside JSON strings only \\" and \\\\ need escaping - write shell single quotes '
                "(jq -r '...') without backslashes.",
            )
        # No payload object at all: let the legacy variants (base64 written in
        # the same wrapper, cut-off forms) have a go below.

    # Pipe-tag DSML form: some providers' templates replace our protocol
    # with their own tag form:
    #   <|tool_call:start|>name="tool"
    #   <|tool_arg:start|>name="param" string="true"<|tool_arg:value|>v<|tool_arg:end|>
    # string="true" means the value must stay a string; "false" means it is a
    # literal (number/bool/object) and is parsed as JSON.
    solar = re.search(
        r'<\|tool_call:start\|>\s*name="([^"]+)"(.*?)(?:<\|tool_call:end\|>|$)',
        reply,
        re.DOTALL,
    )
    if solar:
        args = {}
        for arg in re.finditer(
            r'<\|tool_arg:start\|>\s*name="([^"]+)"\s+string="(true|false)"'
            r"\s*<\|tool_arg:value\|>(.*?)<\|tool_arg:end\|>",
            solar.group(2),
            re.DOTALL,
        ):
            key, as_string, value = arg.group(1), arg.group(2) == "true", arg.group(3).strip()
            if as_string:
                args[key] = value
            else:
                try:
                    args[key] = json.loads(value)
                except Exception:
                    args[key] = value
        return ParsedResponse("", ToolCall(solar.group(1), args), None)

    # Key-value tag form: <tool_call>tool_name
    # <arg_key>param</arg_key>
    # <arg_value>value</arg_value>
    # </tool_call>
    ling_calls = list(re.finditer(
        r"<tool_call>\s*([A-Za-z0-9_]+)\s*"
        r"((?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)+)</tool_call>",
        reply,
        re.DOTALL,
    ))
    if len(ling_calls) > 1:
        return ParsedResponse(reply.strip(), None, "More than one tool call was returned.")
    if ling_calls:
        match = ling_calls[0]
        name = match.group(1)
        args = {}
        for arg in re.finditer(
            r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
            match.group(2),
            re.DOTALL,
        ):
            key, value = arg.group(1).strip(), arg.group(2).strip()
            try:
                args[key] = _loads_lenient(value)
            except Exception:
                args[key] = value
        before = reply[:match.start()].strip()
        after = reply[match.end():].strip()
        return ParsedResponse((before + "\n" + after).strip(), ToolCall(name, args), None)

    plain_variant = re.search(r"<tool_call>(.*?)</tool_call>", reply, re.DOTALL)
    if plain_variant:
        before = reply[:plain_variant.start()].strip()
        after = reply[plain_variant.end():].strip()
        payload = plain_variant.group(1).strip()
        try:
            try:
                obj = json.loads(payload)
            except Exception:
                payload_padded = payload + "=" * (-len(payload) % 4)
                raw = base64.b64decode(payload_padded.encode("ascii"), validate=True)
                obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("args"), dict):
                raise ValueError("Invalid call object")
            return ParsedResponse((before + "\n" + after).strip(), ToolCall(obj["name"], obj["args"]), None)
        except Exception as exc:
            return ParsedResponse(before, None, f"Tool call was malformed: {exc}")

    # Accept a close-tag variant emitted by some providers:
    # <tool_call:BASE64</tool_call>
    close_variant = re.search(r"<tool_call:([^>]+)</tool_call>", reply)
    if close_variant:
        before = reply[:close_variant.start()].strip()
        after = reply[close_variant.end():].strip()
        try:
            call = _decode_call(close_variant.group(1))
            return ParsedResponse((before + "\n" + after).strip(), call, None)
        except Exception as exc:
            return ParsedResponse(before, None, f"Tool call was malformed: {exc}")

    # Some providers embed our whole call in a DSML invoke name, sometimes
    # without the closing quote. Recover the payload before the generic path.
    dsml_payload = re.search(r"invoke\s+name=[\"']?tool_call:([^\"'\s><]+)", reply)
    if dsml_payload:
        try:
            return ParsedResponse("", _decode_call(dsml_payload.group(1)), None)
        except Exception as exc:
            return ParsedResponse(reply.strip(), None, f"Tool call was malformed: {exc}")

    # Some DeepSeek-compatible providers emit DSML tool tags instead of
    # following the text protocol. Accept the common invoke/parameter form.
    dsml = re.search(r"invoke\s+name=[\"']([^\"']+)[\"']", reply)
    if dsml:
        name = dsml.group(1)
        args = {}
        parameter_blocks = re.findall(
            r"DSML[^>]*\s+parameter\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</[^>]*DSML[^>]*>",
            reply,
            re.DOTALL,
        )
        if not parameter_blocks:
            parameter_blocks = re.findall(
                r"parameter\s+name=[\"']([^\"']+)[\"'][^>]*>(.*?)</[^>]*>",
                reply,
                re.DOTALL,
            )
        if parameter_blocks:
            for key, value in parameter_blocks:
                value = value.strip()
                try:
                    parsed_value = json.loads(value)
                except Exception:
                    parsed_value = value
                if key == "args" and isinstance(parsed_value, dict):
                    args = parsed_value
                else:
                    args[key] = parsed_value
        else:
            arg_match = re.search(r"\{.*\}", reply, re.DOTALL)
            if arg_match:
                try:
                    args = json.loads(arg_match.group(0))
                except Exception:
                    pass
        before = reply[:dsml.start()].strip()
        after = reply[dsml.end():]
        return ParsedResponse((before + "\n" + after).strip(), ToolCall(name, args), None)

    starts = [m.start() for m in re.finditer(re.escape(_START), reply)]
    if not starts:
        return ParsedResponse(reply.strip(), None, None)

    complete = []
    for start in starts:
        end = reply.find(_END, start + len(_START))
        if end >= 0:
            complete.append((start, end + 1, reply[start + len(_START):end]))
    if len(complete) > 1:
        return ParsedResponse(reply.strip(), None, "More than one tool call was returned.")
    if not complete:
        start = starts[0]
        before = reply[:start].strip()
        encoded = reply[start + len(_START):].strip()
        if encoded:
            try:
                return ParsedResponse(before, _decode_call(encoded.rstrip()), None)
            except Exception:
                pass
        return ParsedResponse(
            reply[:starts[0]].strip(),
            None,
            'Tool call was cut off; write a complete <tool_call:BASE64_JSON> in one reply',
        )

    start, end, encoded = complete[0]
    tail = reply[end:]
    if _START in tail:
        return ParsedResponse(reply.strip(), None, "More than one tool call was returned.")
    try:
        call = _decode_call(encoded)
    except Exception:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", encoded.strip()):
            match = re.search(r"\{.*\}", tail, re.DOTALL)
            if match:
                try:
                    args = json.loads(match.group(0))
                    if isinstance(args, dict):
                        call = ToolCall(encoded.strip(), args)
                        text = (reply[:start] + tail[:match.start()] + tail[match.end():]).strip()
                        return ParsedResponse(text, call, None)
                except Exception:
                    pass
        # The model sometimes copies the documented placeholder into the end
        # tag (<tool_call:BASE64_JSON>PAYLOAD</tool_call:BASE64_JSON>): the
        # real payload is then the segment before that close tag.
        close = tail.find("</tool_call")
        if close != -1:
            try:
                call = _decode_call(tail[:close])
                gt = tail.find(">", close)
                text = (reply[:start] + (tail[gt + 1:] if gt != -1 else "")).strip()
                return ParsedResponse(text, call, None)
            except Exception:
                pass
        return ParsedResponse(
            reply[:start].strip(),
            None,
            'Tool call was malformed; write {"name": "tool", "args": {...}} inside <tool_call:...>',
        )
    text = (reply[:start] + tail).strip()
    return ParsedResponse(text, call, None)

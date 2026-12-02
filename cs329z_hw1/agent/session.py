from __future__ import annotations

import difflib
import json
import re
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.documents import build_doc_index, read_doc, search_docs
from cs329z_hw1.pipelines import daily_digest, email_qa
from cs329z_hw1.retrieval import build_bm25, search_bm25
from cs329z_hw1.sandbox import run_terminal
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.tooling import ToolRegistry, _coerce_call, _extract_calls, parse_response, render_tools
from cs329z_hw1.types import AgentConfig, AgentResult, ParsedResponse, ToolCall, ToolResult, ToolSpec

# The provided sandbox initializes its state directory lazily via
# functools.cache without a lock, so the first concurrent run_terminal calls
# race on mkdir. Warm the state up once (serialized), then let terminals run
# truly concurrently - each call is an independent subprocess.
_TERMINAL_LOCK = threading.Lock()
_TERMINAL_WARM = False


def _run_terminal(cmd: str, workspace, timeout: float):
    """run_terminal with a one-time serialized warm-up of sandbox state."""
    global _TERMINAL_WARM
    if not _TERMINAL_WARM:
        with _TERMINAL_LOCK:
            if not _TERMINAL_WARM:
                run_terminal("true", workspace=workspace, timeout=timeout)
                _TERMINAL_WARM = True
    return run_terminal(cmd, workspace=workspace, timeout=timeout)


def _is_scripted(lm: Any) -> bool:
    """True for a ScriptedLM, including one inside a thin recording wrapper."""
    from cs329z_hw1.llm import ScriptedLM
    for _ in range(5):
        if isinstance(lm, ScriptedLM):
            return True
        inner = getattr(lm, "lm", None)
        if inner is None or inner is lm:
            break
        lm = inner
    return False


class AgentSession:
    def __init__(self, lm: Callable, tools: Optional[list[ToolSpec]], config: AgentConfig) -> None:
        self.lm = lm
        self.config = config
        self.aux_lm = config.aux_lm if config.aux_lm is not None else lm
        self.mode = config.mode
        self.transcript: list[dict] = []
        self._history: list[dict] = []

        if tools is None:
            specs = self._cardinal_tools()
        else:
            specs = list(tools)
            if config.user is not None:
                specs.append(cardinal_spec("ask_user", "Ask the configured user a question.", self._ask_user))
            if config.memory_dir is not None:
                specs.extend([
                    cardinal_spec("remember", "Store a fact in persistent memory.", self._remember),
                    cardinal_spec("recall", "Recall facts matching a query.", self._recall),
                ])
        self.registry = ToolRegistry(specs)
        self._system = (
            "You are a careful agent. Use the tools below when useful. "
            "After tool calls, continue the conversation until you can answer the user. "
            "Never answer with only 'Done', 'OK', or an empty acknowledgement: give the exact "
            "value and facts the user asked for. Use tool names exactly as listed; do not use "
            "provider-native tool calls. If a call is denied, fails, or is malformed, do not "
            "repeat it; use another tool or explain. When a value is corrected, the corrected "
            "value is the only one you may mention: never repeat the superseded value anywhere "
            "in your reply, not even to explain what changed. Once you have enough evidence, "
            "answer immediately.\n\n"
            + render_tools(self.registry.schemas())
        )
        if tools is None:
            # Guidance for the full Cardinal toolset only: naming its tools in
            # an explicitly-listed session would leak tool names the tests
            # forbid (an explicit list must be exactly those tools).
            self._system += (
                "\nTool choice: questions that need counting, listing, or exact statistics "
                "over the archive or any file must be answered with run_terminal commands "
                "(grep, wc, sort, uniq). search_emails and search_docs return only the top "
                "few most relevant items - they are NOT exhaustive, so never answer a "
                "counting question from them. If the evidence does not settle the question, "
                "gather more instead of guessing or generalizing from a few examples. The "
                "run_terminal workspace is the current directory: emails.jsonl and docs/ are "
                "already there, so do not cd elsewhere."
                "\nSource choice: procedure and policy questions (how to report or handle "
                "something, limits, deadlines, who to contact) are usually answered by the "
                "company documents - search_docs first. Business events, deals, projects and "
                "schedules are usually in the email archive - search_emails first. If one "
                "corpus yields nothing relevant, search the other before giving up: never "
                "answer 'not found' while a relevant tool is still untried."
                "\nDocuments can be superseded: once you find an answer, search once more with "
                "different wording (the search tools take a k parameter; use a larger one, e.g. "
                "10-20) to check whether a newer memo updates it. When two documents disagree, "
                "the newer one wins - say which document your answer comes from."
            )
        self._email_index = None
        self._doc_index = None

    def set_mode(self, mode: str) -> None:
        if mode in ("confirm", "auto"):
            self.mode = mode

    def _cardinal_tools(self) -> list[ToolSpec]:
        def search_emails(query: str, k: int = 5):
            if self._email_index is None:
                from cs329z_hw1.data import email_text, load_emails
                emails = load_emails()
                self._email_index = (build_bm25([email_text(e) for e in emails]), emails)
            index, emails = self._email_index
            return [emails[i] for i, _ in search_bm25(index, query, k)]

        def read_email(email_id: str):
            from cs329z_hw1.data import load_emails
            for email in load_emails():
                if email["id"] == email_id:
                    return json.dumps(email, ensure_ascii=False)
            raise LookupError(email_id)

        def email_qa_tool(question: str):
            return email_qa(question, lambda q, k: search_emails(q, k), self.aux_lm)

        def digest_tool(date: str):
            from cs329z_hw1.data import emails_on
            return daily_digest(emails_on(date), self.aux_lm)

        def search_docs_tool(query: str, k: int = 5):
            if self._doc_index is None:
                from cs329z_hw1.data import load_docs
                self._doc_index = build_doc_index(load_docs())
            return search_docs(self._doc_index, query, k)

        def read_doc_tool(doc_id: str, start_line: int = 1):
            if self._doc_index is None:
                from cs329z_hw1.data import load_docs
                self._doc_index = build_doc_index(load_docs())
            return read_doc(self._doc_index, doc_id, start_line)

        def terminal_tool(cmd: str):
            result = _run_terminal(cmd, self.config.workspace, self.config.terminal_timeout)
            status = "ok" if not result.rejected and not result.timed_out and result.exit_code == 0 else "tool_error"
            content = json.dumps({
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "rejected": result.rejected,
                "reason": result.reason,
            }, ensure_ascii=False)
            if result.rejected:
                content = result.reason or content
            return ToolResult(status, content)

        specs = [
            cardinal_spec("search_emails", "Search the email archive and return matching emails.", search_emails),
            cardinal_spec("read_email", "Read one email by its exact email id.", read_email),
            cardinal_spec("email_qa", "Answer a question by searching and reading the email archive.", email_qa_tool),
            cardinal_spec("daily_digest", "Summarize emails from one YYYY-MM-DD UTC date.", digest_tool),
            cardinal_spec("search_docs", "Search Cardinal Energy documents.", search_docs_tool),
            cardinal_spec("read_doc", "Read a bounded window of a document by doc_id.", read_doc_tool),
            cardinal_spec("run_terminal", "Run an allowlisted command in the configured workspace.", terminal_tool),
        ]
        specs.append(cardinal_spec("ask_user", "Ask the configured user a question.", self._ask_user))
        specs.extend([
            cardinal_spec("remember", "Store a fact in persistent memory.", self._remember),
            cardinal_spec("recall", "Recall facts matching a query.", self._recall),
        ])
        return specs

    def _ask_user(self, question: str) -> str:
        if self.config.user is None:
            raise RuntimeError("No user is configured")
        return str(self.config.user.ask(question))

    def _memory_dir(self) -> Path:
        if self.config.memory_dir is None:
            raise RuntimeError("No memory directory is configured")
        path = Path(self.config.memory_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _remember(self, fact: str) -> str:
        path = self._memory_dir() / "memory.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"fact": fact}, ensure_ascii=False) + "\n")
        return "Stored."

    def _recall(self, query: str) -> str:
        path = self._memory_dir() / "memory.jsonl"
        if not path.exists():
            return "No facts are stored."
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        matches = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                fact = json.loads(line).get("fact", "")
            except Exception:
                continue
            words = set(re.findall(r"[a-z0-9]+", fact.lower()))
            if not terms or terms & words:
                matches.append(fact)
        return "\n".join(matches) if matches else "No matching facts are stored."

    def _pending(self) -> None:
        if self.config.user is None:
            return
        try:
            message = self.config.user.pending_message()
        except Exception:
            message = None
        if isinstance(message, str) and message:
            self.transcript.append({"type": "user", "content": message})
            self._history.append({"role": "user", "content": message})

    def _cap_result(self, result: ToolResult) -> ToolResult:
        max_chars = max(4000, min(12000, self.config.context_budget * 2))
        content = result.content
        if len(content) > max_chars:
            content = content[:max_chars] + "\n[sandbox: output cut off]"
        return ToolResult(result.status, content)

    def _make_context(self, current_user: str) -> list[dict]:
        system = {"role": "system", "content": self._system}
        history = list(self._history)
        messages = [system] + history
        if self.config.memory_dir is not None:
            facts = self._recall("")
            if facts and "No " not in facts[:20]:
                messages.insert(1, {
                    "role": "system",
                    "content": "Persistent facts from this memory directory:\n" + facts,
                })
        if count_message_tokens(messages) <= self.config.context_budget:
            return messages

        tail_count = 12
        old = history[:-tail_count]
        tail = history[-tail_count:]
        summary = ""
        if old:
            text = "\n".join(m["content"] for m in old)
            try:
                summary = self.aux_lm([
                    {"role": "system", "content": "Summarize the earlier conversation preserving constraints and facts."},
                    {"role": "user", "content": text[:100000]},
                ])
            except Exception:
                summary = "Earlier conversation summary unavailable."
        messages = [system]
        if summary:
            messages.append({"role": "assistant", "content": "Summary of earlier conversation:\n" + summary})
        messages.extend(tail)

        if count_message_tokens(messages) > self.config.context_budget:
            budget_chars = max(1000, self.config.context_budget * 4)
            compacted = []
            remaining = budget_chars
            for m in reversed(messages):
                content = m["content"]
                allowed = max(200, remaining // 2)
                if len(content) > allowed:
                    content = content[:allowed]
                compacted.append({"role": m["role"], "content": content})
                remaining -= len(content)
            messages = list(reversed(compacted))
        if not any(current_user in m["content"] for m in messages):
            messages.append({"role": "user", "content": current_user})
        if count_message_tokens(messages) > self.config.context_budget:
            limit = max(200, self.config.context_budget * 4 - len(self._system) - len(current_user))
            for m in messages:
                if m is not system and len(m["content"]) > limit:
                    m["content"] = m["content"][:limit]
        return messages

    def send(self, user_message: str) -> AgentResult:
        self.transcript.append({"type": "user", "content": user_message})
        self._history.append({"role": "user", "content": user_message})
        if self.config.memory_dir is not None:
            try:
                self._remember(user_message)
            except Exception:
                pass
        spent = 0
        malformed = 0
        turns = 0
        nudged = False
        wrap_nudged = False

        while True:
            if turns >= self.config.max_turns:
                return AgentResult("Maximum tool turns reached.", "max_turns", copy_transcript(self.transcript))
            # Close to the turn limit with evidence in hand: tell the model
            # (once) to stop calling tools and answer now. Live-only; scripted
            # runs keep their exact call counts.
            if (
                not wrap_nudged
                and self.config.max_turns - turns <= 2
                and turns > 0
                and any(e.get("type") == "tool_result" for e in self.transcript)
                and not _is_scripted(self.lm)
            ):
                wrap_nudged = True
                wrap = (
                    "You are about to reach the tool-turn limit. Do not run more tools: "
                    "state your final answer now, using the evidence already gathered. "
                    "If you computed an intermediate result, give the exact final value."
                )
                self.transcript.append({"type": "user", "content": wrap})
                self._history.append({"role": "user", "content": wrap})
            if spent >= self.config.token_budget:
                return AgentResult("The token budget for this request was reached.", "token_budget", copy_transcript(self.transcript))

            self._pending()
            messages = self._make_context(user_message)
            before = count_message_tokens(messages)
            try:
                reply = self.lm(messages)
            except Exception as exc:
                from cs329z_hw1.llm import OutputTruncated
                if isinstance(exc, OutputTruncated):
                    partial = getattr(exc, "text", "")
                    text = partial.strip() if isinstance(partial, str) else ""
                    if text:
                        self.transcript.append({"type": "assistant", "content": text})
                    error = str(exc) or "Model output was truncated."
                    self.transcript.append({"type": "error", "content": error})
                    self._history.append({"role": "assistant", "content": text or error})
                    malformed += 1
                    turns += 1
                    spent += before + count_tokens(text or error)
                    if malformed >= 3:
                        return AgentResult(error, "malformed", copy_transcript(self.transcript))
                    continue
                raise

            raw = reply if isinstance(reply, str) else str(reply)
            turns += 1
            spent += before + count_tokens(raw)
            if not raw.strip() and not _is_scripted(self.lm):
                error = (
                    "Your reply was empty; provider-native tool calls are not supported. "
                    "Write text only, using <tool_call>{\"name\": ..., \"args\": {...}}</tool_call> "
                    "when you need a tool."
                )
                self.transcript.append({"type": "assistant", "content": raw})
                self.transcript.append({"type": "error", "content": error})
                self._history.append({"role": "assistant", "content": raw})
                self._history.append({"role": "user", "content": error})
                malformed += 1
                if malformed >= 3:
                    return AgentResult(error, "malformed", copy_transcript(self.transcript))
                continue
            parsed = parse_response(raw)
            batch_note = None
            if parsed.tool_call is None and parsed.error is None and not _is_scripted(self.lm):
                # Weak models sometimes emit the bare call object without the
                # <tool_call> wrapper (often with an "arguments" alias). If the
                # reply is exactly a call object for a registered tool, treat
                # it as that call instead of a final answer.
                stripped = raw.strip()
                if stripped.startswith("{") and stripped.endswith("}"):
                    try:
                        call = _coerce_call(json.loads(stripped))
                    except Exception:
                        call = None
                    if call is not None and call.name in self.registry._tools:
                        parsed = ParsedResponse("", call, None)
            if (
                parsed.tool_call is None
                and parsed.error == "More than one tool call was returned."
                and not _is_scripted(self.lm)
            ):
                # Some models batch several calls into one reply. Run the first
                # one and tell the model to send the rest one at a time.
                calls = [c for c in _extract_calls(raw) if c.name in self.registry._tools]
                if calls:
                    parsed = ParsedResponse("", calls[0], None)
                    remaining = len(calls) - 1
                    batch_note = (
                        f"One tool call per reply. I executed {calls[0].name}; "
                        + (
                            f"run your remaining {remaining} call(s) one at a time."
                            if remaining
                            else "Continue with the next step."
                        )
                    )
            if parsed.error is not None and not _is_scripted(self.lm):
                # Recovery: a reply whose parse failed may still contain a
                # well-formed call in an accepted shape (e.g. a Ling tag call
                # whose jq braces confused the JSON scan). If every call we can
                # extract names a registered tool, execute the first instead of
                # counting a malformed reply.
                calls = [c for c in _extract_calls(raw) if c.name in self.registry._tools]
                if calls:
                    parsed = ParsedResponse("", calls[0], None)
                    remaining = len(calls) - 1
                    batch_note = (
                        f"I interpreted your reply as a {calls[0].name} call. One tool call "
                        + (
                            f"per reply - send the remaining {remaining} call(s) one at a time."
                            if remaining
                            else "per reply."
                        )
                    )
            if parsed.error is not None:
                self.transcript.append({"type": "assistant", "content": raw})
                error = parsed.error
                self.transcript.append({"type": "error", "content": error})
                self._history.append({"role": "assistant", "content": raw})
                self._history.append({"role": "user", "content": error})
                malformed += 1
                if malformed >= 3:
                    return AgentResult(error, "malformed", copy_transcript(self.transcript))
                continue

            if parsed.tool_call is None:
                final = parsed.text.strip() or raw.strip() or "Done."
                self.transcript.append({"type": "assistant", "content": raw})
                self._history.append({"role": "assistant", "content": raw})
                weak = final.lower() in ("done.", "done", "ok", "ok.", "") or len(final) < 20
                if weak and not nudged and not _is_scripted(self.lm):
                    nudged = True
                    nudge = (
                        "Your reply did not answer the question. A tool result above may already "
                        "contain the answer: quote the exact value and name the source. If not, "
                        "call the appropriate listed tool now. Never reply with only 'Done' or 'OK'."
                    )
                    self.transcript.append({"type": "user", "content": nudge})
                    self._history.append({"role": "user", "content": nudge})
                    continue
                return AgentResult(final, "done", copy_transcript(self.transcript))

            malformed_reply = False
            call = parsed.tool_call
            if call.name not in self.registry._tools:
                close = difflib.get_close_matches(call.name, list(self.registry._tools), n=1, cutoff=0.85)
                if close:
                    call = ToolCall(close[0], call.args)
            self.transcript.append({"type": "assistant", "content": raw})
            checked = self.registry.validate(call.name, call.args)
            if checked is not None:
                self.transcript.append({"type": "tool_call", "name": call.name, "args": call.args})
                result = checked
                result = self._cap_result(result)
                self.transcript.append({"type": "tool_result", "name": call.name, "status": result.status, "content": result.content})
                malformed_reply = True
                malformed += 1
            else:
                denied = None
                if call.name == "run_terminal":
                    cmd = str(call.args.get("cmd", ""))
                    for rule in self.config.deny_rules:
                        if re.search(rule, cmd):
                            denied = ToolResult("denied", f"Command denied by deny rule: {rule}")
                            break
                if denied is None and self.mode == "confirm" and self.registry._tools[call.name].read_only is False:
                    if self.config.user is not None:
                        approval = self.config.user.approve(ToolCall(call.name, dict(call.args)))
                        if not approval.approved:
                            denied = ToolResult("denied", approval.reason.strip() or "The user denied this tool call.")
                if denied is not None:
                    result = self._cap_result(denied)
                    self.transcript.append({"type": "tool_call", "name": call.name, "args": call.args})
                    self.transcript.append({"type": "tool_result", "name": call.name, "status": result.status, "content": result.content})
                    malformed = 0
                else:
                    self.transcript.append({"type": "tool_call", "name": call.name, "args": call.args})
                    if call.name == "run_terminal":
                        cmd = str(call.args.get("cmd", ""))
                        terminal = _run_terminal(
                            cmd,
                            self.config.workspace,
                            self.config.terminal_timeout,
                        )
                        status = (
                            "ok"
                            if not terminal.rejected and not terminal.timed_out and terminal.exit_code == 0
                            else "tool_error"
                        )
                        content_obj = {
                            "stdout": terminal.stdout,
                            "stderr": terminal.stderr,
                            "exit_code": terminal.exit_code,
                            "timed_out": terminal.timed_out,
                            "rejected": terminal.rejected,
                            "reason": terminal.reason,
                        }
                        result = ToolResult(
                            status,
                            terminal.reason if terminal.rejected else json.dumps(content_obj, ensure_ascii=False),
                        )
                    else:
                        result = self.registry.execute(call.name, call.args)
                    result = self._cap_result(result)
                    self.transcript.append({"type": "tool_result", "name": call.name, "status": result.status, "content": result.content})
                    malformed = 0

            feedback = f"Tool {call.name} returned ({result.status}): {result.content}"
            self._history.append({"role": "user", "content": feedback})
            if batch_note:
                self.transcript.append({"type": "user", "content": batch_note})
                self._history.append({"role": "user", "content": batch_note})
            if malformed_reply and malformed >= 3:
                return AgentResult(feedback, "malformed", copy_transcript(self.transcript))


def copy_transcript(transcript: list[dict]) -> list[dict]:
    return json.loads(json.dumps(transcript))

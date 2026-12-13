"""OpenCode CLI adapter.

Windows finding (see code/diagnostics/message_delivery_report.json):

    `opencode.cmd` is a cmd.exe shim. When subprocess passes a prompt that
    contains newlines or double quotes, cmd.exe re-parses the command line and
    the model receives only part of it (or nothing at all). The JSON event
    stream is still well formed, so the old adapter reported ``ok=True`` with
    text like "There's no question in your message".

    Invoking the packaged `opencode.exe` directly delivers the full prompt
    byte-for-byte. This adapter therefore refuses to run through a .cmd/.bat
    shim and resolves the real executable instead.

Parsing rules:
  * newline-delimited JSON events on stdout, UTF-8
  * assistant text lives in {"type":"text","part":{"type":"text","text":...}}
  * text is grouped per messageID so multi-step runs can be split into
    independent candidate messages for strict JSON extraction
  * usage comes from {"type":"step_finish","part":{"tokens":{...},"cost":...}}
  * {"type":"error","error":{...}} events are surfaced, never swallowed
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SHIM_SUFFIXES = {".cmd", ".bat"}


@dataclass
class LLMResult:
    ok: bool
    text: str
    chunks: list[dict[str, str]] = field(default_factory=list)
    raw: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_read_tokens: int = 0
    reported_total_tokens: Optional[int] = None
    cost: float = 0.0
    error: Optional[str] = None
    provider: str = ""
    model: str = ""
    conversation_id: str = ""
    structured_output: Optional[dict[str, Any]] = None
    returncode: Optional[int] = None
    timed_out: bool = False
    executable: str = ""
    duration_ms: int = 0
    prompt_chars: int = 0
    stderr_tail: str = ""

    @property
    def total_tokens(self) -> int:
        if self.reported_total_tokens is not None:
            return int(self.reported_total_tokens)
        return self.input_tokens + self.output_tokens + self.reasoning_tokens


def find_opencode_executable() -> str:
    """Resolve a directly executable opencode binary, never a cmd.exe shim."""
    override = os.environ.get("ORCHESTRATE_OPENCODE_BIN")
    if override:
        p = Path(override)
        if p.exists() and p.suffix.lower() not in SHIM_SUFFIXES:
            return str(p)
        raise RuntimeError(
            f"ORCHESTRATE_OPENCODE_BIN={override!r} is missing or is a cmd.exe shim; "
            "point it at opencode.exe"
        )

    candidates: list[Path] = []

    # 1) a real .exe already on PATH
    for name in ("opencode.exe", "opencode"):
        found = shutil.which(name)
        if found and Path(found).suffix.lower() not in SHIM_SUFFIXES:
            candidates.append(Path(found))

    # 2) derive from the npm shim location: <npm>/opencode.cmd -> <npm>/node_modules/@opencode/cli/bin/opencode.exe
    shim = shutil.which("opencode.cmd") or shutil.which("opencode.bat")
    if shim:
        npm_dir = Path(shim).parent
        candidates.append(npm_dir / "node_modules" / "@opencode" / "cli" / "bin" / "opencode.exe")
        candidates.append(npm_dir / "node_modules" / "@opencode-ai" / "cli" / "bin" / "opencode.exe")

    # 3) default global npm locations
    for env_key in ("APPDATA", "LOCALAPPDATA"):
        base = os.environ.get(env_key)
        if base:
            candidates.append(Path(base) / "npm" / "node_modules" / "@opencode" / "cli" / "bin" / "opencode.exe")

    for c in candidates:
        if c.exists() and c.is_file() and c.suffix.lower() not in SHIM_SUFFIXES:
            return str(c)
    raise RuntimeError(
        "No directly executable opencode binary found. Install the CLI or set "
        "ORCHESTRATE_OPENCODE_BIN to the packaged opencode.exe. cmd.exe shims "
        "(.cmd/.bat) truncate multi-line prompts and must not be used."
    )


class OpenCodeCLIProvider:
    provider_name = "opencode-cli"

    def __init__(
        self,
        model: str = "opencode/big-pickle",
        timeout: int = 120,
        executable: Optional[str] = None,
        extra_args: Optional[list[str]] = None,
    ):
        self.model = model
        self.timeout = timeout
        self._executable = executable
        self.extra_args = list(extra_args or [])
        self.last_executable = ""

    # -- capability -----------------------------------------------------
    def resolve(self) -> str:
        if self._executable is None:
            self._executable = find_opencode_executable()
        return self._executable

    def available(self) -> bool:
        try:
            exe = self.resolve()
            r = subprocess.run([exe, "--version"], capture_output=True, timeout=20)
            return r.returncode == 0
        except Exception:
            return False

    # -- call -----------------------------------------------------------
    def run_text(self, prompt: str, workdir: Optional[str] = None,
                 json_schema: Optional[dict[str, Any]] = None) -> LLMResult:
        started = time.perf_counter()
        try:
            exe = self.resolve()
        except Exception as e:  # noqa: BLE001
            return LLMResult(ok=False, text="", error=f"executable_unavailable: {e}", model=self.model,
                             prompt_chars=len(prompt))
        self.last_executable = exe

        base = ["run", "--format", "json", "--archived", "--model", self.model, *self.extra_args, prompt]
        cmd = [exe, *base]
        env = os.environ.copy()
        env.setdefault("OPENCODE_DISABLE_PROJECT_CONFIG", "1")
        env.setdefault("OPENCODE_DISABLE_CLAUDE_CODE_SKILLS", "1")

        td_cm = None
        if workdir is None:
            td_cm = tempfile.TemporaryDirectory(prefix="orch-llm-")
            workdir = td_cm.name
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self.timeout,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                shell=False,
            )
            stdout_bytes, stderr_bytes, rc = r.stdout, r.stderr, r.returncode
            timed_out = False
        except subprocess.TimeoutExpired as e:
            stdout_bytes = e.stdout or b""
            stderr_bytes = e.stderr or b""
            rc = None
            timed_out = True
        except Exception as e:  # noqa: BLE001
            return LLMResult(ok=False, text="", error=f"spawn_failed: {type(e).__name__}: {e}",
                             model=self.model, executable=exe, prompt_chars=len(prompt),
                             duration_ms=int((time.perf_counter() - started) * 1000))
        finally:
            if td_cm is not None:
                td_cm.cleanup()

        stdout = stdout_bytes.decode("utf-8", "replace") if isinstance(stdout_bytes, bytes) else (stdout_bytes or "")
        stderr = stderr_bytes.decode("utf-8", "replace") if isinstance(stderr_bytes, bytes) else (stderr_bytes or "")

        raw: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        chunks: list[dict[str, str]] = []
        order: list[str] = []
        inp = outp = reasoning = cached = 0
        cost = 0.0
        unparsed_lines = 0
        for line in stdout.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                unparsed_lines += 1
                continue
            if not isinstance(obj, dict):
                unparsed_lines += 1
                continue
            raw.append(obj)
            t = obj.get("type")
            part = obj.get("part") or {}
            if t == "text" and isinstance(part, dict) and part.get("type") == "text":
                mid = str(part.get("messageID") or "")
                if mid not in order:
                    order.append(mid)
                    chunks.append({"message_id": mid, "text": ""})
                idx = order.index(mid)
                chunks[idx]["text"] += part.get("text") or ""
            elif t == "error":
                e = obj.get("error") or {}
                errors.append({"type": e.get("type"), "message": (e.get("message") or "")[:400]})
            elif t == "step_finish" and isinstance(part, dict):
                tokens = part.get("tokens") or {}
                inp += int(tokens.get("input", 0) or 0)
                outp += int(tokens.get("output", 0) or 0)
                reasoning += int(tokens.get("reasoning", 0) or 0)
                cached += int((tokens.get("cache") or {}).get("read", 0) or 0)
                try:
                    cost += float(part.get("cost", 0) or 0)
                except Exception:
                    pass

        text = "\n".join(c["text"].strip() for c in chunks if c["text"].strip()).strip()
        ok = bool(text) and rc == 0
        error: Optional[str] = None
        if timed_out:
            error = f"timeout after {self.timeout}s"
        elif not text:
            detail = errors[0].get("message") if errors else ""
            error = f"no_text_returncode_{rc}" + (f": {detail}" if detail else "")
            if stderr.strip():
                error += f" stderr={stderr.strip()[-200:]}"
        elif rc != 0:
            error = f"nonzero_exit_{rc}_but_text_present"

        return LLMResult(
            ok=ok,
            text=text,
            chunks=chunks,
            raw=raw,
            errors=errors,
            input_tokens=inp,
            output_tokens=outp,
            reasoning_tokens=reasoning,
            cached_read_tokens=cached,
            cost=cost,
            error=error,
            provider="opencode-cli",
            model=self.model,
            returncode=rc,
            timed_out=timed_out,
            executable=exe,
            duration_ms=int((time.perf_counter() - started) * 1000),
            prompt_chars=len(prompt),
            stderr_tail=stderr.strip()[-500:],
        )


def find_antigravity_executable() -> str:
    """Resolve the directly executable Antigravity CLI binary (`agy.exe` / `agy`)."""
    override = os.environ.get("ORCHESTRATE_AGY_BIN")
    if override:
        p = Path(override)
        if p.exists() and p.is_file() and p.suffix.lower() not in SHIM_SUFFIXES:
            return str(p)
        raise RuntimeError(f"ORCHESTRATE_AGY_BIN={override!r} is missing or invalid")

    candidates: list[Path] = []
    for name in ("agy.exe", "agy"):
        found = shutil.which(name)
        if found and Path(found).suffix.lower() not in SHIM_SUFFIXES:
            candidates.append(Path(found))

    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "agy" / "bin" / "agy.exe")
    candidates.append(Path.home() / ".local" / "bin" / "agy")

    for c in candidates:
        if c.exists() and c.is_file() and c.suffix.lower() not in SHIM_SUFFIXES:
            return str(c)
    raise RuntimeError(
        "Antigravity CLI (`agy`) binary not found on PATH or in %LOCALAPPDATA%\\agy\\bin\\agy.exe."
    )


def check_antigravity_quota(executable: Optional[str] = None, timeout: int = 20) -> dict[str, Any]:
    """Query `agy usage --json` and return remaining quota fraction/percentage."""
    try:
        exe = executable or find_antigravity_executable()
        r = subprocess.run(
            [exe, "usage", "--json"],
            capture_output=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            shell=False,
        )
        stdout = (r.stdout or b"").decode("utf-8", "replace").strip()
        if r.returncode != 0 or not stdout:
            return {"ok": False, "error": f"rc={r.returncode}"}
        env = json.loads(stdout)
        groups = ((env.get("command") or {}).get("data") or {}).get("groups") or []
        buckets = []
        min_frac: Optional[float] = None
        reset_time: Optional[str] = None
        for g in groups:
            for b in g.get("buckets") or []:
                frac = b.get("remaining_fraction")
                if frac is not None:
                    f = float(frac)
                    if min_frac is None or f < min_frac:
                        min_frac = f
                        reset_time = b.get("reset_time")
                buckets.append({
                    "group": g.get("name"),
                    "id": b.get("id"),
                    "name": b.get("name"),
                    "remaining_fraction": frac,
                    "reset_time": b.get("reset_time"),
                })
        return {
            "ok": min_frac is not None,
            "remaining_fraction": min_frac,
            "remaining_pct": round(min_frac * 100.0, 2) if min_frac is not None else None,
            "reset_time": reset_time,
            "buckets": buckets,
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def parse_antigravity_envelope(stdout: str, rc: Optional[int], timed_out: bool,
                               timeout: int, model: str, exe: str,
                               duration_ms: int, prompt_chars: int, stderr: str) -> LLMResult:
    """Parse `agy -p ... --output-format json` stdout into an LLMResult."""
    raw_list: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    envelope: Optional[dict[str, Any]] = None

    stripped = (stdout or "").strip()
    if stripped:
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                envelope = obj
                raw_list.append(obj)
        except Exception:
            for line in stripped.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        raw_list.append(obj)
                        envelope = obj
                except Exception:
                    continue

    if envelope is None:
        err = f"timeout after {timeout}s" if timed_out else f"invalid_json_envelope_rc_{rc}"
        if stderr.strip():
            err += f": {stderr.strip()[-250:]}"
        return LLMResult(
            ok=False,
            text="",
            raw=raw_list,
            errors=[{"type": "parse_error", "message": err}],
            error=err,
            provider="antigravity-cli",
            model=model,
            returncode=rc,
            timed_out=timed_out,
            executable=exe,
            duration_ms=duration_ms,
            prompt_chars=prompt_chars,
            stderr_tail=stderr.strip()[-500:],
        )

    usage = envelope.get("usage") or {}
    inp = int(usage.get("input_tokens", 0) or 0)
    outp = int(usage.get("output_tokens", 0) or 0)
    thinking = int(usage.get("thinking_tokens", 0) or 0)
    cached = int(usage.get("cache_read_tokens", 0) or 0)
    rep_total = usage.get("total_tokens")
    rep_total_int = int(rep_total) if rep_total is not None else (inp + outp)

    status = str(envelope.get("status") or "").upper()
    conv_id = str(envelope.get("conversation_id") or "")
    env_error = envelope.get("error")
    if env_error:
        errors.append({"type": "antigravity_error", "message": str(env_error)[:400]})

    struct_out = envelope.get("structured_output")
    resp_text = str(envelope.get("response") or "").strip()
    if isinstance(struct_out, dict):
        text = json.dumps(struct_out, ensure_ascii=False, separators=(",", ":"))
    else:
        struct_out = None
        text = resp_text

    ok = (not timed_out) and rc == 0 and status == "SUCCESS" and bool(text)
    error: Optional[str] = None
    if timed_out:
        error = f"timeout after {timeout}s"
    elif env_error:
        error = str(env_error)[:400]
    elif status != "SUCCESS":
        error = f"status_{status or 'UNKNOWN'}"
    elif rc != 0:
        error = f"nonzero_exit_{rc}"
    elif not text:
        error = "empty_response"

    return LLMResult(
        ok=ok,
        text=text,
        chunks=[{"message_id": conv_id, "text": text}] if text else [],
        raw=raw_list,
        errors=errors,
        input_tokens=inp,
        output_tokens=outp,
        reasoning_tokens=thinking,
        cached_read_tokens=cached,
        reported_total_tokens=rep_total_int,
        cost=0.0,
        error=error,
        provider="antigravity-cli",
        model=model,
        conversation_id=conv_id,
        structured_output=struct_out,
        returncode=rc,
        timed_out=timed_out,
        executable=exe,
        duration_ms=duration_ms,
        prompt_chars=prompt_chars,
        stderr_tail=stderr.strip()[-500:],
    )


class AntigravityCLIProvider:
    """Programmatic Antigravity CLI (`agy -p`) adapter using direct subprocess."""

    provider_name = "antigravity-cli"

    def __init__(
        self,
        model: str = "gemini-4-hydrogen-low",
        timeout: int = 120,
        executable: Optional[str] = None,
        extra_args: Optional[list[str]] = None,
        clean_workdir: bool = True,
    ):
        self.model = model
        self.timeout = timeout
        self._executable = executable
        self.extra_args = list(extra_args or [])
        self.clean_workdir = clean_workdir
        self.last_executable = ""

    def resolve(self) -> str:
        if self._executable is None:
            self._executable = find_antigravity_executable()
        return self._executable

    def available(self) -> bool:
        try:
            exe = self.resolve()
            r = subprocess.run([exe, "--version"], capture_output=True, timeout=20, shell=False)
            return r.returncode == 0
        except Exception:
            return False

    def run_text(
        self,
        prompt: str,
        workdir: Optional[str] = None,
        json_schema: Optional[dict[str, Any]] = None,
    ) -> LLMResult:
        started = time.perf_counter()
        try:
            exe = self.resolve()
        except Exception as e:  # noqa: BLE001
            return LLMResult(
                ok=False, text="", error=f"executable_unavailable: {e}",
                provider=self.provider_name, model=self.model, prompt_chars=len(prompt),
            )
        self.last_executable = exe

        cmd = [
            exe,
            "-p", prompt,
            "--output-format", "json",
            "--model", self.model,
            "--disable-slash-commands",
            "--print-timeout", f"{self.timeout}s",
        ]
        schema_file: Optional[Path] = None
        td_cm = None
        if workdir is None and self.clean_workdir:
            td_cm = tempfile.TemporaryDirectory(prefix="orch-agy-")
            workdir = td_cm.name

        try:
            if json_schema is not None:
                schema_str = json.dumps(json_schema, ensure_ascii=False, separators=(",", ":"))
                # Keep well below Windows CreateProcess 32K char limit; pass file path if huge
                if len(prompt) + len(schema_str) > 26000 and workdir is not None:
                    schema_file = Path(workdir) / "decision_schema.json"
                    schema_file.write_text(schema_str, encoding="utf-8")
                    cmd.extend(["--json-schema", str(schema_file)])
                else:
                    cmd.extend(["--json-schema", schema_str])
            cmd.extend(self.extra_args)

            r = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self.timeout + 15,
                cwd=workdir,
                stdin=subprocess.DEVNULL,
                shell=False,
            )
            stdout_bytes, stderr_bytes, rc = r.stdout, r.stderr, r.returncode
            timed_out = False
        except subprocess.TimeoutExpired as e:
            stdout_bytes = e.stdout or b""
            stderr_bytes = e.stderr or b""
            rc = None
            timed_out = True
        except Exception as e:  # noqa: BLE001
            return LLMResult(
                ok=False, text="", error=f"spawn_failed: {type(e).__name__}: {e}",
                provider=self.provider_name, model=self.model, executable=exe,
                prompt_chars=len(prompt), duration_ms=int((time.perf_counter() - started) * 1000),
            )
        finally:
            if schema_file is not None and schema_file.exists():
                try:
                    schema_file.unlink()
                except Exception:
                    pass
            if td_cm is not None:
                td_cm.cleanup()

        stdout = stdout_bytes.decode("utf-8", "replace") if isinstance(stdout_bytes, bytes) else (stdout_bytes or "")
        stderr = stderr_bytes.decode("utf-8", "replace") if isinstance(stderr_bytes, bytes) else (stderr_bytes or "")
        return parse_antigravity_envelope(
            stdout=stdout,
            rc=rc,
            timed_out=timed_out,
            timeout=self.timeout,
            model=self.model,
            exe=exe,
            duration_ms=int((time.perf_counter() - started) * 1000),
            prompt_chars=len(prompt),
            stderr=stderr,
        )

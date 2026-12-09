"""error-explainer-api — explain programming errors with an LLM.

POST /explain takes a raw error message / stack trace and returns a
structured explanation produced by any OpenAI-compatible chat API
(OpenRouter by default). Configuration via environment:

    LLM_BASE_URL  default https://openrouter.ai/api/v1
    LLM_API_KEY   required, otherwise /explain answers 503
    LLM_MODEL     default openrouter/free

POST /patterns matches common errors against a built-in pattern library
— fully offline and deterministic, no LLM key needed.
"""

import json
import os
import re
import urllib.error
import urllib.request
from typing import List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

SERVICE = "error-explainer-api"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"

app = FastAPI(title=SERVICE, version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- errors
def error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    msg = first.get("msg", "Invalid input")
    return error_response(422, f"{loc}: {msg}" if loc else msg)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return error_response(exc.status_code, str(exc.detail))


# ---------------------------------------------------------------- models
class ExplainRequest(BaseModel):
    error: str = Field(..., min_length=1)
    language: Optional[str] = None
    context: Optional[str] = None


class ExplainResponse(BaseModel):
    explanation: str
    likely_cause: str
    fix_steps: List[str]
    severity: str


class PatternsResponse(BaseModel):
    matched: bool
    pattern: Optional[str] = None
    explanation: Optional[str] = None
    likely_cause: Optional[str] = None
    fix_steps: List[str] = []
    severity: Optional[str] = None


# ---------------------------------------------------------------- LLM
def llm_api_key_missing() -> Optional[JSONResponse]:
    if os.getenv("LLM_API_KEY", "").strip():
        return None
    return error_response(
        503,
        "LLM_API_KEY is not set. Set the LLM_API_KEY environment variable "
        "(and optionally LLM_BASE_URL / LLM_MODEL) and restart the service. "
        "Example: LLM_API_KEY=sk-... uvicorn app:app --port 8000",
    )


def llm_chat(system: str, user: str):
    """Call an OpenAI-compatible /chat/completions endpoint via urllib.

    Returns (content, None) on success or (None, JSONResponse) on failure.
    """
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:200] if exc.fp else ""
        return None, error_response(502, f"LLM upstream returned HTTP {exc.code}: {body}")
    except Exception as exc:  # network errors, timeouts, bad JSON, ...
        return None, error_response(502, f"LLM upstream unreachable: {exc}")
    try:
        return data["choices"][0]["message"]["content"], None
    except (KeyError, IndexError, TypeError):
        return None, error_response(502, "LLM upstream returned an unexpected response shape")


def parse_json_object(content: str):
    """Best-effort extraction of a JSON object from an LLM reply."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(text[start : end + 1])
                return value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                return None
    return None


# ---------------------------------------------------------------- offline pattern library
# (name, regex, explanation, likely_cause, fix_steps, severity)
# Order matters: specific patterns come before generic ones.
ERROR_PATTERNS = [
    (
        "module-not-found",
        r"ModuleNotFoundError|ImportError: No module named|Cannot find module|Module not found",
        "The interpreter could not find a module or package that the code imports.",
        "The package is not installed in the active environment, the import name is misspelled, or the module lives outside the module search path.",
        [
            "Install the package in the same environment that runs the code (e.g. pip install <package> / npm install <package>)",
            "Check the import spelling — the distribution name and the import name often differ",
            "Verify you are using the right virtualenv / interpreter",
        ],
        "medium",
    ),
    (
        "file-not-found",
        r"FileNotFoundError|No such file or directory|ENOENT",
        "The program tried to open a file or directory that does not exist at the given path.",
        "A wrong or relative path, a missing file, or the program is running from a different working directory than expected.",
        [
            "Print or log the absolute path being opened and check it exists",
            "Anchor relative paths to the script location instead of the working directory",
            "Create the file/directory first, or fix the path typo",
        ],
        "medium",
    ),
    (
        "connection-refused",
        r"ConnectionRefusedError|ECONNREFUSED|Connection refused|connection refused",
        "The program tried to open a network connection and the other side actively refused it.",
        "Nothing is listening on that host/port, the service is down, or a firewall is rejecting the connection.",
        [
            "Check the target service is actually running and listening on that port",
            "Verify host and port (a very common typo source)",
            "Test the connection outside the app (curl / nc) to isolate app vs network",
        ],
        "high",
    ),
    (
        "permission-denied",
        r"PermissionError|Permission denied|EACCES|Access is denied",
        "The operating system refused the operation because the process lacks permission.",
        "File/directory permissions, ownership, or the process running as a user without the needed rights.",
        [
            "Check ownership and permission bits on the target path (ls -l)",
            "Run with a user that owns the resource instead of defaulting to sudo",
            "On Windows, check the file is not locked by another process",
        ],
        "medium",
    ),
    (
        "address-in-use",
        r"Address already in use|EADDRINUSE|address already in use",
        "The program tried to bind a network port that another process already holds.",
        "A previous instance is still running, or another service uses the same port.",
        [
            "Find the process holding the port (lsof -i :<port> / netstat) and stop it",
            "Or pick a different port",
            "Make sure a dev server was not left running in another terminal",
        ],
        "medium",
    ),
    (
        "key-error",
        r"KeyError",
        "Code looked up a key in a dictionary/map that does not contain that key.",
        "The key is misspelled, the data shape differs from what the code expects, or an earlier step failed to populate the entry.",
        [
            "Log the dictionary's actual keys right before the lookup",
            "Use .get(key, default) when the key is legitimately optional",
            "Validate incoming data shape at the boundary",
        ],
        "medium",
    ),
    (
        "index-out-of-range",
        r"IndexError|IndexOutOfRangeException|ArrayIndexOutOfBoundsException|index out of range",
        "Code accessed a list/array at an index that does not exist.",
        "An off-by-one error, an empty collection, or a loop bound computed from the wrong length.",
        [
            "Log the collection length and the index being accessed",
            "Guard the access with a length check",
            "Check loop bounds, especially start/end slicing arithmetic",
        ],
        "medium",
    ),
    (
        "null-reference",
        r"NullPointerException|NoneType' object|Cannot read propert|Object reference not set|null reference|is not a function \(|of undefined|of null",
        "Code tried to use a null/None/undefined value as if it were a real object.",
        "A lookup or function returned null, an optional value was never set, or data arrived in an unexpected shape.",
        [
            "Find which variable is null by logging values just before the failing line",
            "Trace where that variable was supposed to be assigned",
            "Add an explicit null check with a meaningful error at the boundary",
        ],
        "high",
    ),
    (
        "undefined-variable",
        r"NameError|ReferenceError|is not defined|Undefined variable",
        "Code used a variable or name that was never defined in scope.",
        "A typo, a missing import/declaration, or the variable is defined in a different scope than where it is used.",
        [
            "Check the spelling of the name at the use site",
            "Make sure the import or declaration exists and runs before the use",
            "Check the variable is not trapped inside a function/block scope",
        ],
        "medium",
    ),
    (
        "syntax-error",
        r"SyntaxError|Syntax error|Unexpected token|Parsing error",
        "The code itself could not be parsed — it is not valid syntax for the language.",
        "A typo, an unbalanced bracket/quote, indentation damage from copy-paste, or syntax from a newer language version than the runtime supports.",
        [
            "Look at the exact line and column the parser reports — the real problem is often just before it",
            "Check brackets, quotes and indentation around that line",
            "Verify the runtime version supports the syntax used",
        ],
        "high",
    ),
    (
        "timeout",
        r"TimeoutError|ETIMEDOUT|timed out|timeout expired|deadline exceeded",
        "An operation took longer than the allowed time and was aborted.",
        "A slow or unreachable downstream service, an overloaded resource, or a timeout set too low for the workload.",
        [
            "Check whether the downstream service is healthy and reachable",
            "Measure how long the operation actually takes before raising the timeout",
            "Add retries with backoff for transient slowness instead of only raising limits",
        ],
        "high",
    ),
    (
        "out-of-memory",
        r"MemoryError|OutOfMemoryError|out of memory|JavaScript heap out of memory|OOM",
        "The process ran out of memory and was stopped or failed an allocation.",
        "Data larger than expected loaded at once, a leak, or an unbounded cache/buffer.",
        [
            "Process data in chunks/streams instead of loading everything at once",
            "Watch memory growth over time to spot a leak",
            "Raise the memory limit only after ruling out unbounded growth",
        ],
        "critical",
    ),
    (
        "recursion-limit",
        r"RecursionError|StackOverflowError|Maximum call stack size exceeded|maximum recursion depth",
        "A function called itself (directly or in a cycle) until the call stack ran out.",
        "A missing or unreachable base case, or two functions/events triggering each other in a loop.",
        [
            "Verify the recursion has a base case that is actually reached",
            "Log the arguments at each level to see why it does not converge",
            "Convert deep recursion to an explicit loop/stack if depth is inherent",
        ],
        "high",
    ),
    (
        "invalid-value",
        r"ValueError|invalid literal|InvalidArgumentException|NumberFormatException",
        "A value had the right type but unacceptable content for the operation.",
        "Unvalidated external input, a parsing assumption (format/locale) that does not hold, or data drift upstream.",
        [
            "Log the exact offending value",
            "Validate and sanitise input at the boundary, with the bad value in the error message",
            "Check format assumptions: whitespace, locale decimal separators, encodings",
        ],
        "medium",
    ),
    (
        "unicode-decode",
        r"UnicodeDecodeError|UnicodeEncodeError|invalid utf-8|character decoding failed",
        "Bytes were decoded (or encoded) with the wrong character encoding.",
        "The file/stream is not in the encoding the code assumes (often not UTF-8).",
        [
            "Detect the real encoding of the source (file/chardet) instead of assuming UTF-8",
            "Pass the encoding explicitly when opening files",
            "Normalise encodings at the system boundary",
        ],
        "medium",
    ),
    (
        "division-by-zero",
        r"ZeroDivisionError|division by zero|DivideByZeroException|ArithmeticException: / by zero",
        "Code divided by zero.",
        "A denominator computed from data became zero — often an empty collection's count or a missing value defaulting to 0.",
        [
            "Guard the division with a zero check that has a sensible fallback",
            "Trace why the denominator is zero — it often signals missing data upstream",
        ],
        "medium",
    ),
    (
        "type-error",
        r"TypeError|ClassCastException|Type mismatch",
        "An operation was applied to a value of an unexpected type.",
        "Data arrived in a different shape than the code assumes, or an argument was passed in the wrong position/type.",
        [
            "Log the actual type and value at the failure point",
            "Validate types at input boundaries",
            "Check argument order against the function signature",
        ],
        "medium",
    ),
    (
        "segfault",
        r"Segmentation fault|SIGSEGV|segfault",
        "The process crashed at the native level — a memory access violation.",
        "A bug in a native extension/library, corrupted state, or (rarely) faulty hardware.",
        [
            "Identify which native library was active from the crash trace/core dump",
            "Reproduce with a minimal input and update/binary-search extension versions",
            "Run under a debugger (gdb) or with fault handlers enabled for a native stack trace",
        ],
        "critical",
    ),
]


def match_error_pattern(error_text: str):
    """Return the first matching library entry as a dict, or None."""
    for name, regex, explanation, cause, steps, severity in ERROR_PATTERNS:
        if re.search(regex, error_text, re.IGNORECASE):
            return {
                "pattern": name,
                "explanation": explanation,
                "likely_cause": cause,
                "fix_steps": steps,
                "severity": severity,
            }
    return None


# ---------------------------------------------------------------- routes
@app.get("/")
def root():
    return {
        "service": SERVICE,
        "description": "Explain programming errors and stack traces with an LLM.",
        "endpoints": {
            "GET /": "Service info",
            "GET /health": "Health check",
            "POST /explain": "Explain an error {error, language?, context?}",
            "POST /patterns": "Match an error against the built-in offline pattern library {error} — no LLM key needed",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": SERVICE}


@app.post("/patterns")
def patterns(payload: ExplainRequest):
    """Offline match against the built-in pattern library. No LLM key."""
    hit = match_error_pattern(payload.error)
    if hit is None:
        return PatternsResponse(matched=False)
    return PatternsResponse(matched=True, **hit)


@app.post("/explain")
def explain(payload: ExplainRequest):
    missing = llm_api_key_missing()
    if missing is not None:
        return missing

    system = (
        "You are an expert debugging assistant. Explain the given programming "
        "error in plain language. Respond with ONLY a JSON object with these "
        "keys: explanation (string), likely_cause (string), fix_steps (array "
        "of step strings, most direct fix first), severity (one of: low, "
        "medium, high, critical). No markdown, no extra keys."
    )
    parts = [f"Error:\n{payload.error}"]
    if payload.language:
        parts.append(f"Language/runtime: {payload.language}")
    if payload.context:
        parts.append(f"Context:\n{payload.context}")
    content, failure = llm_chat(system, "\n\n".join(parts))
    if failure is not None:
        return failure

    parsed = parse_json_object(content)
    if parsed is None:
        return error_response(502, "LLM did not return valid JSON")
    severity = str(parsed.get("severity", "medium")).lower()
    if severity not in {"low", "medium", "high", "critical"}:
        severity = "medium"
    fix_steps = parsed.get("fix_steps") or []
    if isinstance(fix_steps, str):
        fix_steps = [fix_steps]
    return ExplainResponse(
        explanation=str(parsed.get("explanation", "")).strip(),
        likely_cause=str(parsed.get("likely_cause", "")).strip(),
        fix_steps=[str(step) for step in fix_steps],
        severity=severity,
    )

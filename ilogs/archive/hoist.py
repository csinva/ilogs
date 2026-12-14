"""hoist (ilogs v5 candidate, report 01b): move the long string values of JSON lines text out of the structure and code
them decoded, after it.

The LLM pays for JSON escapes (\\n, \\", \\\\) inside long strings, and the structure (keys, ids, numbers) is interleaved
with free text it predicts in a different mode. hoist rewrites JSON lines text as

    skeleton + "\\x1e\\x1e" + body

where the skeleton is the text with every hoisted string literal replaced by the marker '"\\x1e"' (a quoted raw control
character, which valid JSON never contains), and the body is the decoded value of each hoisted literal followed by
"\\n\\x1e", in order of appearance. A value literal (not a key) is hoisted when its decoded value has at least `t`
characters, contains no U+001E, and json.dumps(value, ensure_ascii=False) gives back the literal byte for byte, so no side
information is needed; other literals stay in place. Whitespace and everything else are untouched.

The rule is general: any text whose non-empty lines are each valid JSON is transformed; other text is returned unchanged
(flag False), as is text that already contains U+001E. hoist checks unhoist(out) == text before returning True.

    out, ok = hoist(text, t=64); assert (unhoist(out) if ok else out) == text
"""
import json

MARK = '"\x1e"'
SEP = "\x1e\x1e"
END = "\n\x1e"


def _literals(line):
    """(start, end) of every string literal in one JSON line (keys included): a scan that honours escapes."""
    out, i = [], line.find('"')
    while i >= 0:
        j = i + 1
        while True:
            k = line.find('"', j)
            if k < 0:
                raise ValueError("unterminated string")
            b = k - 1
            while b > i and line[b] == "\\":
                b -= 1
            if (k - 1 - b) % 2 == 0:  # an even number of backslashes before the quote: it closes the literal
                break
            j = k + 1
        out.append((i, k + 1))
        i = line.find('"', k + 1)
    return out


def _is_key(line, end):
    j = end
    while j < len(line) and line[j] in " \t\r":
        j += 1
    return j < len(line) and line[j] == ":"


def hoist(text, t=64):
    """(transformed text, True) for JSON lines text with at least one hoisted literal, else (text, False)."""
    if not text or "\x1e" in text:
        return text, False
    skel, body = [], []
    try:
        for line in text.split("\n"):
            if line.strip():
                json.loads(line)  # every non-empty line must be JSON
            parts, p = [], 0
            for a, b in _literals(line):
                if b - a - 2 < t or _is_key(line, b):
                    continue
                v = json.loads(line[a:b])
                if len(v) < t or "\x1e" in v or json.dumps(v, ensure_ascii=False) != line[a:b]:
                    continue
                parts += [line[p:a], MARK]
                body.append(v)
                p = b
            parts.append(line[p:])
            skel.append("".join(parts))
    except ValueError:
        return text, False
    if not body:
        return text, False
    out = "\n".join(skel) + SEP + "".join(v + END for v in body)
    return (out, True) if unhoist(out) == text else (text, False)


def unhoist(out):
    """The original text from hoist's output (outputs with the flag True)."""
    k = out.find(SEP)
    if k < 0 or not out.endswith(END):
        raise ValueError("not a hoisted text")
    skel, vals = out[:k], out[k + len(SEP):-len(END)].split(END)
    parts = skel.split(MARK)
    if len(parts) != len(vals) + 1:
        raise ValueError("hoisted strings do not match the markers")
    return parts[0] + "".join(json.dumps(v, ensure_ascii=False) + p for v, p in zip(vals, parts[1:]))

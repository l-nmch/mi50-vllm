from pathlib import Path

p = Path("/srv/patch-stage/bench/run_locked.sh")
s = p.read_text()
orig = s

# 1) model / draft overridable (defaults unchanged)
s = s.replace(
    "MODEL=/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR",
    'MODEL="${MODEL:-/models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR}"', 1)
s = s.replace(
    "DRAFT=/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR",
    'DRAFT="${DRAFT:-/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR}"', 1)

# 2) spec config overridable; default stays dflash n=7
default_spec = (
    'if [ -z "${SPEC_JSON:-}" ]; then\n'
    '  SPEC_JSON="{\\"method\\":\\"dflash\\",\\"model\\":\\"$DRAFT\\",\\"num_speculative_tokens\\":7,'
    '\\"kv_cache_dtype\\":\\"float16\\",\\"attention_backend\\":\\"CUSTOM\\"}"\n'
    'fi\n'
    'EXTRA_ARGS=(${EXTRA_ARGS:-})\n'
)
s = s.replace("SERVE_ARGS=(", default_spec + "SERVE_ARGS=(", 1)

old_spec_line = ('  --speculative-config "{\\"method\\":\\"dflash\\",\\"model\\":\\"$DRAFT\\",'
                 '\\"num_speculative_tokens\\":7,\\"kv_cache_dtype\\":\\"float16\\",'
                 '\\"attention_backend\\":\\"CUSTOM\\"}"')
if old_spec_line in s:
    s = s.replace(old_spec_line, '  --speculative-config "$SPEC_JSON"', 1)
else:
    # fall back: replace any line containing --speculative-config
    lines = s.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith("--speculative-config"):
            lines[i] = '  --speculative-config "$SPEC_JSON"'
            break
    s = "\n".join(lines) + "\n"

# 3) append EXTRA_ARGS to the serve args array (find the closing paren of SERVE_ARGS)
i = s.index("SERVE_ARGS=(")
j = s.index("\n)", i)
s = s[:j] + '\n  "${EXTRA_ARGS[@]}"' + s[j:]

assert s != orig
p.write_text(s)
print("run_locked patched:", "SPEC_JSON" in s, "EXTRA_ARGS" in s)

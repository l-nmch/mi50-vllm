#!/bin/bash
# find_str.sh — which binary contains the "wrong number of dimensions" schema error?
IMG=${IMG:-v31-dflash:car}
PAT=${PAT:-wrong number of dimensions}
docker run --rm "$IMG" bash -c "
for f in \$(find /usr/local/lib/python3.12/dist-packages/vllm /usr/local/lib/python3.12/dist-packages/torch -name '*.so' 2>/dev/null); do
  if grep -aq '$PAT' \"\$f\" 2>/dev/null; then echo \"HIT: \$f\"; fi
done
echo '--- python sources:'
grep -rn \"$PAT\" /usr/local/lib/python3.12/dist-packages/vllm --include=*.py 2>/dev/null | head -5
"

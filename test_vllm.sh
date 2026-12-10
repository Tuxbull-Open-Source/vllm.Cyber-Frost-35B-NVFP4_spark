#!/usr/bin/env bash
# test_vllm.sh — smoke test: models, text, vision, tool calling.
# Usage: bash test_vllm.sh [model]   (HOST/PORT overridable via env)
set -euo pipefail
HOST="${HOST:-localhost}"
PORT="${PORT:-8000}"
BASE_URL="http://${HOST}:${PORT}"
MODEL="${1:-Cyber-Frost-35B-NVFP4}"

echo "=== vLLM Test ==="
echo "Server: ${BASE_URL}"
echo "Model:  ${MODEL}"
echo ""

echo "--- GET /health ---"
curl -sS -o /dev/null -w "health: %{http_code}\n" "${BASE_URL}/health"

echo "--- GET /v1/models ---"
curl -sS "${BASE_URL}/v1/models" | python3 -m json.tool

echo ""
echo "--- POST /v1/chat/completions (text) ---"
curl -sS "${BASE_URL}/v1/chat/completions" -H "Content-Type: application/json" -d @- <<JSON | python3 -c "import sys,json;d=json.load(sys.stdin);c=d['choices'][0];print('finish:',c['finish_reason'],'| content:',repr(c['message'].get('content'))[:120])"
{"model":"${MODEL}","messages":[{"role":"user","content":"Reply with exactly one word: OK"}],"max_tokens":32,"temperature":0}
JSON

echo ""
echo "--- POST /v1/chat/completions (tool calling) ---"
curl -sS "${BASE_URL}/v1/chat/completions" -H "Content-Type: application/json" -d @- <<JSON | python3 -c "import sys,json;d=json.load(sys.stdin);c=d['choices'][0];print('finish:',c['finish_reason'],'| tool_calls:',json.dumps(c['message'].get('tool_calls')))"
{"model":"${MODEL}","tool_choice":"auto","max_tokens":128,"messages":[{"role":"user","content":"What is the weather in Zurich? Use the tool."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}
JSON

echo ""
echo "--- Vision: send a tiny red PNG, expect 'red' ---"
PNG_B64="$(python3 - <<'PY'
import base64,struct,zlib
def chunk(t,d):
    c=t+d
    return struct.pack(">I",len(d))+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
w=h=32; rgb=(220,20,20)
raw=b"".join(b"\x00"+bytes(rgb)*w for _ in range(h))
png=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b"")
print(base64.b64encode(png).decode())
PY
)"
curl -sS "${BASE_URL}/v1/chat/completions" -H "Content-Type: application/json" -d @- <<JSON | python3 -c "import sys,json;d=json.load(sys.stdin);m=d['choices'][0]['message'];print('content:',repr(m.get('content'))[:120])"
{"model":"${MODEL}","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"What single dominant color is this image? One word."},{"type":"image_url","image_url":{"url":"data:image/png;base64,${PNG_B64}"}}]}]}
JSON

echo ""
echo "=== Done ==="

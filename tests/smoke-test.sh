#!/usr/bin/env bash
# Smoke test of a translation-gateway image, run the way a deployment runs it: the container read-only, without
# capabilities and with a memory limit, on an internal Docker network, on the CPU (DEVICE=auto finds no GPU here).
# A throwaway client container (the same image) calls the API on that network.
#
# It checks the model list, then translates a fixed German text of three paragraphs: the English must be non-empty and
# keep the three paragraphs (no exact text is pinned, so a new model revision does not break it). The streamed
# translation must be the same text, and an unknown model and a text over the limit must be refused. The server is
# then left idle until it unloads the model (IDLE_TIMEOUT=3): its worker process must be gone, and the next request
# must load the model again. Prints the times and the container's memory before loading, with the model loaded and
# after the unload, then removes everything it created (by name). Nothing is published on the host.
#
# Usage: tests/smoke-test.sh <image>   (from anywhere; needs only docker)
#   SMOKE_NAME     prefix of the names of the containers and the network (default translation-gateway-smoke)
#   SMOKE_MEASURE  when 1, also times a page of text and the longest text accepted (100,000 characters)
set -euo pipefail

image=${1:?usage: smoke-test.sh <image>}
name=${SMOKE_NAME:-translation-gateway-smoke}
measure=${SMOKE_MEASURE:-0}
net=$name-net gateway=$name-gateway client=$name-client

cleanup() {
  docker rm -f "$gateway" "$client" >/dev/null 2>&1 || true
  docker network rm "$net" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create --internal "$net" >/dev/null
docker run -d --name "$gateway" --network "$net" --network-alias gateway \
  --read-only --tmpfs /tmp:size=16m --memory 2g --memory-swap 2g --pids-limit 256 \
  --cap-drop ALL --security-opt no-new-privileges:true --health-start-interval 1s \
  -e IDLE_TIMEOUT=3 "$image" >/dev/null
docker run -d --name "$client" --network "$net" --read-only --cap-drop ALL --security-opt no-new-privileges:true \
  --user 65534:65534 --entrypoint sleep "$image" infinity >/dev/null

status=
for _ in $(seq 60); do
  status=$(docker inspect -f '{{.State.Status}} {{.State.Health.Status}}' "$gateway")
  case "$status" in
    "running healthy") break ;;
    running*) sleep 1 ;;
    *) break ;;
  esac
done
if [ "$status" != "running healthy" ]; then
  docker logs "$gateway" 2>&1 | tail -50
  echo "the gateway did not become healthy: $status" >&2
  exit 1
fi

memory() { docker stats --no-stream --format '{{.MemUsage}}' "$gateway"; }
workers() { docker top "$gateway" -o pid,args | grep -c 'translation_gateway[.]worker' || true; }
client() { docker exec -i -e STEP="$1" -e MEASURE="$measure" "$client" python3 -I - <<<"$script"; }

script=$(cat <<'PY'
import json, os, time, urllib.error, urllib.request

BASE = "http://gateway:8000"
MODEL = "opus-mt-de-en"
GERMAN = """Die Stadtbibliothek öffnet am Montag nach dem Umbau wieder ihre Türen. Die Besucher finden dort mehr Platz \
zum Lesen und einen neuen Bereich für Kinder.

Der Umbau hat fast zwei Jahre gedauert. Die Kosten lagen am Ende etwas unter dem geplanten Betrag.

Für die ersten Wochen gelten längere Öffnungszeiten. Wer Fragen hat, kann sich an das Personal am Eingang wenden."""


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(BASE + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            return response.status, response.read().decode(), time.monotonic() - start
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), time.monotonic() - start


def chat(text, **extra):
    return {"model": MODEL, "messages": [{"role": "user", "content": text}], **extra}


def translate(text, label):
    status, body, took = call("POST", "/v1/chat/completions", chat(text))
    assert status == 200, (status, body)
    reply = json.loads(body)
    english = reply["choices"][0]["message"]["content"]
    usage = reply["usage"]
    print(f"{label}: {len(text)} characters in {took:.2f} s, {usage['prompt_tokens']} + "
          f"{usage['completion_tokens']} tokens, {len(english)} characters of English")
    assert english.strip() and usage["completion_tokens"] > 0
    return english


def paragraphs(text):
    return [p for p in text.split("\n\n") if p.strip()]


step = os.environ["STEP"]
if step == "first":
    status, body, _ = call("GET", "/v1/models")
    assert status == 200 and [m["id"] for m in json.loads(body)["data"]] == [MODEL], body
    status, body, _ = call("GET", "/health")
    assert json.loads(body)["models"][0]["loaded"] is False, body

    english = translate(GERMAN, "first request (loads the model)")
    print(english)
    assert len(paragraphs(english)) == 3, "the paragraphs were not kept"
    status, body, _ = call("GET", "/health")
    print("loaded:", json.loads(body)["models"][0])

    translate("Guten Morgen, wie geht es Ihnen?", "a short sentence")
    again = translate(GERMAN, "the same text again")
    assert again == english

    start = time.monotonic()
    request = urllib.request.Request(BASE + "/v1/chat/completions", method="POST",
                                     data=json.dumps(chat(GERMAN, stream=True)).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        assert response.headers["Content-Type"].startswith("text/event-stream")
        events = [line[6:] for line in response.read().decode().splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]", events[-3:]
    streamed = "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1])
    print(f"streamed: {len(events) - 1} chunks in {time.monotonic() - start:.2f} s")
    assert streamed == english, "the streamed translation differs"

    status, body, _ = call("POST", "/v1/chat/completions", dict(chat("Hallo"), model="opus-mt-xx-yy"))
    assert status == 404 and json.loads(body)["error"]["code"] == "model_not_found", (status, body)
    status, body, _ = call("POST", "/v1/chat/completions", chat("a" * 100_001))
    assert status == 400 and json.loads(body)["error"]["code"] == "input_too_long", (status, body)

    if os.environ.get("MEASURE") == "1":
        page = "\n\n".join([GERMAN] * 6)
        translate(page, "a page")
        longest = "\n\n".join([GERMAN] * (100_000 // (len(GERMAN) + 2)))
        english = translate(longest, "the longest text accepted")
        assert len(paragraphs(english)) == len(paragraphs(longest)), "the paragraphs were not kept"
elif step == "loaded":
    status, body, _ = call("GET", "/health")
    print(json.loads(body)["models"][0]["loaded"])
elif step == "again":
    english = translate(GERMAN, "after the unload (loads the model again)")
    assert len(paragraphs(english)) == 3
PY
)

echo "memory before loading: $(memory)"
client first
echo "memory with the model loaded: $(memory)"
[ "$(workers)" = 1 ] || { echo "no worker process with the model loaded" >&2; exit 1; }

unloaded=
for _ in $(seq 30); do
  if [ "$(client loaded)" = False ] && [ "$(workers)" = 0 ]; then
    unloaded=1
    break
  fi
  sleep 1
done
[ -n "$unloaded" ] || { docker logs "$gateway" 2>&1 | tail -20; echo "the model was not unloaded" >&2; exit 1; }
echo "memory after the idle unload: $(memory)"
client again
docker logs "$gateway" 2>&1 | tail -20
echo "smoke test passed"

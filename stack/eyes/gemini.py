"""One call: a video and a question to a Gemini video model on Vertex AI, JSON back.
Project and gcloud profile come from the environment (WATCH_PROJECT, CLOUDSDK_ACTIVE_CONFIG_NAME)."""
import base64
import json
import os
import subprocess
import urllib.error
import urllib.request

_token = None


def ask(video: str, prompt: str, schema: dict, model: str = "gemini-4-hydrogen", fps: float = 10.0) -> dict:
    global _token
    _token = _token or subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True, check=True).stdout.strip()
    body = {"contents": [{"role": "user", "parts": [
                {"inlineData": {"mimeType": "video/mp4", "data": base64.b64encode(open(video, "rb").read()).decode()}, "videoMetadata": {"fps": fps}},
                {"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json", "responseSchema": schema}}
    url = f"https://aiplatform.googleapis.com/v1/projects/{os.environ['WATCH_PROJECT']}/locations/global/publishers/google/models/{model}:generateContent"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {_token}", "Content-Type": "application/json"})
    try:
        out = json.load(urllib.request.urlopen(req, timeout=300))
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()[:1500]) from None
    return {"usage": out.get("usageMetadata", {}).get("totalTokenCount"), **json.loads(out["candidates"][0]["content"]["parts"][-1]["text"])}

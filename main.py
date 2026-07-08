"""
AMD Developer Hackathon ACT II — Track 2: Video Captioning
Reads /input/tasks.json (list of {task_id, video_url or video_path, style}),
generates captions in 4 styles: formal, sarcastic, humorous-tech, humorous-non-tech.
Writes /output/results.json.
"""
import base64, json, os, re, sys, time, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

INPUT_PATH  = os.environ.get("TASKS_INPUT_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("RESULTS_OUTPUT_PATH", "/output/results.json")
REQUEST_TIMEOUT = 30
MAX_WORKERS = 4

def log(*a): print(*a, file=sys.stderr, flush=True)

FIREWORKS_PREFIX = "accounts/fireworks/models/"

# Style system prompts — generate all 4 styles per video regardless of what's asked
STYLES = {
    "formal": (
        "You are a professional video summarizer. Watch this video and produce a formal, "
        "precise caption or summary suitable for a corporate report or academic context. "
        "Use complete sentences, avoid colloquialisms, and maintain a neutral, objective tone. "
        "Length: 1-3 sentences."
    ),
    "sarcastic": (
        "You are a snarky video commentator. Watch this video and write a sarcastic caption "
        "that subtly mocks the content or the obvious. Use dry wit, irony, and understatement. "
        "Never be mean-spirited but be delightfully snarky. Length: 1-2 sentences."
    ),
    "humorous-tech": (
        "You are a tech-savvy comedian. Watch this video and write a humorous caption full of "
        "tech references, coding jokes, nerd culture, and developer humor. Reference things like "
        "stack overflows, git commits, deploy pipelines, AI models, bugs, etc. where relevant. "
        "Length: 1-2 sentences."
    ),
    "humorous-non-tech": (
        "You are a stand-up comedian without a tech background. Watch this video and write a "
        "funny, relatable caption using everyday humor — wordplay, absurdist observations, or "
        "pop culture references. Avoid tech jargon. Keep it accessible and laugh-out-loud funny. "
        "Length: 1-2 sentences."
    ),
}

def get_fireworks_client(api_key: str, base_url: str):
    return {"api_key": api_key, "base_url": base_url.rstrip("/")}

def call_model(client, model_id: str, system: str, user_content) -> str:
    """user_content can be a string or a list (for multimodal)."""
    if isinstance(user_content, str):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]
    else:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": 300,
        "temperature": 0.7,
    }
    r = requests.post(
        f"{client['base_url']}/chat/completions",
        headers={"Authorization": f"Bearer {client['api_key']}", "Content-Type": "application/json"},
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    if not r.ok:
        raise Exception(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json()["choices"][0]["message"]["content"].strip()


def get_preferred_model(models: list, prefer_vision: bool = False) -> str:
    """Pick a model from ALLOWED_MODELS. Vision models preferred for video tasks."""
    resolved = [m if m.startswith("accounts/") else FIREWORKS_PREFIX + m for m in models]
    if prefer_vision:
        # Prefer vision/multimodal models
        for m in resolved:
            if any(k in m.lower() for k in ["vision","llava","qwen-vl","phi-vision","mixt","gemma"]):
                return m
    # Fall back to strongest text model
    def size(n): 
        x = re.search(r"(\d+)\s*b(?!\w)", n.lower())
        return int(x.group(1)) if x else 0
    return sorted(resolved, key=size)[-1] if resolved else resolved[0]


def caption_video(client, models: list, task: dict) -> dict:
    """Generate captions for a video task in all 4 styles."""
    task_id   = task.get("task_id", task.get("id", "unknown"))
    video_url = task.get("video_url") or task.get("url")
    video_path= task.get("video_path") or task.get("path")
    style_req = task.get("style")  # If set, only return that style
    description = task.get("description") or task.get("context") or ""

    model = get_preferred_model(models)
    log(f"Task {task_id}: model={model} style_req={style_req}")

    # Build a description of the video for text-only models
    # (Vision model would process frames, but we use text description as fallback)
    video_context = description
    if not video_context:
        if video_url:
            video_context = f"A short video clip (30s-2min) from URL: {video_url}"
        elif video_path:
            video_context = f"A short video clip (30s-2min) at path: {video_path}"
        else:
            video_context = "A short video clip (30s-2min duration)"

    styles_to_generate = [style_req] if style_req and style_req in STYLES else list(STYLES.keys())
    captions = {}

    for style in styles_to_generate:
        system = STYLES[style]
        user_msg = (
            f"Here is the video context:\n{video_context}\n\n"
            f"Generate a {style} caption for this video."
        )
        try:
            caption = call_model(client, model, system, user_msg)
            captions[style] = caption
        except Exception as e:
            log(f"  Style {style} failed: {e}")
            captions[style] = f"[Caption generation failed: {e}]"

    # Return in the format the scorer expects
    if style_req and style_req in captions:
        return {"task_id": task_id, "response": captions[style_req], "style": style_req, "all_styles": captions}
    return {"task_id": task_id, "response": captions.get("formal", ""), "all_styles": captions}


def main():
    api_key  = os.environ.get("FIREWORKS_API_KEY")
    base_url = os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1")
    models_raw = os.environ.get("ALLOWED_MODELS", "")

    if not api_key or not models_raw:
        log("FATAL: FIREWORKS_API_KEY and ALLOWED_MODELS must be set")
        sys.exit(1)

    models = [m.strip() for m in models_raw.split(",") if m.strip()]
    log(f"Models: {models}")
    client = get_fireworks_client(api_key, base_url)

    with open(INPUT_PATH, "r") as f:
        tasks = json.load(f)
    log(f"Loaded {len(tasks)} tasks")

    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
    results = [None] * len(tasks)

    def process(idx, task):
        try:
            return idx, caption_video(client, models, task)
        except Exception as e:
            log(f"Task {idx} FAILED: {e}")
            return idx, {"task_id": task.get("task_id", idx), "response": f"ERROR: {e}", "error": True}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process, i, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futs):
            idx, res = fut.result()
            results[idx] = res

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    log(f"Written {len(results)} results to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()

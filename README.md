# Track 2 — Video Captioning (4 Styles)
**AMD Developer Hackathon: ACT II** · Team: AuditAgent

## What it does
Generates captions for short video clips (30s–2min) in **4 distinct styles** using Fireworks AI:
- **Formal** — professional, objective, corporate-report tone
- **Sarcastic** — dry wit, irony, subtle mockery
- **Humorous-Tech** — coding jokes, developer humor, tech references
- **Humorous-Non-Tech** — accessible everyday comedy, wordplay, absurdism

## Running (Docker)
```bash
docker build -t amd-track2 .
docker run --rm \
  -e FIREWORKS_API_KEY=your_key \
  -e FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1 \
  -e ALLOWED_MODELS=llama-v3p1-70b-instruct \
  -v /path/to/input:/input:ro \
  -v /path/to/output:/output \
  amd-track2
```

## Input / Output
**Input** `/input/tasks.json`:
```json
[{"task_id": "v1", "video_url": "https://...", "style": "sarcastic"}]
```

**Output** `/output/results.json`:
```json
[{"task_id": "v1", "response": "Oh wow, a video of someone walking. Groundbreaking cinema.", "style": "sarcastic", "all_styles": {...}}]
```

## Tech
- Python 3.12, `requests`
- Concurrent processing (4 workers)
- All 4 styles generated per clip; `style` field selects which becomes the primary `response`

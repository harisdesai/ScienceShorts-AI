
# ScienceShorts AI — Engineering Rules

## Project Goal
Build a free, local AI pipeline for generating original science-based YouTube Shorts with human approval before publishing.

## Hardware Constraints
- Intel i5-12500H
- NVIDIA RTX 3050 4GB VRAM
- 16GB RAM
- Windows 11
- Python 3.11

## Development Rules
- Inspect existing files before making changes.
- Implement one feature at a time.
- Avoid unnecessary dependencies and overengineering.
- Explain important changes concisely.
- Ask before major architectural changes.
- Never install packages without approval.
- Use modular, maintainable Python code.
- Test each component independently.

## Resource Management
- Prefer lightweight local AI models.
- Run heavy AI workloads sequentially.
- Release model resources after inference.
- Support CPU fallback where practical.
- Avoid unnecessary disk usage.

## Technology Stack
- Python 3.11
- Ollama
- ComfyUI
- Stable Diffusion 1.5
- Kokoro TTS
- FFmpeg
- Faster Whisper
- SQLite
- YouTube Data API v3

## Security
- Never hardcode credentials.
- Store secrets in environment variables.
- Exclude credentials, models and generated media from Git.
- Do not expose local services publicly.
- Never upload videos without explicit human approval.

## Content Quality
- Generate original scripts and visuals.
- Verify scientific claims using reliable sources.
- Clearly distinguish facts from hypothetical scenarios.
- Use commercially permitted models and assets.
- Avoid misleading titles and repetitive content.
- Follow YouTube monetization and disclosure policies.

## Token Efficiency
- Read only relevant files.
- Avoid repeating previous explanations.
- Do not rewrite working code unnecessarily.
- Keep responses concise.
- Stop after completing the requested task.
- Never implement future phases without approval.

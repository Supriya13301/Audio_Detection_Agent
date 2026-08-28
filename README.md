# 🎧 Local Audio Detection ReAct Agent

A fully **local, offline** audio-forensics pipeline for exam-proctoring style audio review. Every component — acoustic analysis, vector search, and reasoning — runs on your machine with **Ollama**; no audio ever leaves the device and no cloud API is required.

The system chunks an audio file, extracts acoustic evidence from each chunk with a lightweight signal-processing classifier, retrieves each student's own historical observations from a local vector store, and hands all of that to a bounded **LangGraph ReAct agent** that reasons over the evidence and decides how to label the chunk.

Two front ends are included:
- **`streamlit_app.py`** — a full browser UI ("audio forensics console") for uploading audio, watching the pipeline run, and exploring per-chunk decisions.
- **`src/runner_audio_agent.py`** — a CLI runner for scripted / batch use.

---

## How it works

```
Upload / File
     │
     ▼
Validate  (format, duration)
     │
     ▼
Preprocess  (mono, 16 kHz, 16-bit PCM WAV)
     │
     ▼
Chunk  (5s windows, 1s overlap)
     │
     ▼
Acoustic Analysis  (energy / spectral / heuristic classifier)
     │
     ▼
Student-Scoped Semantic Search  (ChromaDB + nomic-embed-text)
     │
     ▼
LangGraph ReAct Reasoning  (qwen3.5:9b via Ollama)
     │
     ▼
Label · Store · Next Chunk
     │
     ▼
Structured JSON Report
```

### The reasoning loop

The acoustic detector is deliberately lightweight and fully offline — energy/silence (VAD-like) analysis, spectral features, and a heuristic event classifier. It produces a candidate event label and a confidence score per chunk.

The Ollama model never touches raw audio. It only receives structured acoustic evidence (event, confidence) plus semantically retrieved historical observations **for that same student**, and reasons over whether the current observation is consistent with that history. At each step it can choose one of:

| Action | Meaning |
|---|---|
| `REANALYZE` | Re-run acoustic analysis before deciding (used for low-confidence or ambiguous evidence) |
| `LABEL` | Accept the current evidence and assign a final label |
| `REVIEW` | Flag the chunk for human review (e.g. evidence contradicts recent history for this student) |
| `END` | Stop reasoning about this chunk |

The loop is bounded (`max_react_steps`, default `3`) so a chunk can never reason indefinitely. Labeled chunks are stored back into the student's semantic history, so later chunks — and later audio files for the same student — are reasoned about with full context of what came before.

> This is a prototype detector, not a production-grade forensic classifier. The ReAct loop and student-scoped memory are real, but the acoustic classifier should be replaced with a trained sound-event model if higher detection accuracy is required.

---

## Architecture

```
src/
├── audio/
│   ├── validator.py     # format + duration checks
│   ├── preprocess.py    # normalize to mono/16kHz/16-bit WAV
│   ├── chunker.py       # fixed-window chunking with overlap
│   └── analyzer.py      # heuristic acoustic event classifier
├── agent/
│   ├── state.py          # LangGraph shared state (TypedDict)
│   ├── graph.py           # LangGraph ReAct graph (9 nodes)
│   ├── ollama_reasoner.py # local LLM reasoning client
│   └── agent.py           # wires store + reasoner + graph together
├── rag/
│   └── store.py          # ChromaDB-backed, student-scoped semantic store
├── report.py              # JSON report writer (CLI path)
└── runner_audio_agent.py  # CLI entry point

streamlit_app.py           # browser UI
```

### LangGraph flow

```
START → retrieve → analyze → semantic_search → reason ──┬─→ reanalyze ─┐
                                                          │              │
                                                          ├─→ label ────┤ (loops back to semantic_search)
                                                          │      │
                                                          └─→ END       ▼
                                                                 store → update_context → next_chunk ─┬─→ retrieve (next chunk)
                                                                                                        └─→ END
```

### Event labels

`KEYBOARD` · `HUMAN_SPEECH` · `MULTIPLE_VOICES` · `VEHICLE_NOISE` · `ENVIRONMENTAL_NOISE` · `SILENCE` · `OTHER`

### Confidence bands

- **Low** — below `0.60` → typically triggers `REANALYZE`
- **Medium** — `0.60`–`0.79`
- **High** — `0.80` and above

Thresholds are configurable in `runner_audio_agent.py` / `streamlit_app.py`.

---

## Prerequisites

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) on your `PATH` (used by `pydub` for MP3/M4A/OGG/FLAC/AAC support — WAV works without it)
- [Ollama](https://ollama.com/) installed and running locally

Pull the two required local models:

```bash
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

Start the Ollama server:

```bash
ollama serve
```

---

## Setup

### Windows

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install streamlit
```

### macOS / Linux

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install streamlit
```

---

## Usage

### Streamlit app (recommended)

```bash
streamlit run streamlit_app.py
```

Enter a **Student ID** (this scopes semantic retrieval — a student's history is never used as context for another student), upload a `.wav` / `.mp3` / `.m4a` / `.ogg` / `.flac` file, and click **Run Local Audio Agent**. The UI shows the live pipeline stages, per-chunk decisions, semantic-context matches, and a downloadable JSON report.

### CLI

```bash
python -m src.runner_audio_agent --audio path/to/test.wav --student-id "Student A"
```

Output ends with a run summary:

```
========================================
FINAL PIPELINE SUMMARY
========================================
Student: Student A
Report: data/audio_reports/audio_xxxxxxxxxx_report.json
Chunks processed: 3
Chunks with semantic context: 3
Chunks requiring review: 2
Chunks reanalyzed: 0

Label summary:
  ENVIRONMENTAL_NOISE: 2
  HUMAN_SPEECH: 1

Done.
```

---

## Output

| Artifact | Location |
|---|---|
| Preprocessed audio | `data/processed_audio/<audio_id>.wav` |
| Chunked segments | `data/audio_chunks/<audio_id>/chunk_XXXX.wav` |
| Vector index | `data/chroma/` |
| Final report | `data/audio_reports/<audio_id>_report.json` |

### Report shape

```json
{
  "project": "Local Audio Detection ReAct Agent with Student-Scoped Semantic RAG",
  "student_id": "Student A",
  "audio_file_id": "audio_2b471acc1e",
  "source_file": "...",
  "configuration": { "max_react_steps": 3, "low_confidence_threshold": 0.6, "...": "..." },
  "chunks_processed": 3,
  "review_required": 2,
  "chunks_with_semantic_context": 3,
  "chunks_reanalyzed": 0,
  "label_summary": { "HUMAN_SPEECH": 1, "ENVIRONMENTAL_NOISE": 2 },
  "results": [
    {
      "chunk_id": "chunk_0000",
      "start_timestamp": 0.0,
      "end_timestamp": 5.0,
      "detected_event": "HUMAN_SPEECH",
      "assigned_label": "HUMAN_SPEECH",
      "confidence_score": 0.777,
      "confidence_band": "MEDIUM",
      "review_required": true,
      "reasoning": "...",
      "context_used": true,
      "context_result_count": 1,
      "context_observations": [ "..." ]
    }
  ]
}
```

Each per-chunk result includes the model's `reasoning` string, explaining why it chose that label (including any contradiction it found against the student's semantic history).

---

## Configuration

Defaults live at the top of `src/runner_audio_agent.py` and `streamlit_app.py`:

| Setting | Default |
|---|---|
| Reasoning model | `qwen3.5:9b` |
| Embedding model | `nomic-embed-text` |
| Ollama URL | `http://localhost:11434` |
| Max ReAct steps | `3` |
| Low confidence threshold | `0.60` |
| High confidence threshold | `0.80` |
| Chunk length | `5.0s` |
| Chunk overlap | `1.0s` |
| Semantic top-k | `5` |

---

## Tech stack

`LangGraph` · `Ollama` (qwen3.5:9b + nomic-embed-text) · `ChromaDB` · `Streamlit` · `pydub` · `librosa` · `NumPy` / `SciPy`

---

## Roadmap

- [ ] Replace the heuristic acoustic classifier with a trained sound-event model
- [ ] Integrate into the broader multi-phase exam proctoring system (remote and in-person modules)
- [ ] Add automated evaluation harness for label accuracy against annotated audio
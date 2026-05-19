# Mind Care

> A multimodal HRI care system for elderly people living alone — voice conversation, emotional care, fall detection, and emergency alerts

Mind Care is on-device care robot / terminal software that runs entirely on a single
NVIDIA Jetson AGX Xavier. It watches over the elderly user through camera and microphone,
becomes a warm conversational companion, and instantly notifies caregivers when it detects
a fall or a distress utterance.

- **Voice conversation** — Speech recognition (STT) → Large language model (LLM) → Speech synthesis (TTS)
- **Medical-knowledge RAG** — Answers health questions grounded in the Seoul Asan Medical Center Disease Encyclopedia
- **Vision care** — Reads emotional state via face/expression recognition; detects falls
- **Emergency response** — On fall or distress utterance, alerts through buzzer, push notification, and SMS
- **Caregiver integration** — Real-time status and alerts delivered to a mobile app / web dashboard

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Language Model (LLM)](#language-model-llm)
- [Medical Knowledge Retrieval (RAG)](#medical-knowledge-retrieval-rag)
- [Fall Detection](#fall-detection)
- [Emergency Decision](#emergency-decision)
- [Hardware](#hardware)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Documentation](#documentation)
- [License](#license)

---

## System Architecture

The voice, vision, emergency, and API subsystems are loosely coupled over a ROS 2 topic bus.

```
   ┌──────────┐   /audio/transcripts   ┌───────────────┐   /llm/responses   ┌──────────┐
   │   Mic    │ ─────────────────────▶ │ llm_dialogue   │ ─────────────────▶ │ Speaker  │
   │  (STT)   │      audio_bridge      │   + RAG        │        TTS         │  (TTS)   │
   └──────────┘                        └───────────────┘                    └──────────┘
                                              │ query
                                              ▼
                                       ┌────────────────┐
                                       │ ChromaDB (RAG) │  Seoul Asan Disease Encyclopedia
                                       └────────────────┘

   ┌──────────┐   /vision/state         ┌──────────────────┐
   │  Camera  │ ──/vision/fall_state──▶  │ emergency_decider │ ── /emergency/alert ─┐
   │DeepStream│  (face/expression/fall) │  (state machine)  │                      │
   └──────────┘                         └──────────────────┘                      ▼
                                                                        ┌──────────────────┐
                                                          ┌──────────── │ alert_dispatcher  │
                                                          │             └──────────────────┘
                                            ┌─────────────┼──────────────┬──────────────┐
                                            ▼             ▼              ▼              ▼
                                       GPIO buzzer    FCM push          SMS         api_gateway
                                                                                  (WebSocket)
                                                                                       │
                                                                          Caregiver app / web dashboard
```

**Core topics**

| Topic | Type | Publisher → Subscriber |
|---|---|---|
| `/audio/transcripts` | String (JSON) | audio_bridge → llm_dialogue, emergency_decider |
| `/llm/responses` | String (JSON) | llm_dialogue → tts |
| `/dialogue/proactive_speech` | String | emergency_decider → llm_dialogue (proactive speech on emergencies) |
| `/vision/state` | String (JSON) | vision node → emergency_decider |
| `/vision/fall_state` | String (JSON) | fall_detection → emergency_decider |
| `/emergency/alert` | String (JSON) | emergency_decider → alert_dispatcher, api_gateway |
| `/emergency/ack` | String (JSON) | api_gateway → emergency_decider (caregiver acknowledgement) |

---

## Language Model (LLM)

Drives natural Korean-language conversation with the elderly user.

| Item | Value |
|---|---|
| **Default model** | **EXAONE-3.5-7.8B-Instruct** (LG AI Research) — Korean-native |
| **Quantization** | GGUF `Q3_K_M` (default, latency-first) / `Q4_K_M` (quality) · ~4–4.7 GB |
| **Inference engine** | [llama.cpp](https://github.com/ggml-org/llama.cpp) server (`127.0.0.1:8080`, OpenAI-compatible API) |
| **GPU offload** | `NGL=33` layers (~6 GB VRAM), context `2048` tokens |
| **Alternate model** | `Qwen2.5-3B-Instruct` (multilingual comparison / low-resource fallback) |

**Pipeline** — `llm_dialogue_node` (`mind_care_vision/mind_care_vision/llm_dialogue_node.py`)

1. Receives utterances from `/audio/transcripts` (only the most recent one is processed to avoid lag accumulation).
2. If RAG is enabled, injects medical knowledge relevant to the query into the prompt as a `<reference>` block.
3. Sends the request to the llama.cpp server with the last 6 turns of conversation history plus the system prompt.
4. Publishes the response to `/llm/responses`, which TTS then speaks aloud.

**Persona** — "a warm, affectionate companion taking care of a 70–80-year-old living alone."
Replies are kept to 1–2 short sentences (`max_tokens=44`), and the system prompt prohibits
**medical diagnoses and medication instructions** — when symptoms are mentioned, the model is
constrained to recommend contacting a public health center or family caregiver.

Start the llama.cpp server with `mind_care_vision/scripts/start_llama_server.sh`.

---

## Medical Knowledge Retrieval (RAG)

A retrieval-augmented generation module that grounds answers to health-related questions
in **trustworthy medical sources**.

| Item | Value |
|---|---|
| **Knowledge source** | **Seoul Asan Medical Center Disease Encyclopedia** — disease information across 17 medical specialties |
| **Embedding model** | `BAAI/bge-m3` (1024-dim, multilingual) |
| **Vector store** | ChromaDB (PersistentClient, `med_data/chroma_db`) |
| **Collections** | `med_disease` (disease knowledge base), `med_blog` (supplementary material) |
| **Retrieval** | Query embedding → top `k=3` by similarity (min score `0.25`, per-collection diversity balancing) |

**17 medical specialties** — cardiovascular · endocrine/metabolic · neurological · mental health ·
musculoskeletal · digestive · respiratory · urinary/renal · obstetrics & gynecology · dermatology ·
ophthalmology · otorhinolaryngology · hematology/oncology · infectious/immunology · genetic/rare ·
pediatrics · general health.

**LLM integration** — Top-ranked documents are injected as a system message in the form below,
preceded by usage rules ("no diagnosis or prescription," "no promotional language," etc.) so that
the LLM answers strictly from the retrieved evidence rather than hallucinating.

```
<reference>
[1] (Encyclopedia / Neurology) Dementia — definition …
[2] (Encyclopedia / Cardiovascular) Hypertension — lifestyle management …
</reference>
```

**Index build** — `tools/build_chroma_disease.py` (Disease Encyclopedia → `med_disease` collection)
and `tools/build_chroma_index.py` (blog material → `med_blog` collection) embed the medical corpus
into ChromaDB. The encyclopedia is indexed at the subsection level; blog material at the article level,
with promotional/sales language auto-filtered. The index must be built with **the same embedding model**
(`BAAI/bge-m3`) used at runtime.

> ⚠️ **The medical corpus (`med_data/`) and vector index are not included in this repository for
> copyright reasons.** Collect and build them yourself in compliance with the original sources'
> terms of use (e.g., Seoul Asan Disease Encyclopedia). If you swap the embedding model, the
> vector dimension changes — **rebuild ChromaDB**.

---

## Fall Detection

Estimates human pose from the camera feed, **classifies each frame as fall / non-fall**, then
accumulates that time series over a time window to confirm an actual fall.
Implementation: `release/vision/mind_care_perception/`.

**Pipeline**

```
Camera → DeepStream → YOLOv8n-pose → per-frame pose & keypoints → per-frame fall   → time-window
         (TensorRT FP16)                                          decision           state machine
                                                                  (fall_rules.py)
                                                                                              │
                                                                       /vision/fall_state (every 0.2s)
```

1. **Pose estimation** — `YOLOv8n-pose` detects person bounding boxes and 17 COCO keypoints.
   The ONNX model is converted to a **TensorRT FP16 engine** for acceleration on Jetson, served
   through a DeepStream pipeline.

2. **Per-frame fall decision** (`fall_rules.py`) — Each incoming frame is independently classified
   as "fall / normal," and the results accumulate into a `(timestamp, is_fall, bbox)` time series.
   - **Bounding-box aspect ratio** — width / height > 1.4 (lying or collapsed posture).
     **Default rule, used standalone.**
   - **Rapid head Y descent** — head height drops ≥ 25% within 0.3 s. A **separate strong signal**
     that, when satisfied, immediately triggers a "fall" label for that frame.
   - (Optional, off by default) shoulder–hip tilt angle (≥ 60°), vertical compression ratio (< 0.30).

3. **Time-window state machine** — Aggregates per-frame decisions to filter out momentary
   misclassifications via a two-step check:
   - `fall_detected`: within a 0.2 s window, ≥ 5 frames have arrived and the ratio of fall frames is ≥ 33%.
   - `fall_confirmed`: after `fall_detected`, bounding-box IoU stays ≥ 0.85 for 5 s
     (the person remains motionless after collapsing → confirmed fall).
   - If the fall ratio drops below 5% (the person stands up), the state resets.
     Instantaneous motions like sitting or bending are absorbed by the ratio and immobility checks.

4. The result is published every 0.2 s on the `/vision/fall_state` topic
   (JSON: `presence` / `track_count` / `fall_detected` / `fall_confirmed`),
   and `emergency_decider` subscribes to it to transition into the emergency state.

**Performance** — Recall 0.77 / Precision 0.68 on URFDD (University of Rzeszow Fall Detection Dataset).
Design details in `release/vision/PHASE4_DESIGN.md`.

---

## Emergency Decision

Receives risk signals (falls, distress utterances, etc.), determines whether an emergency is real
via a **four-state state machine**, filters out false alarms, and dispatches alerts.
Implementation: `release/emergency/mind_care_emergency/`
(`decider_states.py` — ROS-free pure logic / `emergency_decider_node.py` — ROS wrapper).

**State transitions**

```
  ┌────────┐  fall detected · prolonged idle   ┌────────┐  "I'm okay"        ┌────────┐
  │ NORMAL │ ────────────────────────────────▶ │ QUERY  │ ─────────────────▶│ NORMAL │
  └────────┘                                   └────────┘                    └────────┘
       │                                           │ distress · fall confirmed · 30 s no reply
       │ distress utterance (immediate)            ▼
       └────────────────────────▶ ┌───────────┐  caregiver ACK ┌────────┐ 60 s cooldown
                                  │ EMERGENCY │ ─────────────▶│ ACKED  │ ──────────▶ NORMAL
                                  └───────────┘               └────────┘
                                        │ no ACK for 20 s
                                        └──────────────────────────────────▶ NORMAL
```

- **NORMAL** — Default. Transitions to `QUERY` on fall detection or prolonged idleness;
  jumps directly to `EMERGENCY` on a distress utterance.
- **QUERY** — Speaks "Are you alright?" proactively and waits 30 s for a reply.
  "I'm okay" returns to `NORMAL` (logged as a false alarm); a distress utterance,
  a confirmed fall, or 30 s of silence escalates to `EMERGENCY`.
- **EMERGENCY** — Alert dispatched. On caregiver ACK → `ACKED`. If no ACK arrives within 20 s,
  auto-returns to `NORMAL` and re-arms so the next emergency can be received.
- **ACKED** — Caregiver acknowledged. 60 s cooldown, then `NORMAL`.

**Input signals**

| Input | Source | Decision |
|---|---|---|
| Fall detected / confirmed | `/vision/fall_state` | Rising edge of `fall_detected` → QUERY; `fall_confirmed` → EMERGENCY |
| Distress utterance | `/audio/transcripts` | Keyword match: "help me · save me · 119 · can't breathe · collapsed · dizzy", etc. |
| Reassurance utterance | `/audio/transcripts` | "I'm okay · I'm fine," etc. → marks as false alarm |
| Prolonged idleness | Internal timer | No movement or speech for 6 hours |
| Caregiver ACK | `/emergency/ack` | Caregiver acknowledges the alert from app/web |

> Naively matching disease names ("myocardial infarction" etc.) as distress keywords also fires
> during RAG-grounded medical Q&A, causing false positives. The keyword set is therefore biased
> toward **first-person expressions of acute distress** rather than disease names.

**Alert dispatch** — On entering `EMERGENCY`, the decider publishes an alert JSON
(`alert_id` / `type` / `severity` / `context`) to `/emergency/alert`, deduplicating identical
alerts by `alert_id`. Alert types are `fall`, `panic_word` (distress utterance), `long_idle`
(prolonged idleness), and `false_alarm`. `alert_dispatcher_node` fans them out to
**GPIO buzzer · speaker buzzer · FCM push · SMS**; `api_gateway` relays them to the
**caregiver web (WebSocket)**.

Timing parameters (QUERY timeout 30 s, cooldown 60 s, EMERGENCY auto-return 20 s,
prolonged-idle 6 h, etc.) are configured in `config/hri_params.xavier.yaml`. The pure
state-machine logic is unit-testable without ROS (`tests/test_decider_states.py`).

---

## Hardware

| Component | Spec / Model | Purpose |
|---|---|---|
| **Main compute** | NVIDIA Jetson AGX Xavier 32 GB (JetPack 5.x, Ubuntu 20.04, CUDA 11.4) | All on-device AI inference |
| **Camera** | USB UVC camera or CSI camera (720p / 30 fps or higher) | Face, expression, fall recognition |
| **Microphone** | USB microphone (ReSpeaker 4-Mic Array recommended) | Voice input / VAD |
| **Speaker** | 3.5 mm or USB speaker | TTS audio output |
| **Buzzer** | 5 V active buzzer (GPIO BOARD pin 7) | Emergency siren |
| **Network** | Wired Ethernet recommended | Model download, edge-TTS |
| **Caregiver device** | Smartphone (Flutter app) or web browser | Real-time status & alerts |

The GPIO buzzer is driven by the `Jetson.GPIO` library; its pattern (`siren` / `beep` / `solid`)
and duration are configurable via ROS parameters.

---

## Repository Structure

```
mind-care/
├── mind_care_vision/              # Voice & dialogue subsystem + RAG
│   ├── mind_care_vision/          #   ROS 2 package: audio_bridge / llm_dialogue / tts nodes, rag.py
│   ├── config/                    #   ROS parameters (hri_params*.yaml)
│   ├── launch/                    #   Launch files
│   ├── scripts/                   #   Startup & healthcheck scripts (start_llama_server.sh, ...)
│   └── tools/                     #   RAG index build tools
├── release/
│   ├── vision/mind_care_perception/   # Vision ROS 2 package (face / expression / fall)
│   └── emergency/
│       ├── mind_care_emergency/   # Emergency state machine + alert dispatcher
│       └── mind_care_api/         # FastAPI gateway + WebSocket + web demo client
├── urgent_alarm_app/              # Caregiver Flutter app
├── requirements.*.txt             # Python dependencies (core / xavier / full)
├── SETUP.md                       # Installation guide
└── XAVIER_INSTALL_GUIDE.md        # Detailed Jetson setup guide
```

> 📱 To build the caregiver Flutter app (`urgent_alarm_app/`), place your own Firebase project's
> `google-services.json` into `urgent_alarm_app/android/app/`
> (excluded from the repository for security).

**ROS 2 packages (4 total)**

| Package | Main nodes | Role |
|---|---|---|
| `mind_care_vision` | `audio_bridge_node`, `llm_dialogue_node`, `tts_node` | STT · LLM dialogue · RAG · TTS |
| `mind_care_perception` | `vision_deepstream_node`, `fall_detection_node` | Face / expression recognition, fall detection |
| `mind_care_emergency` | `emergency_decider_node`, `alert_dispatcher_node` | Emergency decision, multi-channel alerts |
| `mind_care_api` | `api_gateway_node` | FastAPI + WebSocket caregiver gateway |

---

## Quick Start

For the full installation procedure see [`SETUP.md`](SETUP.md); for detailed Jetson setup see
[`XAVIER_INSTALL_GUIDE.md`](XAVIER_INSTALL_GUIDE.md).

```bash
# 1) Install dependencies (virtual environment)
python3 -m venv .venv-ros --system-site-packages
source .venv-ros/bin/activate
pip install -r requirements.xavier.txt        # for Jetson

# 2) Build the ROS 2 workspace
cd ~/ros2_ws && colcon build --symlink-install
source install/setup.bash

# 3) Start the LLM server
bash mind_care_vision/scripts/start_llama_server.sh

# 4) Launch the HRI system
ros2 launch mind_care_vision hri_system.launch.py
```

---

## Documentation

| Document | Contents |
|---|---|
| [`SETUP.md`](SETUP.md) | Installation and environment setup |
| [`XAVIER_INSTALL_GUIDE.md`](XAVIER_INSTALL_GUIDE.md) | Detailed Jetson AGX Xavier setup (flash → auto-start) |
| [`HANDOVER.md`](HANDOVER.md) | Codebase handover / overview |
| `mind_care_vision/RUN.md` | Voice & dialogue pipeline run manual |
| `release/SETUP.md` | Emergency / API subsystem setup |
| `release/vision/PHASE*.md` | Vision & fall detection design docs |
| `release/emergency/PHASE5*.md` | Emergency decision & alerting design docs |
| `결과보고서_초안.md` | Project overview · architecture · evaluation results (Korean) |

---

## License

The **source code** in this repository is licensed under the [MIT License](LICENSE).

The following are governed by their own terms and **not included** in this repository:
- **Medical knowledge data** (`med_data/`) — subject to the copyright and terms of use of the original sources, including the Seoul Asan Medical Center Disease Encyclopedia.
- **Language-model weights** — subject to the licenses of each model (EXAONE, Qwen, etc.).

---

<sub>NVIDIA AI Academy · Team Potato</sub>

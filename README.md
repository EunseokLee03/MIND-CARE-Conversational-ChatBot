# 마음돌봄 (Mind Care)

> 독거 어르신을 위한 멀티모달 HRI 돌봄 시스템 — 음성 대화 · 정서 케어 · 낙상 감지 · 응급 알림

마음돌봄은 NVIDIA Jetson AGX Xavier 한 대에서 동작하는 온디바이스 돌봄 로봇/단말
소프트웨어입니다. 카메라와 마이크로 어르신의 상태를 살피고, 따뜻한 말벗이 되어 대화하며,
낙상이나 응급 발화를 감지하면 즉시 보호자에게 알립니다.

- **음성 대화** — 음성 인식(STT) → 대형 언어모델(LLM) → 음성 합성(TTS)
- **의료 지식 RAG** — 건강 질문에 서울아산병원 질환백과를 근거로 응답
- **비전 케어** — 얼굴/표정 인식으로 정서 상태 파악, 낙상 감지
- **응급 대응** — 낙상·응급 발화 감지 시 부저·푸시·SMS 다중 채널 알림
- **보호자 연동** — 모바일 앱 / 웹 대시보드로 실시간 상태·경보 수신

---

## 목차

- [시스템 아키텍처](#시스템-아키텍처)
- [언어모델 (LLM)](#언어모델-llm)
- [의료 지식 검색 (RAG)](#의료-지식-검색-rag)
- [낙상 감지 (Fall Detection)](#낙상-감지-fall-detection)
- [응급 판단 (Emergency Decision)](#응급-판단-emergency-decision)
- [하드웨어 구성](#하드웨어-구성)
- [저장소 구조](#저장소-구조)
- [빠른 시작](#빠른-시작)
- [문서](#문서)
- [라이선스](#라이선스)

---

## 시스템 아키텍처

ROS 2 토픽 버스 위에서 음성 · 비전 · 응급 · API 서브시스템이 느슨하게 결합되어 동작합니다.

```
   ┌──────────┐   /audio/transcripts   ┌───────────────┐   /llm/responses   ┌──────────┐
   │ 마이크   │ ─────────────────────▶ │ llm_dialogue   │ ─────────────────▶ │ 스피커   │
   │ (STT)    │      audio_bridge      │  + RAG 검색    │        TTS         │ (TTS)    │
   └──────────┘                        └───────────────┘                    └──────────┘
                                              │ 질의
                                              ▼
                                       ┌───────────────┐
                                       │ ChromaDB (RAG) │  서울아산병원 질환백과
                                       └───────────────┘

   ┌──────────┐   /vision/state         ┌──────────────────┐
   │ 카메라   │ ──/vision/fall_state──▶  │ emergency_decider │ ── /emergency/alert ─┐
   │ DeepStream│  (얼굴·표정·낙상)       │  (응급 상태머신)  │                      │
   └──────────┘                         └──────────────────┘                      ▼
                                                                        ┌──────────────────┐
                                                          ┌──────────── │ alert_dispatcher  │
                                                          │             └──────────────────┘
                                            ┌─────────────┼──────────────┬──────────────┐
                                            ▼             ▼              ▼              ▼
                                       GPIO 부저      FCM 푸시        SMS         api_gateway
                                                                                (WebSocket)
                                                                                     │
                                                                          보호자 앱 / 웹 대시보드
```

**핵심 토픽**

| 토픽 | 타입 | 발행 → 구독 |
|---|---|---|
| `/audio/transcripts` | String(JSON) | audio_bridge → llm_dialogue, emergency_decider |
| `/llm/responses` | String(JSON) | llm_dialogue → tts |
| `/dialogue/proactive_speech` | String | emergency_decider → llm_dialogue (응급 시 능동 발화) |
| `/vision/state` | String(JSON) | 비전 노드 → emergency_decider |
| `/vision/fall_state` | String(JSON) | fall_detection → emergency_decider |
| `/emergency/alert` | String(JSON) | emergency_decider → alert_dispatcher, api_gateway |
| `/emergency/ack` | String(JSON) | api_gateway → emergency_decider (보호자 확인) |

---

## 언어모델 (LLM)

어르신과의 자연스러운 한국어 대화를 담당합니다.

| 항목 | 내용 |
|---|---|
| **기본 모델** | **EXAONE-3.5-7.8B-Instruct** (LG AI Research) — 한국어 네이티브 |
| **양자화** | GGUF `Q3_K_M`(기본, 속도 우선) / `Q4_K_M`(품질) · 약 4~4.7 GB |
| **추론 엔진** | [llama.cpp](https://github.com/ggml-org/llama.cpp) 서버 (`127.0.0.1:8080`, OpenAI 호환 API) |
| **GPU 오프로드** | `NGL=33` 레이어 (VRAM 약 6 GB), 컨텍스트 `2048` 토큰 |
| **대체 모델** | `Qwen2.5-3B-Instruct` (다국어 비교/저사양용) |

**동작 흐름** — `llm_dialogue_node`(`mind_care_vision/mind_care_vision/llm_dialogue_node.py`)

1. `/audio/transcripts` 로 들어온 발화를 수신 (가장 최근 발화만 처리하여 지연 누적 방지)
2. RAG 검색이 활성화된 경우, 질의와 관련된 의료 지식을 `<참고자료>` 블록으로 프롬프트에 주입
3. 최근 6턴 대화 이력 + 시스템 프롬프트와 함께 llama.cpp 서버에 요청
4. 응답을 `/llm/responses` 로 발행 → TTS가 음성으로 출력

**페르소나** — "혼자 사시는 70~80대 어르신을 돌보는 따뜻하고 다정한 말벗". 한 번에 1~2문장으로
짧게 답하며(`max_tokens=44`), **의학적 진단·약 복용 지시는 하지 않고** 증상이 언급되면
보건소·보호자 연락을 권유하도록 시스템 프롬프트로 제약합니다.

llama.cpp 서버는 `mind_care_vision/scripts/start_llama_server.sh` 로 기동합니다.

---

## 의료 지식 검색 (RAG)

어르신의 건강 관련 질문에 **신뢰할 수 있는 의료 정보를 근거로** 답하기 위한
검색 증강 생성(Retrieval-Augmented Generation) 모듈입니다.

| 항목 | 내용 |
|---|---|
| **지식 출처** | **서울아산병원 질환백과** — 17개 진료 분야의 질환 정보 |
| **임베딩 모델** | `BAAI/bge-m3` (1024차원, 다국어) |
| **벡터 DB** | ChromaDB (PersistentClient, `med_data/chroma_db`) |
| **컬렉션** | `med_disease`(질환 지식베이스), `med_blog`(보조 자료) |
| **검색 방식** | 질의 임베딩 → 유사도 상위 `k=3` (최소 점수 `0.25`, 컬렉션별 다양성 보정) |

**진료 분야 17종** — 심혈관 · 내분비/대사 · 신경계 · 정신건강 · 근골격 · 소화기 · 호흡기 ·
비뇨/신장 · 산부인과 · 피부 · 안과 · 이비인후 · 혈액/종양 · 감염/면역 · 유전/희귀 ·
소아 · 일반건강.

**LLM 연동** — 검색 상위 문서는 다음과 같이 시스템 메시지로 주입되며, 블록 앞에는
"진단·처방 금지, 광고성 표현 금지" 등의 사용 규칙이 함께 붙어 LLM이 임의로 지어내지
않고 검색된 근거 안에서 답하도록 유도합니다.

```
<참고자료>
[1] (질환백과/신경계) 치매 — 정의 …
[2] (질환백과/심혈관) 고혈압 — 생활관리 …
</참고자료>
```

**인덱스 구축** — `tools/build_chroma_disease.py`(질환백과 → `med_disease` 컬렉션)와
`tools/build_chroma_index.py`(블로그 자료 → `med_blog` 컬렉션)로 의료 코퍼스를 임베딩하여
ChromaDB를 생성합니다. 질환백과는 세부 항목(subsection) 단위, 블로그 자료는 글 단위로
색인하며, 블로그의 광고·판매성 문구는 자동 필터링됩니다. 인덱스는 런타임과 **동일한
임베딩 모델**(`BAAI/bge-m3`)로 빌드해야 합니다.

> ⚠️ **의료 코퍼스(`med_data/`)와 벡터 인덱스는 저작권 문제로 본 저장소에 포함되지 않습니다.**
> 서울아산병원 질환백과 등 출처의 이용 약관을 준수하여 직접 수집·구축해야 합니다.
> 임베딩 모델을 바꾸면 차원이 달라지므로 ChromaDB를 반드시 재빌드하세요.

---

## 낙상 감지 (Fall Detection)

카메라 영상에서 사람의 자세를 추정하고, **시간에 따라 매 프레임을 낙상 여부로 판정**한 뒤,
그 시계열을 시간 윈도우로 누적해 실제 낙상을 확정합니다.
구현: `release/vision/mind_care_perception/`

**파이프라인**

```
카메라 → DeepStream → YOLOv8n-pose → 프레임별 자세/키포인트 → 시간에 따른 프레임 단위 → 시간 윈도우
         (TensorRT FP16)                                      낙상 판정 (fall_rules.py)   상태머신
                                                                                              │
                                                                       /vision/fall_state (0.2초 주기)
```

1. **자세 추정** — `YOLOv8n-pose` 모델로 사람 바운딩박스 + 17개 COCO 키포인트 검출.
   ONNX 모델을 Jetson에서 **TensorRT FP16 엔진**으로 변환해 가속하며, DeepStream
   파이프라인으로 처리합니다.

2. **시간에 따른 프레임 단위 낙상 판정** (`fall_rules.py`) — 들어오는 매 프레임을
   개별적으로 "낙상/정상"으로 판정하고, 그 결과를 `(시각, 낙상 여부, 바운딩박스)`
   시계열로 누적합니다.
   - **바운딩박스 종횡비** — 가로/세로 비율 > 1.4 (누운/쓰러진 자세). **기본 단독 적용 룰**
   - **머리 y 급강하** — 0.3초 내 머리 높이가 25% 이상 하강. 위 룰과 별개의
     **추가 강력 신호**로, 충족 시 해당 프레임을 즉시 "낙상"으로 트리거
   - (옵션, 기본 off) 어깨-엉덩이 기울기 각도(≥ 60°), 수직 압축비(< 0.30) 룰

3. **시간 윈도우 상태머신** — 프레임 단위 판정의 시계열을 모아 순간 오검출을
   거르는 2단계 확인
   - `fall_detected` : 최근 0.2초 윈도우 안에 프레임이 5장 이상이고,
     그중 낙상 프레임 비율이 ≥ 33%
   - `fall_confirmed` : `fall_detected` 후 5초간 바운딩박스 IoU ≥ 0.85 유지
     (쓰러진 뒤 거의 움직임이 없음 → 실제 낙상으로 확정)
   - 낙상 비율이 5% 미만으로 떨어지면(일어섬) 상태를 리셋. 앉기·굽히기 같은
     순간 동작은 윈도우 비율·부동 확인 단계에서 흡수됩니다.

4. 결과를 `/vision/fall_state` 토픽(JSON: `presence` / `track_count` /
   `fall_detected` / `fall_confirmed`)으로 0.2초 주기로 발행하며,
   `emergency_decider` 가 이를 구독해 응급 상태로 전이합니다.

**성능** — URFDD(University of Rzeszow Fall Detection Dataset) 기준 Recall 0.77 / Precision 0.68.
설계 상세는 `release/vision/PHASE4_DESIGN.md` 참고.

---

## 응급 판단 (Emergency Decision)

낙상·응급 발화 등 위험 신호를 받아 **4단계 상태머신**으로 응급 여부를 판정하고,
오경보를 거른 뒤 경보를 발령합니다. 구현: `release/emergency/mind_care_emergency/`
(`decider_states.py` — ROS 비의존 순수 로직 / `emergency_decider_node.py` — ROS 래퍼)

**상태 전이**

```
  ┌────────┐  낙상 감지 · 장시간 부동   ┌────────┐  "괜찮아요"        ┌────────┐
  │ NORMAL │ ─────────────────────────▶│ QUERY  │ ──────────────────▶│ NORMAL │
  └────────┘                           └────────┘                    └────────┘
       │                                    │ 응급 발화 · 낙상 확정 · 30초 무응답
       │ 응급 발화 (즉시)                     ▼
       └────────────────────────▶ ┌───────────┐  보호자 ACK   ┌────────┐ 쿨다운 60초
                                  │ EMERGENCY │ ────────────▶ │ ACKED  │ ──────────▶ NORMAL
                                  └───────────┘               └────────┘
                                        │ ACK 미수신 20초
                                        └────────────────────────────────▶ NORMAL
```

- **NORMAL** — 평상시. 낙상 감지·장시간 부동 시 `QUERY`로, 응급 발화 시 즉시
  `EMERGENCY`로 전이합니다.
- **QUERY** — "괜찮으세요?" 능동 발화 후 30초간 응답을 기다립니다. "괜찮아요"라고
  답하면 `NORMAL`로 복귀(오경보 기록), 응급 발화·낙상 확정·30초 무응답이면 `EMERGENCY`.
- **EMERGENCY** — 경보 발령. 보호자 ACK 수신 시 `ACKED`. ACK가 20초간 없으면
  `NORMAL`로 자동 복귀해 다음 응급을 받도록 재무장(re-arm)합니다.
- **ACKED** — 보호자 확인 완료. 60초 쿨다운 후 `NORMAL`.

**입력 신호**

| 입력 | 출처 | 판정 |
|---|---|---|
| 낙상 감지 / 확정 | `/vision/fall_state` | `fall_detected` 상승엣지 → QUERY, `fall_confirmed` → EMERGENCY |
| 응급 발화 | `/audio/transcripts` | "도와줘 · 살려줘 · 119 · 숨을 못 쉬 · 쓰러졌 · 어지러워" 등 키워드 매칭 |
| 안심 발화 | `/audio/transcripts` | "괜찮아요 · 괜찮습니다" 등 → 오경보 처리 |
| 장시간 부동 | 내부 타이머 | 6시간 동안 움직임·발화 없음 |
| 보호자 ACK | `/emergency/ack` | 보호자 앱/웹에서 경보 확인 |

> 응급 키워드는 질환명("심근경색" 등)을 단순 매칭하면 RAG 의료 상담 중 정보 질문에서도
> 걸려 오탐이 잦으므로, **본인이 위급함을 호소하는 증상 표현 위주**로 구성되어 있습니다.

**경보 발령** — `EMERGENCY` 진입 시 경보 JSON(`alert_id` / `type` / `severity` /
`context`)을 `/emergency/alert`로 발행하며, 같은 경보는 `alert_id`로 중복 제거됩니다.
경보 유형은 `fall`(낙상) / `panic_word`(응급 발화) / `long_idle`(장시간 부동) /
`false_alarm`(오경보)로 구분됩니다. `alert_dispatcher_node`가 이를 받아
**GPIO 부저 · 스피커 부저 · FCM 푸시 · SMS** 로, `api_gateway`가 **보호자 웹(WebSocket)**
으로 전파합니다.

타이밍 파라미터(QUERY 타임아웃 30초, 쿨다운 60초, EMERGENCY 자동복귀 20초, 장시간
부동 6시간 등)는 `config/hri_params.xavier.yaml`에서 조정합니다. 상태머신 순수 로직은
ROS 없이 단위 테스트할 수 있습니다(`tests/test_decider_states.py`).

---

## 하드웨어 구성

| 구성 요소 | 사양 / 모델 | 용도 |
|---|---|---|
| **메인 컴퓨트** | NVIDIA Jetson AGX Xavier 32 GB (JetPack 5.x, Ubuntu 20.04, CUDA 11.4) | 온디바이스 AI 추론 전체 |
| **카메라** | USB UVC 카메라 또는 CSI 카메라 (720p / 30 fps 이상) | 얼굴·표정·낙상 인식 |
| **마이크** | USB 마이크 (ReSpeaker 4-Mic Array 권장) | 음성 입력 / VAD |
| **스피커** | 3.5 mm 또는 USB 스피커 | TTS 음성 출력 |
| **부저** | 5 V 액티브 부저 (GPIO BOARD pin 7) | 응급 알림음(사이렌) |
| **네트워크** | 이더넷 권장 | 모델 다운로드, edge-TTS |
| **보호자 단말** | 스마트폰(Flutter 앱) 또는 웹 브라우저 | 실시간 상태·경보 수신 |

GPIO 부저는 `Jetson.GPIO` 라이브러리로 제어하며, 패턴(`siren`/`beep`/`solid`)과
지속 시간을 ROS 파라미터로 조정할 수 있습니다.

---

## 저장소 구조

```
마음돌봄/
├── mind_care_vision/              # 음성·대화 서브시스템 + RAG
│   ├── mind_care_vision/          #   ROS2 패키지: audio_bridge / llm_dialogue / tts 노드, rag.py
│   ├── config/                    #   ROS 파라미터 (hri_params*.yaml)
│   ├── launch/                    #   launch 파일
│   ├── scripts/                   #   기동·점검 스크립트 (start_llama_server.sh 등)
│   └── tools/                     #   RAG 인덱스 구축 도구
├── release/
│   ├── vision/mind_care_perception/   # 비전 ROS2 패키지 (얼굴·표정·낙상)
│   └── emergency/
│       ├── mind_care_emergency/   # 응급 판단 상태머신 + 알림 디스패처
│       └── mind_care_api/         # FastAPI 게이트웨이 + WebSocket + 웹 데모 클라이언트
├── urgent_alarm_app/              # 보호자용 Flutter 앱
├── requirements.*.txt             # Python 의존성 (core / xavier / full)
├── SETUP.md                       # 설치 가이드
└── XAVIER_INSTALL_GUIDE.md        # Jetson 상세 설치 가이드
```

> 📱 보호자 Flutter 앱(`urgent_alarm_app/`)을 빌드하려면 본인 Firebase 프로젝트의
> `google-services.json`을 `urgent_alarm_app/android/app/`에 직접 배치해야 합니다
> (보안상 저장소에 포함되지 않음).

**ROS 2 패키지 (4개)**

| 패키지 | 주요 노드 | 역할 |
|---|---|---|
| `mind_care_vision` | `audio_bridge_node`, `llm_dialogue_node`, `tts_node` | STT · LLM 대화 · RAG · TTS |
| `mind_care_perception` | `vision_deepstream_node`, `fall_detection_node` | 얼굴/표정 인식, 낙상 감지 |
| `mind_care_emergency` | `emergency_decider_node`, `alert_dispatcher_node` | 응급 판단, 다중 채널 알림 |
| `mind_care_api` | `api_gateway_node` | FastAPI + WebSocket 보호자 게이트웨이 |

---

## 빠른 시작

전체 설치 절차는 [`SETUP.md`](SETUP.md), Jetson 상세 가이드는
[`XAVIER_INSTALL_GUIDE.md`](XAVIER_INSTALL_GUIDE.md)를 참고하세요.

```bash
# 1) 의존성 설치 (가상환경)
python3 -m venv .venv-ros --system-site-packages
source .venv-ros/bin/activate
pip install -r requirements.xavier.txt        # Jetson 환경

# 2) ROS 2 워크스페이스 빌드
cd ~/ros2_ws && colcon build --symlink-install
source install/setup.bash

# 3) LLM 서버 기동
bash mind_care_vision/scripts/start_llama_server.sh

# 4) HRI 시스템 기동
ros2 launch mind_care_vision hri_system.launch.py
```

---

## 문서

| 문서 | 내용 |
|---|---|
| [`SETUP.md`](SETUP.md) | 설치 및 환경 구성 |
| [`XAVIER_INSTALL_GUIDE.md`](XAVIER_INSTALL_GUIDE.md) | Jetson AGX Xavier 상세 설치 (플래시 ~ 자동시작) |
| [`HANDOVER.md`](HANDOVER.md) | 코드베이스 인수인계 / 구성 개요 |
| `mind_care_vision/RUN.md` | 음성·대화 파이프라인 실행 매뉴얼 |
| `release/SETUP.md` | 응급/API 서브시스템 설치 |
| `release/vision/PHASE*.md` | 비전·낙상 감지 설계 문서 |
| `release/emergency/PHASE5*.md` | 응급 판단·알림 설계 문서 |
| `결과보고서_초안.md` | 프로젝트 개요 · 아키텍처 · 평가 결과 |

---

## 라이선스

본 저장소의 **소스 코드**는 [MIT License](LICENSE)를 따릅니다.

단, 다음은 별도 약관이 적용되며 본 저장소에 포함되지 않습니다.
- **의료 지식 데이터** (`med_data/`) — 서울아산병원 질환백과 등 원출처의 저작권·이용약관을 따릅니다.
- **언어모델 가중치** — EXAONE, Qwen 등 각 모델의 라이선스를 따릅니다.

---

<sub>NVIDIA AI Academy · 포테토 팀</sub>

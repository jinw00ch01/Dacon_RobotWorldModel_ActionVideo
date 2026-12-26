# 로봇 월드모델: 사진 한 장과 관절 명령으로 로봇 팔 영상 생성

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8%20cu128-EE4C2C?logo=pytorch&logoColor=white)
![diffusers 0.40](https://img.shields.io/badge/diffusers-0.40-FFD21E?logo=huggingface&logoColor=black)
![Cosmos-Predict2.5-2B](https://img.shields.io/badge/Backbone-Cosmos--Predict2.5--2B-76B900?logo=nvidia&logoColor=white)
![LoRA r32](https://img.shields.io/badge/Adapter-LoRA%20r32-8A2BE2)
![RTX 5060 8GB](https://img.shields.io/badge/GPU-RTX%205060%20Laptop%208GB-76B900?logo=nvidia&logoColor=white)

> 로봇 팔 사진 한 장과 관절 명령 16스텝을 받아, 명령대로 팔이 움직이는 16프레임 영상을 만든다.
> Cosmos-Predict2.5-2B 에 6관절 행동 임베더와 LoRA 를 붙여 학습했고, 리더보드 점수(낮을수록 좋다)를 공식 베이스라인 0.517 에서 0.189 까지 낮췄다.

개인 참가 · DACON 2026 인하 AI 챌린지, 로봇 미래 행동 영상 생성 · 2026-10-05 ~ 2026-10-27 · RTX 5060 Laptop 8GB 노트북 한 대와 Colab A100

**바로 가기** · [데이터·평가 분석](docs/DATA_ANALYSIS.md) · [모델 계획](docs/MODEL_PLAN.md) · [실험 기록](docs/EXPERIMENTS.md) · [현황판](docs/STATUS.md) · [멀티 에이전트 운영](docs/OPERATIONS.md) · [작업 규칙](CLAUDE.md)

<p align="center">
  <img src="docs/assets/gt-vs-generated.gif" alt="위 줄은 정답 영상 세 개, 아래 줄은 같은 첫 프레임과 관절 명령으로 생성한 영상 세 개" width="820"><br>
  <sub>위는 학습에 쓰지 않은 업로더의 정답 영상이고, 아래는 0번 프레임과 관절 명령만 받아 생성한 영상이다(16k 스텝 모델, 배경 앵커 적용).<br>이 문서의 장면 그림은 모두 학습 데이터에서 떼어 둔 홀드아웃이고, 대회 평가 장면은 싣지 않았다.</sub>
</p>

---

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [해결한 문제](#2-해결한-문제)
3. [시스템 구성](#3-시스템-구성)
4. [동작 흐름](#4-동작-흐름)
5. [핵심 기술](#5-핵심-기술)
6. [주요 설계 결정](#6-주요-설계-결정)
7. [문제 해결 사례](#7-문제-해결-사례)
8. [검증 결과](#8-검증-결과)
9. [역할 분담](#9-역할-분담)
10. [빠른 시작](#10-빠른-시작)
11. [리포지토리 구조](#11-리포지토리-구조)
12. [문서 지도](#12-문서-지도)
13. [한계와 다음 단계](#13-한계와-다음-단계)

---

## 1. 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 한 줄 설명 | 첫 프레임과 6관절 명령으로 SO-100 로봇 팔의 다음 16프레임을 생성하는 행동 조건 영상 모델 |
| 입력과 출력 | 640x480 이미지 1장과 행동 `(16, 6)` 을 받아 16프레임 mp4 를 낸다. 평가 샘플은 216개 |
| 평가식 | `0.3 × DINO + 0.3 × R3D + 0.4 × Action MAE`, 낮을수록 좋다. Public 은 평가 샘플의 30%, Private 은 70% |
| 학습 데이터 | LeRobot v2.1 형식 128개 데이터셋, 업로더 55명, 11,132 에피소드, 약 103만 프레임(6fps) |
| 모델 | Cosmos-Predict2.5-2B 행동 조건 모델(동결), LoRA r32, 새로 만든 6관절 행동 임베더, Wan2.1 VAE. 지금 최고인 R1 은 Cosmos3-Nano(160억)와 LoRA r64 이고, 첫 그림의 팔을 명령대로 옮긴 거친 영상을 입력으로 받는다 |
| 실행 환경 | Windows 11 노트북(RTX 5060 Laptop 8GB)에서 데이터 준비, 생성, 채점. 본 학습은 Colab A100 |
| 결과 | Public 0.1573 (2026-12-26 에 10위), Private 0.1773. 공식 베이스라인은 Public 0.517, 첫 프레임 반복은 0.3021 |
| 규모 | Python 약 7,100줄(외부 변환 스크립트 약 1,000줄 포함), 단위 테스트 40여 개, 리더보드 제출 9회 |

평가 장면 두 종류는 학습 데이터에 없고, 그중 하나는 관절 원점이 학습 로봇들과 다른 로봇이다. 대회 규칙은 제출킷의 평가 모델을 영상 선택에 쓰지 못하게 한다. 그래서 이 저장소에는 생성 모델(`wmgen`) 말고도 직접 만든 채점기(`wmscore`)와 GPU 한 장을 나눠 쓰는 작업 실행기(`wm_ops`)가 함께 들어 있다.

시작할 때 세운 목표는 Public 0.15 였고, 거기에는 닿지 못했다. 원인으로 본 것과 준비만 해 둔 다음 학습은 [13장](#13-한계와-다음-단계)에 적었다. 2026-12-25 부터 목표는 Public 1위다([`docs/TARGETS.md`](docs/TARGETS.md)).

사람 한 명이 방향과 규칙을 정하고 제출을 판단했으며, 코드 작성과 실험은 Claude 에이전트 두 개(리드, 검증)가 맡았다. 나눈 방식은 [9장](#9-역할-분담)에 있다.

## 2. 해결한 문제

<p align="center">
  <img src="docs/assets/leaderboard-progress.png" alt="제출별 리더보드 점수 꺾은선 그래프. 공식 베이스라인 0.517, 첫 프레임 반복 0.302, 16k 스텝에 오프셋 라우팅을 더한 제출이 Public 0.226, Private 0.214 로 가장 낮다" width="860"><br>
  <sub>2026년 10월까지의 제출별 리더보드 점수. 16k 스텝 모델에 오프셋 라우팅을 더한 제출 5 가 이때의 최고였고, 더 오래 학습한 두 제출은 점수가 다시 올랐다. 12월 25일과 26일에 낸 세 제출(Public 0.1886, 0.1950, 0.1573)은 그림에 없다.</sub>
</p>

| 문제 | 한 일 | 결과 |
|---|---|---|
| 평가 장면 두 종류가 학습 데이터 128개 어디에도 없다 | 소형 모델을 처음부터 학습하는 방식을 버리고, 사전학습 영상 모델에 작은 어댑터만 학습했다 | Public 0.517(공식 베이스라인)에서 0.2273(제출 3)으로 |
| 평가 로봇 한 종류는 관절 원점이 학습 범위 밖이다(어깨 z −2.61, 팔꿈치 z −2.18) | 행동을 상대값 위주로 넣고, 범위 밖 관절은 절대 채널을 상대 운동으로 바꿨다 | 제출 5 에서 가중 점수 0.2262 → 0.2178 |
| 그 로봇은 관절을 새 LeRobot 방식으로 적는다. 그래서 어깨를 반대로 움직이라고 시키고 있었다 | 명령 16개만 보고 방식을 알아내, 학습 로봇들이 쓰는 옛 방식으로 바꿔 넣었다. 모델은 그대로다 | Public 0.2263 → 0.1886, 가중 점수 0.2178 → 0.2028 |
| 제출킷의 평가 모델을 영상 선택에 쓸 수 없다(대회 규칙 7) | 같은 공개 모델과 직접 학습한 역동역학 모델로 채점기를 만들고, 업로더 단위 홀드아웃에서 채점했다 | 홀드아웃의 순서(베이스라인, 첫 프레임 반복, 학습 모델)가 리더보드와 같았다 |
| GPU 가 8GB 노트북 한 장이다 | VAE 잠재를 미리 캐시해 두고 bf16, gradient checkpointing 으로 DiT 만 학습했다 | 학습 6.05GB(배치 1), 생성 5.2GB |
| 제출 기회가 적고 리더보드 점수에 잡음이 있다 | GPU 를 돌리기 전에 판정 기준과 리더보드 판독 기준을 적어 두고, 통과한 후보만 제출했다 | 판정 7회 가운데 1회는 불통과라 제출하지 않았다 |
| 에이전트 둘과 다른 프로젝트가 GPU 한 장을 나눠 쓴다 | 작업 대기열과 GPU 잠금을 두고, 다른 프로젝트가 요청하면 작업을 일시정지했다가 재개한다 | 요청 뒤 12초 만에 GPU 를 내주고, 끝나면 멈춘 곳에서 이어 갔다 |

가중 점수는 `C = (65 × Public + 151 × Private) / 216` 이다. Public 과 Private 의 샘플 수로 가중한 값이고, 제출끼리 비교할 때 이 값을 썼다.

## 3. 시스템 구성

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 4, "bottom": 18}}}}%%
flowchart TB
  subgraph PREP["데이터 준비 · 노트북"]
    direction LR
    IDX["데이터 인덱스<br/>데이터셋 128개, 업로더 55명"] --> SPLIT["업로더 단위 홀드아웃<br/>6명을 통째로 뺀다"] --> LAT["잠재 캐시<br/>Wan2.1 VAE, 240×320"]
  end
  subgraph TRAIN["학습 · Colab A100"]
    direction LR
    FT["Cosmos-Predict2.5-2B<br/>LoRA, 6관절 행동 임베더"] --> AVG["체크포인트 평균"]
  end
  subgraph GEN["생성 · 노트북"]
    direction LR
    ROUTE["오프셋 라우팅<br/>관절별 절대 또는 상대 채널"] --> SAMPLE["샘플링<br/>guidance 3, 30스텝"] --> ANCHOR["배경 앵커<br/>안 움직인 곳은 입력 픽셀"]
  end
  subgraph VAL["검증 · 홀드아웃"]
    direction LR
    SCORE["자체 채점기<br/>DINOv2, R3D, 역동역학 모델"] --> GATE{{"사전 등록 판정"}}
  end
  subgraph SUB["제출"]
    direction LR
    KIT["제출킷<br/>CSV 생성에만 사용"] --> UP["DACON 제출"]
  end
  PREP --> TRAIN --> GEN --> VAL
  VAL -->|통과| SUB
```

| 폴더 | 역할 | 주요 파일 |
|---|---|---|
| [`wmgen/`](wmgen) | 생성기. 모델 변환, 행동 특징, 학습, 생성, 후처리, 판정 | [`cosmos_ac.py`](wmgen/cosmos_ac.py), [`actions.py`](wmgen/actions.py), [`train_cosmos_ac.py`](wmgen/train_cosmos_ac.py), [`gen_cosmos_ac.py`](wmgen/gen_cosmos_ac.py), [`anchor.py`](wmgen/anchor.py), [`offset_route.py`](wmgen/offset_route.py) |
| [`wmscore/`](wmscore) | 자체 채점기와 홀드아웃 세트 | [`score.py`](wmscore/score.py), [`features.py`](wmscore/features.py), [`idm.py`](wmscore/idm.py), [`build_holdout.py`](wmscore/build_holdout.py) |
| [`wm_ops/`](wm_ops) | 작업 대기열, 실행기, GPU 나눠 쓰기 | [`jobs.py`](wm_ops/jobs.py), [`worker.py`](wm_ops/worker.py), [`gpu_share.py`](wm_ops/gpu_share.py), [`gpu_turn.py`](wm_ops/gpu_turn.py) |
| [`harness/`](harness) | 실행 환경 점검, 실행마다 증거 기록 | [`__main__.py`](harness/__main__.py) |
| [`tools/`](tools) | 데이터 인덱스, 분할, 분석, 점수 판독 스크립트 | [`data_index/build_index.py`](tools/data_index/build_index.py), [`data_index/make_split.py`](tools/data_index/make_split.py), [`analysis/`](tools/analysis) |
| [`colab/`](colab) | 본 학습 노트북(v1 ~ v5) | [`train_cosmos_ac_v4aug.ipynb`](colab/train_cosmos_ac_v4aug.ipynb), [`train_cosmos_ac_v5.ipynb`](colab/train_cosmos_ac_v5.ipynb) |
| [`configs/`](configs) | 홀드아웃 분할, 오프셋 범위, 판정용 시험 세트 설계 | [`splits/holdout_v1.json`](configs/splits/holdout_v1.json), [`offset_envelope.json`](configs/offset_envelope.json) |
| [`tests/`](tests) | 단위 테스트 | [`test_offset_route.py`](tests/test_offset_route.py), [`test_wm_ops.py`](tests/test_wm_ops.py) |

### 에이전트와 작업 실행기

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 4, "bottom": 18}}}}%%
flowchart TB
  P["사람<br/>방향, 규칙"]
  subgraph AG["노트북의 Claude 스레드"]
    direction LR
    LEAD["리드 에이전트<br/>모델 코드, GPU 작업,<br/>제출 후보"]
    VER["검증·데이터 에이전트<br/>데이터 인덱스, 분할,<br/>독립 재채점, QA"]
    LEAD <-->|"스레드 메시지,<br/>각자 git 복제본"| VER
  end
  OTHER["같은 노트북의<br/>다른 프로젝트"]
  subgraph JOBS["작업 시스템 · wm_ops"]
    direction LR
    Q["작업 대기열<br/>커밋된 코드만 실행"] --> R["작업 실행기<br/>15초마다 확인"] --> LOCK["GPU 잠금<br/>GPU 작업은 한 번에 하나"]
  end
  SH["공유 폴더<br/>영상, 특징, 체크포인트, 판정 결과"]
  P <--> AG
  AG -->|"작업 요청"| JOBS
  OTHER -.->|"GPU 차례 요청:<br/>우리 작업을 멈췄다가 재개"| JOBS
  JOBS --> SH
```

에이전트는 각자의 git 복제본(`work\agents\lead`, `work\agents\verifier`)에서 일하고, GPU 작업은 `python -m wm_ops job start --kind gpu` 로만 띄운다. 실행기는 요청이 들어온 복제본의 커밋된 코드로 작업을 돌리고, 커밋하지 않은 변경이 있으면 GPU 작업을 받지 않는다([`jobs.py`](wm_ops/jobs.py)). 결과가 어느 커밋에서 나왔는지 남기려는 장치다. 같은 노트북의 다른 프로젝트는 [`gpu_turn.py`](wm_ops/gpu_turn.py) 로 GPU 차례를 요청한다. 실측에서 실행기는 요청 12초 뒤 GPU 사용률을 0% 로 내렸고, 차례가 끝난 지 4초 뒤 작업을 재개했다([`docs/OPERATIONS.md`](docs/OPERATIONS.md)).

## 4. 동작 흐름

평가 샘플 하나가 mp4 가 되기까지의 순서다. 홀드아웃도 평가와 같은 폴더 구조로 만들어 두어서([`build_holdout.py`](wmscore/build_holdout.py)) 같은 명령이 양쪽에서 돈다.

1. 이미지와 행동 `(16, 6)` 을 읽는다.
2. 관절마다 16스텝 평균 z 가 학습 범위를 0.75 넘게 벗어났는지 본다. 벗어난 관절은 상대 채널로 돌린다([`routed_joints`](wmgen/offset_route.py)).
3. 행동을 스텝당 18차원 특징으로 바꾼다. 첫 스텝 대비 상대값, 스텝 차분, 범위를 자른 절대 z 값이다([`action_features`](wmgen/actions.py)).
4. 이미지를 240x320 으로 줄여 VAE 로 인코딩하고 잠재 0번 프레임에 고정한다. 나머지 잠재 프레임 4개는 잡음에서 시작해 30스텝, guidance 3 으로 푼다([`generate`](wmgen/gen_cosmos_ac.py), [`sample`](wmgen/cosmos_ac.py)).
5. 디코딩한 프레임을 640x480 으로 키우고, 0번 프레임은 입력 이미지 픽셀로 바꿔 넣는다.
6. 배경 앵커를 적용한다. 생성 프레임이 입력과 달라지지 않은 곳은 입력 픽셀을 쓴다([`anchor.py`](wmgen/anchor.py), CPU).
7. 16프레임 H.264(yuv444p, crf 0)로 저장한다([`video_io.py`](wmgen/video_io.py)).
8. 216개가 모두 확정된 뒤에만 제출킷을 `.venv-kit` 에서 실행해 CSV 를 만든다([`make_kit_csv.py`](wmgen/make_kit_csv.py)).

모델이나 추론 규칙을 바꿀 때는 이 흐름을 홀드아웃에서 먼저 돌리고, [5.7 의 판정](#57-사전-등록-판정)을 통과한 뒤에 평가 샘플을 생성했다.

## 5. 핵심 기술

### 5.1 데이터 분석과 홀드아웃

<p align="center">
  <img src="docs/assets/uploader-frames.png" alt="업로더별 학습 프레임 수 막대 그래프. 가장 큰 업로더가 13만 프레임이고 상위 10명이 전체의 55%를 차지한다. 여섯 업로더는 검증용으로 빠져 있다" width="860"><br>
  <sub>업로더별 프레임 수. 주황색 여섯 명은 데이터셋을 통째로 검증용으로 뺐다.</sub>
</p>

학습 데이터는 업로더 55명이 올린 128개 데이터셋이다. 체스말을 옮기는 업로더 한 명이 13만 프레임을 올렸고 상위 10명이 전체의 55% 를 차지한다. 학습 때는 데이터셋을 크기의 제곱근에 비례해 뽑아 이 쏠림을 낮췄다([`LatentClips`](wmgen/train_cosmos_ac.py)).

[`docs/DATA_ANALYSIS.md`](docs/DATA_ANALYSIS.md) 의 분석 가운데 설계를 바꾼 것은 다음과 같다.

- 평가 216개는 장면이 두 종류(154개와 62개)이고, 둘 다 학습 데이터셋 128개의 첫 프레임과 맞는 것이 없다. [`tools/analysis/grid.py`](tools/analysis/grid.py) 로 전부 눈으로 대조했다.
- 두 번째 장면의 로봇은 어깨와 팔꿈치 관절값이 학습 평균에서 2σ 넘게 떨어져 있다. 관절 원점을 다르게 잡은 로봇으로 보인다.
- `action[t]` 는 `state[t+1]` 과 가장 가깝다. 행동은 다음 프레임의 목표 관절각이다.

<p align="center">
  <img src="docs/assets/holdout-scenes.jpg" alt="홀드아웃 데이터셋의 첫 프레임 열 장. 회색 바닥을 내려다보는 장면, 나무 책상 위의 검은 팔 등" width="860"><br>
  <sub>홀드아웃 데이터셋의 첫 프레임. 평가 장면과 비슷한 환경(위에서 내려다보는 카메라, 나무 책상과 검은 팔)과 흔하지 않은 로봇 색을 골랐다.</sub>
</p>

평가가 새 환경을 묻기 때문에 검증 세트도 업로더 단위로 나눴다. 업로더 6명의 데이터셋 12개(프레임의 8.7%)를 학습에서 통째로 빼고, 거기서 16프레임 창 192개를 고정했다([`holdout_v1.json`](configs/splits/holdout_v1.json), [`make_split.py`](tools/data_index/make_split.py)). 빠른 비교에는 그중 64개(sub64)를 썼다. 평가 이미지는 어떤 환경을 고를지 정할 때 눈으로만 봤고 숫자로는 쓰지 않았다.

### 5.2 행동 조건 모델

```mermaid
flowchart LR
  subgraph A["행동 경로"]
    direction TB
    ACT["행동<br/>16스텝 × 6관절"]
    FEAT["스텝당 특징 18개<br/>상대값, 스텝 차분,<br/>범위를 자른 절대값"]
    EMB["행동 임베더<br/>잠재 프레임당 4스텝<br/>첫 층은 0 에서 시작<br/>둘째 층은 공개 가중치"]
    ACT --> FEAT --> EMB
  end
  subgraph I["이미지 경로"]
    direction TB
    IMG["첫 이미지<br/>640×480"]
    L0["VAE 잠재 0번 프레임<br/>깨끗한 채로 고정"]
    NOISE["잠재 1 ~ 4번 프레임<br/>잡음에서 시작"]
    IMG --> L0
    L0 ~~~ NOISE
  end
  subgraph M["디노이저"]
    direction TB
    DIT["Cosmos-Predict2.5-2B<br/>동결, LoRA r32<br/>행동은 timestep 과<br/>AdaLN 임베딩으로 입력"]
    V["1 ~ 4번 프레임의 속도<br/>rectified-flow 손실"]
    DIT --> V
  end
  DEC["VAE 디코딩<br/>16프레임, 240×320<br/>640×480 으로 확대"]
  A --> M
  I --> M
  M --> DEC
```

백본은 Cosmos-Predict2.5-2B 의 로봇 행동 조건 체크포인트다. 공개 가중치를 diffusers 의 `CosmosTransformer3DModel` 로 변환해 쓴다(`python -m wmgen.cosmos_ac convert`). 공개 모델은 7차원 엔드이펙터 행동(Bridge 데이터)을 받기 때문에 6관절용 임베더를 새로 만들었다([`ActionEmbedder`](wmgen/cosmos_ac.py)).

- 입력 특징은 스텝당 18개다. 상대값 `(a_t − a_0) / σ`, 차분 `(a_t − a_{t−1}) / σ × 4`, 절대값 `clamp(z, ±4) × 0.25` 를 이어 붙인다. 로봇마다 원점이 달라도 움직임은 상대값과 차분에 그대로 남는다. 절대값은 자세를 알려 주는 약한 힌트로만 둔다.
- 잠재 프레임 하나가 영상 4프레임을 덮으므로 4스텝씩 묶어 MLP 두 개에 넣는다. 출력은 timestep 임베딩(D)과 AdaLN 입력(3D)에 더한다. 조건 프레임인 잠재 0번에는 0 을 준다.
- 새 임베더의 첫 층은 가중치 0 과 공개 임베더의 bias 로 시작하고, 둘째 층은 공개 가중치를 그대로 가져온다. 학습 0스텝에서 어떤 행동을 넣어도 공개 모델의 "영 행동" 출력과 같아진다([`build_embedder`](wmgen/train_cosmos_ac.py)).
- LoRA r32 는 각 블록의 self-attention 과 MLP 에만 붙인다. 손실은 잠재 1 ~ 4번 프레임의 rectified-flow 손실이고, 행동을 10% 확률로 지워 추론 때 guidance 를 걸 수 있게 했다.

<p align="center">
  <img src="docs/assets/conversion-diagnostic.jpg" alt="변환한 모델에 영 행동을 넣고 생성한 프레임 세 줄. 첫 줄은 첫 프레임 뒤로 화면이 무너지고, 둘째 줄은 장면이 흘러가며, 셋째 줄은 가장 안정적이다" width="860"><br>
  <sub>변환 직후 진단. 조건 프레임에만 작은 timestep 을 주면 화면이 무너진다(첫 줄). 모든 잠재 프레임에 같은 timestep 을 주고 위치 인코딩을 4fps 로 맞췄을 때 가장 안정적이었다(셋째 줄).</sub>
</p>

변환한 가중치가 원본처럼 동작하는지는 학습 전에 확인했다([`cosmos_ac_diag.py`](wmgen/cosmos_ac_diag.py)). 영 행동을 넣었을 때 프레임이 0번 프레임에서 얼마나 벗어나는지 재서 timestep 을 주는 방식과 위치 인코딩의 fps 를 골랐다. 평균 절대 차이는 조건 프레임에 작은 timestep 을 줄 때 53 ~ 82, 같은 timestep 과 4fps 일 때 4 ~ 11 이었다.

### 5.3 8GB 에서 학습과 생성

<p align="center">
  <img src="docs/assets/vram-8gb.png" alt="8GB 노트북에서 잰 최대 GPU 메모리 막대 그래프. 생성 5.2GB, 학습 배치 1 은 6.05GB, 배치 2 는 6.56GB, 배치 4 는 7.82GB, Wan2.1-VACE 제로샷은 10.7GB 로 한계를 넘는다" width="860"><br>
  <sub>RTX 5060 Laptop 8GB 에서 잰 최대 GPU 메모리.</sub>
</p>

학습 루프에서 VAE 와 텍스트 인코더를 뺐다. 17프레임 클립을 Wan2.1 VAE 잠재로 한 번만 인코딩해 데이터셋별 파일로 저장하고([`latent_cache.py`](wmgen/latent_cache.py)), 텍스트 조건은 고정 문장 하나의 임베딩을 미리 계산해 둔다. 학습 중 GPU 에는 bf16 DiT 와 LoRA 만 올라가고 gradient checkpointing 을 켠다. 캐시는 데이터셋 하나가 끝날 때마다 저장하므로 작업이 끊겨도 끝난 데이터셋은 건너뛰고 이어 간다.

- 1차 캐시는 데이터셋당 500개씩 23,535 클립이다. 이후 103,280 클립을 더 만들어 126,815 클립이 됐다.
- 본 학습은 Colab A100 40GB 에서 배치 4 로 돌렸고 스텝당 약 1.1초가 걸렸다. 노트북 실측은 배치 1 에서 클립당 약 1.44초다.
- 생성은 노트북에서 샘플당 약 25초(guidance 3, 30스텝)이고 216개에 약 93분이 걸린다.
- 노트북이 배터리로 바뀌면 GPU 작업을 멈추고 전원이 다시 연결되면 처음부터 다시 돌리는 래퍼를 뒀다([`when_on_ac.py`](wmgen/when_on_ac.py)).

### 5.4 생성 설정과 배경 앵커

<p align="center">
  <img src="docs/assets/training-progress-frames.jpg" alt="같은 홀드아웃 클립의 정답, 2k 스텝, 8k 스텝, 16k 스텝, 16k 스텝에 배경 앵커를 적용한 프레임을 0, 5, 10, 15번 프레임으로 나란히 놓은 그림" width="760"><br>
  <sub>같은 홀드아웃 클립을 학습 단계별로 생성한 결과. 2k 스텝에서는 팔이 거의 움직이지 않고, 16k 스텝에서는 정답과 비슷한 방향으로 움직인다.</sub>
</p>

<p align="center">
  <img src="docs/assets/motion-agreement.png" alt="생성한 팔이 명령을 따르는지 잰 막대 그래프 두 개. 방향 상관은 4k 스텝 guidance 없음 0.28 에서 guidance 3 으로 0.48, 16k 스텝 0.61. 움직임 크기 비율은 0.33 에서 0.67 까지" width="860"><br>
  <sub>생성 영상에서 읽어 낸 관절 움직임과 명령의 일치도. 검증 에이전트가 홀드아웃에서 쟀다.</sub>
</p>

guidance 는 행동을 넣은 예측과 행동을 지운 예측의 차이를 키우는 방식이다. 4k 스텝 모델에서 guidance 3 을 켜자 명령과의 방향 상관이 0.28 에서 0.48 로 올랐다. 다만 학습을 오래 해도 생성한 팔의 움직임 크기는 명령의 2/3 수준에 머물렀다.

<p align="center">
  <img src="docs/assets/background-anchor-steps.jpg" alt="배경 앵커 과정. 입력 이미지, 생성 프레임, 색 보정 뒤 차이, 마스크, 합성 결과와 배경을 확대한 비교" width="860"><br>
  <sub>배경 앵커를 저장소의 <code>wmgen/anchor.py</code> 로 홀드아웃 클립 하나에 적용한 과정.</sub>
</p>

카메라는 고정이고 움직이는 것은 팔과 팔이 건드린 물체뿐이다. 반면 생성기는 240x320 으로 만들어 확대하므로 정지한 배경이 입력보다 흐리고 색도 조금 틀어진다. 배경 앵커는 프레임마다 세 단계를 거친다([`anchor_frame`](wmgen/anchor.py)).

1. 생성 프레임을 입력 이미지에 맞추는 채널별 gain 과 bias 를 구한다. 잘 맞는 화소 70% 로 다시 맞추는 최소제곱이다.
2. 색을 보정한 프레임이 입력과 여전히 다른 곳을 마스크로 잡는다. 저해상도에서 블러한 차이에 임계값을 걸고, 팽창한 뒤 경계를 부드럽게 한다.
3. 마스크 안은 생성 화소를, 밖은 입력 화소를 쓴다.

8k 스텝 모델의 홀드아웃 점수는 guidance 3 에서 0.282 였고 앵커(임계값 20)를 더하면 0.2755 가 됐다. 이 값은 첫 프레임 반복(0.276)과 같은 수준이어서, 그때까지의 모델은 가만히 있는 영상과 비겼다는 뜻이다.

<p align="center">
  <img src="docs/assets/inference-sweep.png" alt="16k 모델의 추론 옵션별 홀드아웃 점수. 모든 옵션에서 배경 앵커를 적용한 쪽이 낮다. guidance 3 이 0.260, 오토가이던스 조합은 0.268 ~ 0.270, 세 표본 중 하나를 고르는 방식이 0.234" width="860"><br>
  <sub>16k 모델의 추론 옵션 비교. 앵커는 모든 설정에서 점수를 낮췄다. 표본 3개 중 하나를 고르는 방식은 점수가 가장 낮지만 생성 시간이 3배다. 마지막 제출 뒤에 잰 비교여서 제출에는 반영하지 못했다.</sub>
</p>

### 5.5 오프셋 라우팅

<p align="center">
  <img src="docs/assets/offset-envelope.png" alt="관절 여섯 개의 클립 평균 z 값 분포. 학습 데이터셋은 회색, 평가 장면 A 는 파랑, 평가 장면 B 는 주황. 장면 B 는 어깨와 팔꿈치에서 학습 범위와 라우팅 임계값 밖에 있다" width="860"><br>
  <sub>관절별 평균 자세. 입력 행동의 통계만으로 그렸다. 평가 장면 B 는 어깨(shoulder lift)와 팔꿈치(elbow flex)가 학습 범위 밖이다.</sub>
</p>

학습 로봇들도 관절 원점이 조금씩 달라서 데이터셋 평균 자세가 퍼져 있다. 평가 장면 B 의 로봇은 그 범위마저 벗어난다. 모델은 절대 채널에서 본 적 없는 값을 받게 되고, 실제로 이런 어긋남을 홀드아웃에 넣어 보면 DINO 거리가 0.221 에서 0.279 로 나빠졌다.

라우팅 규칙은 입력 행동만으로 정해지는 함수다([`offset_route.py`](wmgen/offset_route.py), [`offset_envelope.json`](configs/offset_envelope.json)).

- 관절마다 학습 데이터셋 116개의 평균 z 의 최솟값과 최댓값을 범위로 잡는다.
- 클립의 16스텝 평균 z 가 이 범위를 `delta` 넘게 벗어나면, 그 관절의 절대 채널을 상대 운동으로 바꾼다. 클립이 학습 평균 자세에서 시작한다고 보는 셈이다.
- `delta` 는 깨끗한 홀드아웃 192창 가운데 5% 이하만 라우팅되는 가장 작은 값으로 골랐고 0.75 가 됐다.

범위와 `delta` 는 학습 데이터와 홀드아웃에서만 나온다. 평가 입력에 적용하면 장면 B 62개 가운데 52개가 라우팅되고 장면 A 는 0개다. 이 52개만 다시 생성한 것이 제출 5 다. 나중에 장면 B 의 로봇은 관절을 새 LeRobot 방식으로 적는다는 것을 알았다. 지금은 방식을 먼저 옛것으로 바꾸고([`conventions.py`](wmgen/conventions.py)), 바꾸고 나면 라우팅되는 평가 클립은 없다.

### 5.6 자체 채점기

채점기는 리더보드와 같은 식을 쓰되 모델은 공개 가중치와 직접 학습한 것만 쓴다([`wmscore/score.py`](wmscore/score.py)).

| 항목 | 모델 | 계산 |
|---|---|---|
| DINO | timm DINOv2-S/14, 518x518 입력 | 프레임별 특징의 코사인 거리 평균 |
| R3D | torchvision R3D-18(Kinetics-400) | 16프레임 영상 특징의 코사인 거리 |
| Action | ResNet18 + 양방향 GRU 역동역학 모델, 학습 데이터로 직접 훈련 | 영상에서 읽은 행동과 입력 행동의 z-정규화 MAE |

전처리는 제출킷과 같은 320x512 레터박스다. 홀드아웃 64창에서 공식 베이스라인 0.467, 첫 프레임 반복 0.276, 16k 모델 0.260 이 나와 리더보드(0.517, 0.302, 0.227)와 순서가 같았다.

<p align="center">
  <img src="docs/assets/idm-validation.png" alt="역동역학 모델 두 버전의 검증 오차 꺾은선 그래프. v1 은 0.5 근처에서 멈추고, v2 는 0.175 까지 내려간다" width="860"><br>
  <sub>역동역학 모델의 검증 오차. v2 는 채점 전용으로, 검증 업로더의 다른 에피소드를 더 보고 학습했다.</sub>
</p>

역동역학 모델은 두 개를 뒀다. v1 은 학습 업로더의 영상만 보고 훈련했고 검증 오차가 0.485 에서 멈췄다. v2 는 검증 업로더의 에피소드 가운데 홀드아웃 창과 겹치지 않는 것을 추가로 봤고 0.175 까지 내려갔다([`cache_frames.py`](wmscore/cache_frames.py) 의 `--valtrain-eps`). 생성기는 이 에피소드를 학습하지 않는다. 한쪽 모델의 버릇에 판정이 끌려가지 않도록 판정에는 두 모델의 점수를 모두 썼다.

<p align="center">
  <img src="docs/assets/qa-contact-sheet.jpg" alt="홀드아웃 여섯 클립의 16프레임을 한 줄씩 늘어놓은 콘택트 시트. 줄마다 프레임 수, 0번 프레임 PSNR, 움직임, 배경 변화 값이 적혀 있다" width="860"><br>
  <sub>검증 에이전트의 QA 콘택트 시트 일부. 줄마다 프레임 수, 0번 프레임 PSNR, 움직임 크기, 배경 변화를 적는다.</sub>
</p>

검증 에이전트는 리드가 보고한 점수를 다른 코드 경로로 다시 계산했고(8k 모델에서 차이 +0.0015), 제출 후보마다 콘택트 시트로 16프레임 여부, 0번 프레임이 입력과 같은지, 배경이 고정됐는지를 확인했다.

### 5.7 사전 등록 판정

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 4, "bottom": 18}}}}%%
flowchart TB
  subgraph S1["1 · GPU 를 돌리기 전"]
    direction LR
    H["가설 하나<br/>바꾸는 것 하나"] --> REG["판정을 먼저 적는다<br/>시험 창, 지표, 임계값,<br/>리더보드 동점 폭"]
  end
  subgraph S2["2 · 홀드아웃 시험"]
    direction LR
    JOB["GPU 작업 하나<br/>생성, 앵커, 채점"] --> G{"판정"}
    G -->|불통과| KEEP1["CSV 를 만들지 않고<br/>이전 최고를 유지"]
  end
  subgraph S3["3 · 제출"]
    direction LR
    CSV["평가 클립 생성<br/>CSV, 두 에이전트의 QA"] --> UP["DACON 제출"]
  end
  subgraph S4["4 · 리더보드 판독"]
    direction LR
    RD{"동점 폭<br/>밖인가"}
    RD -->|더 좋음| NEW["새 기준"]
    RD -->|동점이거나 나쁨| KEEP2["이전 최고를 유지"]
  end
  S1 --> S2
  S2 -->|통과| S3
  S3 --> S4
```

제출 4(22k 스텝)는 홀드아웃에서 0.0074 좋았는데 리더보드에서는 나빠졌다. 다시 보니 그 차이의 95% 구간이 0 을 포함했고, 행동 항목의 개선은 업로더 한 명의 11개 창에 몰려 있었다. 그 뒤로는 GPU 를 돌리기 전에 아래 내용을 [`docs/STATUS.md`](docs/STATUS.md) 에 적고 코드 상수로 고정했다([`c2_gate.py`](wmgen/c2_gate.py), [`s6_gate.py`](wmgen/s6_gate.py), [`v4_gate.py`](wmgen/v4_gate.py)).

- 어떤 창에서 무엇과 무엇을 짝지어 비교하는지
- 평균 차이의 임계값, 그리고 창 단위와 업로더 묶음 부트스트랩(각 1만 회) 95% 구간의 상한이 0 아래여야 한다는 조건
- 두 역동역학 모델 모두에서 같은 방향이어야 한다는 조건, 화질이 나빠지면 안 된다는 조건
- 리더보드 점수를 읽는 법. 바뀌는 클립 수로 동점 폭을 미리 계산하고, 그 안이면 이전 제출을 유지한다
- 불통과면 CSV 를 만들지 않고, 같은 날 같은 가설의 변형을 다시 올리지 않는다

<p align="center">
  <img src="docs/assets/gate-verdicts.png" alt="사전 등록 판정 세 건의 결과. 오프셋 라우팅은 통과하고 리더보드에서도 좋아졌다. 어깨 하한 라우팅은 불통과로 제출하지 않았다. 오프셋 증강은 통과했지만 리더보드에서 나빠졌다" width="860"><br>
  <sub>판정 세 건. 점은 홀드아웃 점수 변화의 평균, 선은 업로더 묶음 부트스트랩 95% 구간, 검은 막대는 미리 정한 임계값이다.</sub>
</p>

GPU 작업 하나가 생성, 앵커, 채점, 판정을 끝내고([`c2_run.py`](wmgen/c2_run.py)), 통과했을 때만 평가 클립을 만든다. 세 번 가운데 한 번은 불통과여서 제출하지 않았고, 통과한 두 번 가운데 한 번은 리더보드에서 졌다. 이 판정이 무엇을 못 잡았는지는 [8장](#8-검증-결과)에 적었다.

## 6. 주요 설계 결정

| 결정 | 버린 대안 | 근거 |
|---|---|---|
| 사전학습 영상 모델에 어댑터만 학습 | 소형 모델을 처음부터 학습 | 공식 베이스라인(11M UNet)의 Public 0.517 이 첫 프레임 반복 0.303 보다 나쁘다. 평가 장면이 학습 데이터에 없다 |
| Cosmos-Predict2.5-2B 행동 조건 모델 | Wan2.1-VACE-1.3B 제로샷 | Wan 은 노트북에서 10.7GB, 샘플당 342초였다. Cosmos 는 5.2GB, 13.6초였다 |
| 행동은 상대값과 차분 위주, 절대값은 약하게 | 절대 관절각만 입력 | 평가 로봇의 관절 원점이 학습 로봇과 다르다 |
| 새 임베더 첫 층을 0 으로 초기화 | 랜덤 초기화 | 랜덤이면 큰 임의 임베딩이 들어가 영상이 깨졌다. 0 으로 시작하면 250스텝 뒤에도 정상이었다 |
| 240x320 으로 생성하고 확대 | 더 높은 해상도 | 8GB 제약. 해상도만의 손실을 재 보니 240x320 과 320x432 의 점수 차는 VAE 왕복까지 넣어도 약 0.004 였다 |
| 자체 채점기로 선택 | 제출킷 점수로 선택 | 대회 규칙 7 이 제출킷 모델을 영상 선택에 쓰는 것을 금지한다 |
| 업로더 단위 홀드아웃 | 에피소드 무작위 분할 | 평가가 새 환경이라, 같은 업로더의 장면이 양쪽에 섞이면 검증이 쉬워진다 |
| 평가 분포 차이는 추론 규칙으로 처리 | 평가 입력에 맞춘 학습 | 대회 규칙 3 이 평가 데이터를 학습에 쓰는 것을 금지한다. 규칙의 상수는 학습 데이터에서만 구했다 |
| 본 학습만 Colab | 전부 노트북, 또는 GPU 대여 | 8k 스텝에 Colab 은 약 2.7시간이다. 대여는 알아보기만 하고 쓰지 않았다([`docs/GPU_RENTAL.md`](docs/GPU_RENTAL.md)) |
| 에이전트는 사람이 보는 스레드로만 실행 | 무인 반복 실행 | 에이전트가 스스로 권한을 넓히는 구성을 권한 검사가 막았다. 리더보드 업로드도 처음에는 사람만 했고, 2026-12-25 부터는 검증을 통과한 CSV 를 제출 스레드가 낸다 |

## 7. 문제 해결 사례

| 증상 | 원인 | 조치 |
|---|---|---|
| 변환한 모델이 첫 프레임 뒤로 화면을 무너뜨린다 | 조건 프레임에만 작은 timestep 을 줬다 | 모든 잠재 프레임에 같은 timestep 을 주고 위치 인코딩을 4fps 로 맞췄다 |
| 새 행동 임베더를 붙이자 영상이 깨진다 | 첫 층의 랜덤 초기화가 큰 임의 임베딩을 넣었다 | 첫 층 가중치 0 과 공개 bias 로 시작해 0스텝 출력이 공개 모델과 같게 했다 |
| 8k 모델이 첫 프레임 반복을 못 이긴다(0.282 대 0.276) | 팔은 움직이지만 정지 배경이 흐리고 색이 틀어져 DINO 가 나빴다 | 색 보정과 마스크로 배경을 입력 픽셀로 되돌렸다(0.2755) |
| 팔이 명령보다 적게 움직인다 | 행동 조건이 약하게 반영됐다 | guidance 3. 더 센 조건 주입(v3: 프레임별 토큰, AdaLN LoRA)은 방향 일치가 낮아져 버렸다 |
| 22k 모델이 홀드아웃에서는 좋고 리더보드에서는 나쁘다 | 차이가 구간 안이었고 개선이 업로더 한 명에 몰려 있었다 | 판정 기준을 미리 적는 방식으로 바꿨다 |
| 평가 장면 B 에서 화질이 떨어진다 | 관절 원점이 학습 범위 밖이라 절대 채널에 처음 보는 값이 들어갔다 | 범위 밖 관절만 상대 채널로 돌렸다(제출 5) |
| 같은 장면에서 어깨가 명령과 반대로 움직인다 | 그 로봇이 쓰는 새 LeRobot 방식은 어깨의 방향이 반대이고, 어깨와 팔꿈치의 영점이 90도 다르다 | 입력 명령만 보고 방식을 알아내 옛 방식으로 바꿔 넣었다(Public 0.1886) |
| 라우팅 규칙을 하나 더 넣자 판정에서 떨어졌다 | 범위 바로 밖의 어긋남에서는 절대값을 따르는 쪽이 행동 점수에 유리했다 | 미리 정한 대로 제출하지 않았고 라우팅 변형을 더 만들지 않았다 |
| 증강 학습 모델이 홀드아웃에서 0.022 좋았는데 리더보드에서 0.020 나빴다 | 2.35만 클립을 여러 번 돌면서 학습 장면에 과적합됐고, 홀드아웃 업로더는 학습 환경과 비슷해 이를 못 잡은 것으로 봤다 | 어긋남 민감도 진단으로 다른 설명을 먼저 지웠다. 클립을 5.4배로 늘린 재학습을 준비했다 |
| 정답에 가까운 영상에 앵커를 씌우면 나빠진다 | 정답에서도 조금씩 변하는 그림자와 조명을 첫 프레임으로 굳힌다 | 다음 모델에서는 앵커를 쓸지와 임계값을 홀드아웃에서 다시 고르게 했다 |
| 작업을 띄울 때마다 콘솔 창이 뜬다 | Windows 11 이 새 콘솔을 터미널 창으로 넘긴다 | 실행기는 pythonw 로, 자식 프로세스는 `CREATE_NO_WINDOW` 로 띄웠다 |
| 제출킷 가상환경에서 체크포인트 로드가 실패한다 | `omegaconf` 가 빠져 있었다 | 설치 스크립트에 반영했고 제출킷 코드는 건드리지 않았다 |

## 8. 검증 결과

### 제출 기록

| 제출 | 바꾼 것 | 홀드아웃 | Public | Private | 가중 점수 | 판독 |
|---|---|---|---|---|---|---|
| 참고 | 공식 베이스라인(11M UNet) | 0.467 | 0.517 | | | |
| 1 | 첫 프레임 반복 | 0.276 | 0.3021 | 0.3341 | 0.3245 | 파이프라인 확인. 기대값 0.303 과 일치 |
| 2 | 8k 스텝, guidance 3, 배경 앵커 | 0.2755 | 0.2816 | 0.2604 | 0.2668 | |
| 3 | 16k 스텝 | 0.2602 | 0.2273 | 0.2258 | 0.2262 | |
| 4 | 22k 스텝 | 0.2528 | 0.2474 | 0.2303 | 0.2354 | 제출 3 보다 나쁨 |
| 5 | 16k 스텝, 52클립 오프셋 라우팅 | 판정 통과 | 0.2263 | 0.2141 | 0.2178 | 동점 폭 ±0.007 밖 |
| 6 | 어깨 하한 라우팅 추가 | 판정 불통과 | | | | 제출하지 않음 |
| 7 | 오프셋 증강 학습, 체크포인트 4개 평균 | 판정 통과 | 0.2463 | 0.2341 | 0.2378 | 동점 폭 0.0177 밖에서 패 |
| 5 + 방식 바꾸기 | 제출 5 와 같은 모델. 62클립의 관절값을 옛 방식으로 바꿔 넣음 | 판정 통과 | 0.1886 | 0.2089 | 0.2028 | 동점 폭 0.0095 밖에서 승 |
| R0n | 첫 그림의 팔을 명령대로 3차원으로 옮긴 거친 영상을, 1.6만 클립을 배운 Cosmos3-Nano(160억)가 다시 그림 | 판정 통과 | 0.1950 | 0.1917 | 0.1927 | 동점 폭 0.0231 안이라 비교 기준은 그대로 |
| R1 | 그 거친 영상을 입력으로 받게 Cosmos3-Nano 를 6.4만 클립까지 이어 배움 | 판정 통과 | **0.1573** | **0.1773** | **0.1713** | 동점 폭 0.0231 밖에서 승. 지금까지 최고 |

홀드아웃 값은 64창에서 잰 자체 점수다. 전체 기록과 명령, 커밋은 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) 에 있다.

<p align="center">
  <img src="docs/assets/baseline-vs-finetuned.jpg" alt="홀드아웃 두 클립에서 정답, 공식 베이스라인, 학습한 모델의 0, 5, 10, 15번 프레임 비교. 베이스라인은 장면이 흐려지고, 학습한 모델은 장면을 유지하며 팔이 움직인다" width="760"><br>
  <sub>홀드아웃 두 클립에서 정답, 공식 베이스라인, 16k 모델을 비교했다.</sub>
</p>

### 홀드아웃과 리더보드가 어긋난 곳

<p align="center">
  <img src="docs/assets/holdout-score-by-step.png" alt="학습 스텝별 홀드아웃 점수 네 칸. 전체 점수는 8k 0.276 에서 22k 0.253 까지 내려간다. DINO 는 첫 프레임 반복보다 높고, 행동 오차는 첫 프레임 반복보다 낮다" width="860"><br>
  <sub>학습 스텝별 홀드아웃 점수. 점선은 첫 프레임 반복이다. 모델은 행동 항목에서 벌고 화질 항목(DINO)에서 잃는다.</sub>
</p>

<p align="center">
  <img src="docs/assets/holdout-vs-leaderboard.png" alt="모델 변경 네 건의 홀드아웃 변화와 리더보드 변화 비교. 8k 에서 16k, 오프셋 라우팅은 둘 다 좋아졌다. 16k 에서 22k, 오프셋 증강 평균 모델은 홀드아웃은 좋아지고 리더보드는 나빠졌다" width="860"><br>
  <sub>모델 변경 네 건에서 홀드아웃 변화와 리더보드 변화를 나란히 놓았다. 라우팅은 바뀐 52클립 기준이다.</sub>
</p>

홀드아웃은 추론 규칙을 바꾼 경우(오프셋 라우팅)의 방향을 맞혔다. 16k 스텝 이후 더 학습한 가중치를 비교한 두 번은 모두 틀렸다. 홀드아웃에서는 좋아졌고 리더보드에서는 나빠졌다.

원인을 좁히려고 진단을 하나 더 미리 등록해 돌렸다. 홀드아웃 입력의 모든 관절을 학습 로봇 사이의 원점 차이만큼 옮기고 세 모델을 비교했다([`d1_prepare.py`](wmgen/d1_prepare.py), [`d1_report.py`](wmgen/d1_report.py)).

<p align="center">
  <img src="docs/assets/offset-robustness.png" alt="관절 원점을 옮긴 입력에서 모델별 홀드아웃 점수. 16k 는 0.261 에서 0.267, 22k 는 0.253 에서 0.267, 오프셋 증강 평균 모델은 0.237 로 변화가 없다" width="860"><br>
  <sub>관절 원점을 옮겼을 때의 손해. 증강으로 학습한 모델은 거의 영향을 받지 않는다.</sub>
</p>

증강 학습 모델은 원점이 어긋나도 점수가 변하지 않았고, 22k 모델의 손해는 미리 정한 기준에 못 미쳤다. 학습 범위 안의 원점 어긋남으로는 리더보드 역전을 설명할 수 없다는 결론이다. 남은 설명은 작은 캐시를 반복 학습한 과적합이고, 우리 홀드아웃 업로더는 학습 환경과 비슷해서 이를 드러내지 못했다고 봤다. 같은 백본으로 0.175 를 낸 공개 2등 해법은 20만 클립을 약 1 에폭 학습했다.

### 잘 안 되는 경우

<p align="center">
  <img src="docs/assets/failure-cases.jpg" alt="실패 사례 두 개. 빠르고 큰 움직임에서는 팔이 흐려지고 덜 움직인다. 두 번째 팔이 화면에 있으면 그 팔의 모양이 흐트러진다" width="760"><br>
  <sub>홀드아웃에서 고른 실패 사례. 빠르고 큰 움직임은 따라가지 못하고, 화면에 팔이 하나 더 있으면 모양이 흐트러진다.</sub>
</p>

### 단위 테스트

```
python -m unittest discover -s tests -t .
```

테스트가 배경 앵커, 행동 임베더와 timestep 임베딩, 체크포인트 평균, 오프셋 라우팅과 판정 함수, 판정용 시험 세트 설계, 분할에서 업로더가 겹치지 않는지, 작업 대기열과 GPU 차례, mp4 입출력, 채점기 전처리를 확인한다.

## 9. 역할 분담

| 주체 | 맡은 일 |
|---|---|
| 사람 | 목표 설정, 대회 규칙 해석의 최종 결정, 장비와 Colab 사용 결정, 대회 데이터에서 만든 잠재 캐시의 Drive 복사, 최종 채점 파일 선택, GPU 작업의 중단과 재개 지시 |
| 리드 에이전트(Claude) | 모델 코드와 통합, GPU 작업, 판정 사전 등록, 제출 후보 영상과 CSV 생성 |
| 검증·데이터 에이전트(Claude) | 데이터 인덱스와 홀드아웃 분할, 리드가 보고한 점수의 독립 재계산, 생성 영상 QA, 사전 등록 내용 검토 |
| 제출 에이전트(Claude) | 검증을 통과한 CSV 를 DACON 에 제출, 점수 기록 (2026-12-25 부터) |
| PR 관리 에이전트(Claude) | PR 검토와 테스트, `main` 병합 |

에이전트가 따르는 규칙은 [`CLAUDE.md`](CLAUDE.md) 와 [`.claude/roles/`](.claude/roles) 에, 되풀이되는 절차는 [`.claude/skills/`](.claude/skills) 에 있다. 대회 규칙을 어길 수 있는 일은 작업 규칙으로 막아 두었다. 평가 데이터는 추론 입력으로만 쓰고, 제출킷은 CSV 를 만들 때만 별도 가상환경에서 실행하며, 리더보드에는 사전 등록한 판정과 독립 검증을 통과한 CSV 만 낸다. 에이전트 사이의 진행 상황은 [`docs/STATUS.md`](docs/STATUS.md) 한 곳에 날짜와 함께 쌓았다.

## 10. 빠른 시작

Windows 와 NVIDIA GPU(8GB 이상) 기준이다. 대회 데이터 `open.zip` 은 git 에 없으므로 저장소 폴더에 직접 푼다. Cosmos-Predict2.5-2B 는 Hugging Face 에서 라이선스에 동의하고 토큰을 저장해야 받을 수 있다.

```powershell
# 1. 환경: 모델용 .venv-ultra5060 과 제출킷 전용 .venv-kit
scripts\setup_env.ps1 -Role ultra5060 -Kit
scripts\setup_node.ps1                      # 작업 실행기 등록

# 2. 데이터 인덱스, 홀드아웃 분할, 홀드아웃 세트
python tools\data_index\build_index.py
python tools\data_index\make_split.py
python -m wmscore.build_holdout --out C:/Dacon/WM_Shared/holdout_v1

# 3. 모델 변환과 잠재 캐시
python -m wmgen.cosmos_ac convert
python -m wmgen.latent_cache --out C:/Dacon/WM_Shared/latents_240x320 --per-dataset 500

# 4. 학습 (Colab 은 colab/ 의 노트북)
python -m wmgen.train_cosmos_ac --latents C:/Dacon/WM_Shared/latents_240x320 --out C:/Dacon/WM_Shared/cosmos_ac/runs/v1

# 5. 생성, 배경 앵커, 채점
python -m wmgen.gen_cosmos_ac --adapter <adapter.pt> --eval-root C:/Dacon/WM_Shared/holdout_v1 --out <pred>/videos --guidance 3 --abs-mode auto
python -m wmgen.apply_anchor --pred <pred>/videos --eval-root C:/Dacon/WM_Shared/holdout_v1 --out <pred_anchor>/videos --threshold 20
python -m wmscore.score --pred <pred_anchor>/videos --holdout C:/Dacon/WM_Shared/holdout_v1 --idm C:/Dacon/WM_Shared/idm/idm_v2.pt --out score.json

# 6. 제출 CSV (영상이 확정된 뒤에만)
python -m wmgen.make_kit_csv --videos <eval_videos> --out submission.csv
```

10분이 넘는 작업은 실행기에 맡긴다.

```powershell
python -m wm_ops job start --kind gpu --timeout 14400 --name <이름> -- <python> -m <모듈> ...
python -m wm_ops status
```

## 11. 리포지토리 구조

```
.
├── wmgen/            생성기
│   ├── cosmos_ac.py          모델 변환, 행동 임베더, 샘플러
│   ├── actions.py            행동 특징 18차원
│   ├── latent_cache.py       VAE 잠재 캐시
│   ├── train_cosmos_ac.py    LoRA 와 임베더 학습
│   ├── gen_cosmos_ac.py      생성 (guidance, 라우팅, 표본 선택)
│   ├── anchor.py             배경 앵커
│   ├── offset_route.py       오프셋 라우팅
│   ├── make_soup.py          체크포인트 평균
│   ├── latent_idm.py         잠재 역동역학 모델 (보조 손실용)
│   ├── c2_*, s6_*, v4_*, v5_*   사전 등록 판정과 실행
│   ├── d1_*                  원점 어긋남 진단
│   └── make_kit_csv.py       제출킷 CSV
├── wmscore/          자체 채점기, 역동역학 모델, 홀드아웃 세트
├── wm_ops/           작업 대기열, 실행기, GPU 나눠 쓰기
├── harness/          환경 점검과 실행 증거
├── tools/            데이터 인덱스, 분할, 분석, 점수 판독
├── colab/            학습 노트북 v1 ~ v5
├── configs/          분할, 오프셋 범위, 시험 세트 설계
├── scripts/          설치와 복제본 생성 (PowerShell)
├── tests/            단위 테스트
├── third_party/      Cosmos 가중치 변환 스크립트
├── .claude/          에이전트 역할과 스킬
└── docs/             분석, 계획, 목표, 현황판, 실험 기록
```

대회 데이터(`open/`), 가중치, 생성 영상(mp4)은 저장소에 올리지 않는다.

## 12. 문서 지도

| 문서 | 내용 |
|---|---|
| [`docs/TARGETS.md`](docs/TARGETS.md) | Public 1위까지의 단계별 목표, 지표별 참고 목표와 근거 |
| [`docs/DATA_ANALYSIS.md`](docs/DATA_ANALYSIS.md) | 과제, 학습·평가 데이터, 채점기 동작 분석과 거기서 나온 설계 결론 |
| [`docs/MODEL_PLAN.md`](docs/MODEL_PLAN.md) | 8GB 에서 성립시키는 원칙, 백본 후보, 구조, 검증 체계, 2026-10-05 에 세운 단계 |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | 제출과 주요 실험을 한 줄씩. 설정, 커밋, 자체 점수, 리더보드 점수, 시간 |
| [`docs/STATUS.md`](docs/STATUS.md) | 에이전트가 함께 쓰는 현황판. 결정, 사전 등록한 판정과 결과 |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | 에이전트 구성, 작업 실행기, GPU 나눠 쓰기 |
| [`docs/REMOTE.md`](docs/REMOTE.md) | 다른 노트북에서 Colab 학습을 돌릴 때의 안내 |
| [`docs/GPU_RENTAL.md`](docs/GPU_RENTAL.md) | 학습용 GPU 경로 비교. 모델별 메모리, 시간, 비용과 Colab 을 고른 근거 |
| [`CLAUDE.md`](CLAUDE.md) | 사람과 에이전트가 함께 따르는 작업 규칙 |
| [`.claude/skills/`](.claude/skills) | 후보 판정, DACON 제출, Ultra 작업, PR 병합 절차 |

## 13. 한계와 다음 단계

- 처음 목표였던 Public 0.15 에 닿지 못했다. 지금까지 최고는 R1 의 Public 0.1573, Private 0.1773 이다 (2026-12-26). 새 목표와 단계는 [`docs/TARGETS.md`](docs/TARGETS.md) 에 있다.
- 1차 잠재 캐시가 2.35만 클립뿐이어서 16k 스텝이면 이미 약 2.7 에폭이다. 그 뒤의 학습은 홀드아웃에서만 좋아졌다.
- 업로더 단위 홀드아웃은 추론 규칙의 효과는 맞혔지만 더 학습한 가중치의 비교에는 쓸 수 없었다. 학습 데이터와 더 다른 환경을 검증 세트로 잡는 방법이 필요하다.
- 화질 항목이 약하다. 16k 모델의 홀드아웃 DINO 거리는 0.22 로 첫 프레임 반복(0.10)보다 크다. 빠르고 큰 움직임과 팔이 둘인 장면에서 특히 흐트러진다.
- 다음 학습(v5)은 준비만 했다. 클립 12.7만 개를 약 1 에폭, 잡음 스케줄 shift 5, 잠재 역동역학 모델의 보조 손실, 원점 증강을 넣는 설정이고 노트북에서 시험 실행까지 통과했다([`train_cosmos_ac_v5.ipynb`](colab/train_cosmos_ac_v5.ipynb), [`v5_gate.py`](wmgen/v5_gate.py)). Colab 컴퓨팅 단위가 떨어졌고 노트북으로는 약 52시간이 걸려 돌리지 못했다.
- 표본 3개 중 하나를 자체 역동역학 모델로 고르는 방식은 홀드아웃에서 가장 좋았지만 생성 시간이 3배다. 대회 기준 장비에서 1시간 안에 들어오는지 확인하지 못했다.
- 추론 시간은 노트북에서 216개에 약 93분이다. 대회 제한(RTX PRO 6000 에서 1시간)을 지키는지는 추정이고 실측하지 못했다.

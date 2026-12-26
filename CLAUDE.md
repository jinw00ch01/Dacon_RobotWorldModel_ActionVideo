# DACON 로봇 월드모델 (행동 조건 영상 생성) — 작업 규칙

목표: DACON 리더보드 **Public 1위** (2026-12-26 에 1위 0.08919, 우리 최고 0.1573. 낮을수록 좋음). 단계별 목표와 지표별 참고 목표는 `docs/TARGETS.md`.
근거 문서: `docs/DATA_ANALYSIS.md`, `docs/MODEL_PLAN.md`, `docs/OPERATIONS.md`.
현재 진행 상황과 다음 일은 `docs/STATUS.md` 에 있다. 작업을 시작할 때 먼저 읽고, 끝날 때 갱신한다.

## 대회 규칙 (어기면 실격)

- 학습에는 제공된 `open/data/train` 만 쓴다. `open/data/eval` 은 추론 입력으로만 쓰고 어떤 형태로도 학습·튜닝에 쓰지 않는다 (규칙 3). 대회 페이지 규칙 탭의 유의 사항은 eval 의 "정보" 를 모델 학습에 활용하면 데이터 누수로 보고 수상에서 뺀다 (유사 라벨링 포함, `Rule4Competition.md` 에는 없는 줄). 그래서 eval 을 보고 안 사실은 학습 데이터 선택, 증강, 손실을 정하는 이유로도 쓰지 않는다.
- `open/submission_kit` 의 코드·모델·체크포인트(`action_extractor.ckpt`)는 수정하지 않는다 (규칙 4).
- 제출킷과 그 모델이 낸 값은 학습, 추론, **영상 선택·보정**에 쓰지 않는다. 제출킷은 최종 mp4 가 확정된 뒤 CSV 를 만들 때만 `.venv-kit` 에서 실행한다 (규칙 7). 검증은 우리 채점기(`wmscore`, 공개 가중치 + 자체 역동역학 모델)로 한다.
- 사전학습 모델은 공개 가중치 + 허용 라이선스만. API 형태 모델 금지. 외부 데이터 금지. Hugging Face 에서 다른 데이터셋을 받는 것, eval 장면의 원본이나 정답을 찾는 것, 다른 팀 저장소에 올라온 평가 정답 파일을 여는 것도 안 된다.
- 학습은 RTX PRO 6000 96GB 1장으로 4일 이내, 추론은 eval 전체 1시간 이내에 재현 가능해야 한다. 설정 파일과 시드로 재현 가능하게 만든다.
- DACON 제출은 제출 스레드가 직접 한다 (2026-12-25, 프로젝트 지침). 사전 등록한 판정과 독립 검증을 통과한 CSV 만, `dacon-submit` 스킬의 순서대로 한 번에 하나씩 낸다. 시험 제출은 하지 않는다. 제출 페이지의 "제출선택" 과 "최종 저장" 은 JINWOO 가 말할 때만 누른다.

## 에이전트 역할 (세부 작업마다 스레드 하나, 2026-12-25)

- 리드 (스레드 "모델 개선과 제출 후보 만들기", Ultra, `.claude/roles/ultra5060.md`): 모델 코드·통합, GPU 작업, 제출 후보 mp4 와 CSV 생성.
- 검증·데이터 (스레드 "제출 후보 독립 검증하기", Ultra, `.claude/roles/verifier.md`): 데이터 인덱스·분할, 독립 재계산, 생성 영상 QA, 리뷰.
- 제출 (스레드 "DACON에 CSV 직접 제출하기"): 검증된 CSV 를 DACON 에 내고 점수를 기록한다. 다른 스레드는 제출하지 않는다.
- PR 관리 (스레드 "PR 검토와 병합 관리", 클라우드): 모든 PR 의 검토와 테스트, `main` 병합.
- 학습·추론은 Ultra 의 RTX 5060 8GB 에서 한다. 더 큰 모델의 학습만 Colab 유료 단위로 한다 (2026-12-25, JINWOO, `docs/GPU_RENTAL.md`). 결제와 대회 데이터의 Drive 복사는 JINWOO 가 직접 한다. 다른 클라우드 GPU, Pro 360, Syncthing 은 쓰지 않는다.

같은 PC 에서 두 에이전트가 일할 때:
- 각 에이전트는 자기 복제본 `work\agents\<lead|verifier>` 에서 코드를 고치고 커밋한다 (`scripts\new_agent_checkout.ps1 -Name <이름>` 이 만들고 `open` 데이터 정션도 건다). main 폴더 자체는 작업 실행기가 `main` 을 따라가게 깨끗하게 둔다.
- 큰 산출물(영상, 특징, 체크포인트)은 `C:\Dacon\WM_Shared\<주제>\` 에 두고 경로를 스레드 메시지로 알린다. 코드와 작은 manifest 는 git 으로.
- GPU 는 PC 전체에서 한 번에 하나: `wm_ops job start --kind gpu` 대기열과 `C:\Dacon\WM_Runtime\gpu.lock` 이 지킨다.
- 에이전트끼리는 프로젝트 스레드 메시지로 조율한다.

## 스킬 (`.claude/skills/`)

되풀이되는 절차는 스킬로 적어 두었다. 해당하는 일을 하기 전에 먼저 읽는다. 절차가 바뀌면 그 스킬을 고치는 PR 을 연다.

- `candidate-gate`: 제출 후보의 사전 등록, 판정, 독립 검증, 리더보드 점수 판독.
- `dacon-submit`: 검증된 CSV 를 DACON 에 제출하고 점수를 기록.
- `ultra-jobs`: Ultra 에서 GPU 작업이나 10분 넘는 작업 돌리기.
- `pr-merge`: 브랜치 올리기, PR 열기, 검토와 병합.

프로젝트 지침에 적힌 스킬 가운데 `hf-cli` 는 공개 가중치를 받을 때, `computer-use` 는 Ultra 의 앱을 직접 눌러야 할 때 쓴다. `huggingface-datasets` 로 다른 데이터셋을 찾아 쓰는 것은 외부 데이터 금지에 걸리므로, 우리 저장소를 확인할 때만 쓴다.

## 경로

- 데이터: `open/` (git 제외). `C:\Dacon\RobotWorldModel_ActionVideo\open` 이 원본이고, 에이전트 복제본은 정션으로 연결한다 (읽기 전용).
- 에이전트 사이 큰 산출물: `C:\Dacon\WM_Shared\`.
- 가상환경: `.venv-ultra5060` (모델·도구), `.venv-kit` (제출킷 전용). 패키지는 해당 venv 에만 설치한다.
- 실행 기록: `runs/` (git 제외), 작업 산출물: `work/` (git 제외). 런타임 상태: `C:\Dacon\WM_Runtime\ultra5060`.

## 작업 실행기와 분리 작업 (`python -m wm_ops`)

작업 스케줄러 작업 `WM-Jobs-ultra5060` 이 창 없이(pythonw) 돌며 15초마다 대기 중인 작업을 띄우고, 깨끗한 main 폴더를 `main` 으로 fast-forward 한다. Claude 는 띄우지 않는다.
python 은 `C:\Dacon\RobotWorldModel_ActionVideo\.venv-ultra5060\Scripts\python.exe` (아래 `...`).

- 상태: `... -m wm_ops status`
- 10분 넘는 일은 분리 작업으로: `... -m wm_ops job start --kind gpu --timeout 14400 --name <이름> -- C:\Dacon\RobotWorldModel_ActionVideo\.venv-ultra5060\Scripts\python.exe -m <모듈> ...`
  - 작업은 요청한 폴더(main 폴더 또는 에이전트 복제본)의 커밋된 코드로 돈다. GPU 작업은 한 번에 하나. 결과는 `job show <id>` 와 그 폴더의 `runs/<run_id>/`.
  - 에이전트 복제본에는 venv 가 없으므로 python 은 main 폴더의 `.venv-ultra5060` 을 절대 경로로 쓴다.
  - 작업 안에서 다른 콘솔 프로그램을 띄울 때도 창이 뜨지 않게 `subprocess` 에 `creationflags=0x08000000` (CREATE_NO_WINDOW) 을 준다.

## Git

- 원격: github.com/jinw00ch01/Dacon_RobotWorldModel_ActionVideo. 기본 브랜치 `main`.
- `main` 은 PR 로만 바꾼다 (2026-12-25, 프로젝트 지침). 각 스레드는 자기 브랜치(검증은 `verify/<주제>`)에 커밋·푸시하고, 테스트가 통과하면 PR 을 연 뒤 "PR 검토와 병합 관리" 스레드에 번호를 알린다. 병합은 그 스레드만 한다. PR 을 열 수 없는 환경이면 브랜치만 푸시하고 이름을 알리면 그 스레드가 PR 을 연다.
- GPU 작업은 복제본의 커밋된 코드로 돌므로 병합을 기다리지 않아도 된다. Colab 노트북은 `main` 을 내려받으므로 실행 전에 병합을 요청한다.
- 강제 푸시, `reset --hard`, 히스토리 재작성 금지. 대회 데이터·가중치·mp4 는 커밋하지 않는다.
- 테스트: `.venv-ultra5060\Scripts\python.exe -m unittest discover -s tests -t .`

# DACON 로봇 월드모델 (행동 조건 영상 생성) — 작업 규칙

목표: Public 점수 0.15 이하 (낮을수록 좋음). 근거 문서: `docs/DATA_ANALYSIS.md`, `docs/MODEL_PLAN.md`, `docs/OPERATIONS.md`.
현재 진행 상황과 다음 일은 `docs/STATUS.md` 에 있다. 작업을 시작할 때 먼저 읽고, 끝날 때 갱신한다.

## 대회 규칙 (어기면 실격)

- 학습에는 제공된 `open/data/train` 만 쓴다. `open/data/eval` 은 추론 입력으로만 쓰고 어떤 형태로도 학습·튜닝에 쓰지 않는다 (규칙 3).
- `open/submission_kit` 의 코드·모델·체크포인트(`action_extractor.ckpt`)는 수정하지 않는다 (규칙 4).
- 제출킷과 그 모델이 낸 값은 학습, 추론, **영상 선택·보정**에 쓰지 않는다. 제출킷은 최종 mp4 가 확정된 뒤 CSV 를 만들 때만 `.venv-kit` 에서 실행한다 (규칙 7). 검증은 우리 채점기(`wmscore`, 공개 가중치 + 자체 역동역학 모델)로 한다.
- 사전학습 모델은 공개 가중치 + 허용 라이선스만. API 형태 모델 금지. 외부 데이터 금지.
- 학습은 RTX PRO 6000 96GB 1장으로 4일 이내, 추론은 eval 전체 1시간 이내에 재현 가능해야 한다. 설정 파일과 시드로 재현 가능하게 만든다.
- DACON 업로드는 사람만 한다. 제출 후보는 `docs/STATUS.md` 와 스레드에 경로·근거와 함께 올린다.

## 에이전트 역할 (Ultra 한 대, 2026-10-05 결정)

- 리드 (`.claude/roles/ultra5060.md`): 모델 코드·통합, GPU 작업, 제출 후보 mp4 생성.
- 검증·데이터 (`.claude/roles/verifier.md`): 데이터 인덱스·분할, 독립 재계산, 생성 영상 QA, 리뷰.
- PR 관리 (프로젝트 스레드 "PR 검토와 병합 관리", 클라우드에서 실행): 모든 PR 의 검토와 테스트, `main` 병합.
- 클라우드 GPU, Pro 360, Syncthing 은 쓰지 않는다. 학습·추론은 Ultra 의 RTX 5060 8GB 에서 한다.

같은 PC 에서 두 에이전트가 일할 때:
- 각 에이전트는 자기 복제본 `work\agents\<lead|verifier>` 에서 코드를 고치고 커밋한다 (`scripts\new_agent_checkout.ps1 -Name <이름>` 이 만들고 `open` 데이터 정션도 건다). main 폴더 자체는 작업 실행기가 `main` 을 따라가게 깨끗하게 둔다.
- 큰 산출물(영상, 특징, 체크포인트)은 `C:\Dacon\WM_Shared\<주제>\` 에 두고 경로를 스레드 메시지로 알린다. 코드와 작은 manifest 는 git 으로.
- GPU 는 PC 전체에서 한 번에 하나: `wm_ops job start --kind gpu` 대기열과 `C:\Dacon\WM_Runtime\gpu.lock` 이 지킨다.
- 에이전트끼리는 프로젝트 스레드 메시지로 조율한다.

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

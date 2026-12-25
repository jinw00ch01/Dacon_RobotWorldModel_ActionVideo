# 멀티 에이전트 운영 (Ultra 한 대)

2026-10-05 결정: 프로젝트는 Galaxy Book6 Ultra 한 대로 진행하고, 클라우드 GPU 는 빌리지 않으며, Pro 360 과 Syncthing 은 쓰지 않는다. 2026-12-25 결정: 더 큰 모델의 학습만 Colab 유료 단위로 한다 (`docs/GPU_RENTAL.md`).

## 스레드 구성 (2026-12-25)

프로젝트 지침에 따라 세부 작업마다 스레드를 하나씩 둔다. 아래 "구조" 의 두 에이전트는 그대로이고, 나머지 스레드는 클라우드에서 돈다.

| 스레드 | 도는 곳 | 맡은 일 | 스킬 |
|---|---|---|---|
| 모델 개선과 제출 후보 만들기 (리드) | Ultra `work\agents\lead` | 학습, 생성, 판정, 제출 후보 CSV | `candidate-gate`, `ultra-jobs` |
| 제출 후보 독립 검증하기 (검증) | Ultra `work\agents\verifier` | 독립 재채점, 형식 QA, 판정 기준 검토 | `candidate-gate`, `ultra-jobs` |
| DACON에 CSV 직접 제출하기 | 클라우드, 제출 명령만 Ultra | 검증된 CSV 제출, 점수 기록 | `dacon-submit` |
| PR 검토와 병합 관리 | 클라우드 | PR 검토, 테스트, `main` 병합 | `pr-merge` |
| 재학습용 GPU 경로 찾기 | 클라우드 | 재학습에 쓸 GPU 조사 | |
| 새 목표치와 skills 만들기 | 클라우드 | `docs/TARGETS.md` 와 스킬 | |

후보 하나가 지나는 길: 리드가 사전 등록하고 판정 → 통과하면 CSV 경로, sha256, 근거를 스레드에 남김 → 검증 스레드가 독립 확인 → 제출 스레드가 내고 점수를 알림 → 리드가 C 로 판독하고 기록.

Ultra 에서 도는 스레드에는 다른 스레드가 메시지를 직접 보낼 수 없다. 프로젝트 채팅의 코디네이터에게 전달을 부탁한다.

## 구조

```
     이 프로젝트 (claude.ai Projects) — 코디네이터 Claude 가 스레드 배정
            │                                  │
   ┌────────┴─────────┐   스레드 메시지   ┌────────┴───────────┐
   │ 리드 스레드       │◄──────────────►│ 검증·데이터 스레드   │   둘 다 Ultra 의 Claude 앱
   │ work\agents\lead  │                 │ work\agents\verifier │   (각자 git 복제본)
   └────────┬─────────┘                 └────────┬───────────┘
            │  open 정션 → C:\Dacon\RobotWorldModel_ActionVideo\open (원본 데이터, 읽기 전용)
            │  큰 산출물 → C:\Dacon\WM_Shared\
            └── python -m wm_ops job start ──► WM-Jobs-ultra5060 (작업 스케줄러, 창 없음) ── RTX 5060 작업 한 번에 하나
```

- **에이전트** = 이 프로젝트의 스레드 세션 두 개. 리드(`.claude/roles/ultra5060.md`)와 검증·데이터(`.claude/roles/verifier.md`). 서로 스레드 메시지로 조율한다.
- **작업 폴더**: 에이전트마다 자기 복제본 `work\agents\<이름>` (`scripts\new_agent_checkout.ps1 -Name <이름>`, 데이터 정션 포함). main 폴더 `C:\Dacon\RobotWorldModel_ActionVideo` 는 venv·데이터·설정이 있는 곳이고, 작업 실행기가 `main` 을 따라가도록 깨끗하게 둔다.
- **작업 실행기** `WM-Jobs-ultra5060`: 로그온 시 시작, 죽으면 1분 뒤 재시작. `pythonw -m wm_ops serve` 가 15초마다
  1. 죽은 작업을 `lost` 로 표시하고,
  2. 대기 중인 작업을 띄우고 (GPU 작업은 PC 전체에서 한 번에 하나, `C:\Dacon\WM_Runtime\gpu.lock`),
  3. 깨끗한 main 폴더를 5분마다 `main` 으로 fast-forward 한다.
  작업은 요청한 복제본의 커밋된 코드로 돌고, 끝나면 다음 대기 작업을 바로 띄운다. Claude 는 띄우지 않는다.
- **다른 프로젝트와 GPU 나눠 쓰기** (2026-10-06, `wm_ops/gpu_share.py`): 이 PC 의 다른 프로젝트(예: microstructure-hardness-prediction)는 GPU 명령을 `python C:\Dacon\RobotWorldModel_ActionVideo\wm_ops\gpu_turn.py --who <이름> -- <명령>` 으로 감싸 실행한다. `gpu_turn.py` 가 `C:\Dacon\WM_Runtime\gpu.request` 를 쓰면 실행기가 다음 폴링(15초 이내)에 우리 GPU 작업의 실제 작업 프로세스를 일시정지(suspend)하고 대기 GPU 작업도 잡아 두며 `gpu.granted` 를 쓴다. 명령이 끝나거나 그 프로세스가 죽으면 요청이 사라지고 우리 작업은 멈춘 곳에서 재개된다. 아무것도 강제 종료하지 않는다. 일시정지된 시간도 작업 타임아웃에 포함되고, 멈춘 작업의 VRAM 은 그대로 잡혀 있을 수 있다(WDDM 이 내보낼 수도 있다).
  - **통째로 넘기기** (2026-10-09 부터 microstructure 와 쓰는 방식): `C:\Dacon\WM_Runtime\handover_after_jobs.py <job_id>...` 가 지정한 우리 작업이 끝나면 `gpu_turn.py --who microstructure` 로 `hardness_hold.py` 를 띄워 우리 GPU 작업을 새로 시작하지 않게 막고 `handover_started.json` 을 쓴다. 그쪽은 이 파일이 생기고 `gpu.lock` 이 없을 때 시작하고, 끝나면 `hardness_gpu_done` 을 만들어 돌려준다(없으면 12시간 뒤 자동 반납). 두 세션은 같은 PC 의 세션 간 메시지(SendMessage)로 "양도·시작·반납"을 알리지만 기준은 파일이다. 우리가 급히 GPU 가 필요하면 메시지로 요청하고, 그쪽은 진행 중인 실행이 끝나는 대로 반납한다.
- **창이 뜨지 않게**: 실행기는 콘솔이 없는 pythonw 로 돌고, 자식 프로세스는 모두 `CREATE_NO_WINDOW` 로 띄운다. Windows 11 은 새 콘솔을 Windows Terminal 창으로 넘기기 때문에, 이전 Syncthing 감시 프로세스(숨김 PowerShell)와 `DETACHED_PROCESS` 로 띄운 작업이 창을 띄웠다.

## 설치 (Ultra, 완료)

```
scripts\setup_env.ps1 -Role ultra5060 -Kit     # .venv-ultra5060 (torch 2.8.0+cu128), .venv-kit (제출킷 고정 버전)
scripts\setup_node.ps1                         # configs/local-node.json, 작업 WM-Jobs-ultra5060 (창 없음)
scripts\new_agent_checkout.ps1 -Name lead      # 에이전트 복제본 (verifier 도 같은 방식)
```

- 상태: `.venv-ultra5060\Scripts\python.exe -m wm_ops status`
- 멈춤/재개: `... -m wm_ops stop` / `... -m wm_ops resume` (실행 중인 작업은 계속 돈다)

## Colab 을 Claude 가 직접 다루기 (colab-mcp)

2026-12-25 에 JINWOO 요청으로 Ultra 에 등록했다. [colab-mcp](https://github.com/googlecolab/colab-mcp) 를 쓰면 Claude 가 Ultra 의 Chrome 에 열린 Colab 노트북에 셀을 넣고, 실행하고, 출력을 읽을 수 있다. GPU 종류 고르기, 실행 중인 셀 멈추기, 남은 단위 보기, 런타임 지우기는 colab-mcp 에 도구가 없다. JINWOO 가 Colab 화면에서 하거나, Claude 가 Chrome 도구로 한다 (아래 "Chrome 도구로 화면 누르기").

**순서**

1. Ultra 에서 `C:\Dacon\RobotWorldModel_ActionVideo` 폴더로 새 세션을 연다. 등록하기 전(2026-12-25 01:43 KST)에 연 세션에는 colab-mcp 가 없다.
2. JINWOO 가 Ultra 앞에 있고 Chrome 에서 Colab 에 로그인돼 있는지 먼저 묻는다. 그다음 `open_colab_browser_connection` 을 부르면 Chrome 에 scratchpad 노트북이 열리고, JINWOO 가 60초 안에 **Connect** 를 누른다 (로컬 네트워크 접근을 묻는 창이 뜨면 허용한다). 시간을 넘기거나 호출을 취소하면 그 세션에서는 다시 연결되지 않으므로 새 세션을 연다.
3. JINWOO 가 그 노트북에서 런타임 > 런타임 유형 변경 으로 GPU 를 고른다. 연결되면 오른쪽 아래의 GPU 이름부터 본다. 고른 GPU 가 없으면 Colab 은 묻지 않고 T4 로 연결하고 단위를 쓴다 (`docs/GPU_RENTAL.md` 4절). 유형을 바꾸면 돌던 셀이 끊기므로 셀을 실행하기 전에 한다. GPU 에 연결된 동안에는 아무것도 돌리지 않아도 단위가 줄어든다.
4. 학습 노트북의 셀을 `add_code_cell` 로 옮기고 `run_code_cell` 로 차례로 실행한다. Drive 접근 창은 JINWOO 가 허용한다.
5. 학습 셀은 도구 호출이 끊겨도(한도 10분) Colab 에서 계속 돈다. 진행은 `get_cells` 에 `includeOutputs` 를 켜서 읽는다.
6. 끝나면 JINWOO 가 런타임 > 런타임 연결 해제 및 삭제 를 누르고, 런타임 > 세션 관리 에 남은 세션이 없는지 본다.

**Chrome 도구로 화면 누르기** (Claude in Chrome, `mcp__claude-in-chrome__*`)

- **먼저 어느 PC 의 Chrome 인지 본다.** 확장은 JINWOO 의 다른 노트북에도 연결돼 있고, Ultra 의 Chrome 이 닫히면 도구가 알리지 않고 그쪽으로 넘어간다 (2026-12-25 09:15 KST 에 그랬다). `list_connected_browsers` 에서 `onThisComputer` 가 `true` 인 것을 `select_browser` 로 고른다. Ultra 의 Chrome 은 시작 메뉴 바로가기로 켠다.
- **GPU 요청을 짧게 되풀이하지 않는다.** 2026-12 중순부터 "악용이 의심된다"(suspected abusive activity)는 문구와 함께 런타임 접속이 통째로 막혔다는 신고가 이어진다. 12-25 에 본 최근 이슈 40건 가운데 15건이고, 구글이 답한 것은 없었다. 신고자들이 적은 원인은 자동 재시도([6482](https://github.com/googlecolab/colabtools/issues/6482), [6523](https://github.com/googlecolab/colabtools/issues/6523)), 짧은 사이의 재연결([6519](https://github.com/googlecolab/colabtools/issues/6519)), 도우미 도구로 런타임을 만들고 지운 것([6528](https://github.com/googlecolab/colabtools/issues/6528), [6543](https://github.com/googlecolab/colabtools/issues/6543))이다. 구글이 확인해 준 원인은 아니다.
  - GPU 하나를 골라 연결을 한 번 누르고 그 탭을 오래 열어 둔다. T4 로 바뀌면 한 번만 지우고 바로 다시 시도하지 않는다.
  - `google-colab-cli` 로 런타임을 요청하지 않는다. 한 스레드만 이 계정의 Colab 을 다룬다.
  - 계정이 막혔다는 문구가 나오면 멈추고 JINWOO 에게 알린다.
- Claude 가 자기가 연 탭에서 Colab 메뉴를 누를 수 있다. 2026-12-25 에 런타임 유형 변경, 연결, 리소스 보기, 세션 관리, 런타임 삭제, 셀 실행, Drive 연결을 해 봤다. 셀 멈추기와 colab-mcp 가 연 탭에서의 조작은 해 보지 않았다. computer-use 는 브라우저를 볼 수만 있고 누르지 못한다.
- GitHub 에서 연 노트북은 첫 셀을 실행할 때 "경고: 이 노트북은 Google에서 작성하지 않았습니다" 가 뜬다. `main` 에 있는 우리 노트북이면 "무시하고 계속하기" 를 누른다.
- Drive 연결: "Google Drive에 연결" 을 그냥 누르면 도구가 볼 수 없는 별도 창이 열린다. Ctrl+Shift 를 누른 채 클릭하면(`modifiers: "ctrl+shift"`) 같은 탭 그룹에 열린다. "계속" 을 두 번 누르면 탭이 닫히고 20~30초 뒤에 연결된다. 셀은 2분쯤 기다리다 포기하므로 이어서 바로 누른다. JINWOO 가 Claude 가 눌러도 된다고 했다 (2026-12-25 08:51 KST). 비밀번호나 본인 확인을 요구하면 입력하지 않고 멈춘 뒤 알린다.
- "연결 중" 일 때 GPU 종류만 바꾸면 새 요청이 나가지 않는다. 노트북을 새로 열고, 종류를 고르고, 연결을 누른다. GitHub 에서 연 노트북은 저장되지 않아서 새로 열면 설정 칸에 적은 값도 사라진다.
- 남은 세션과 단위는 [Colab 시작 페이지](https://colab.research.google.com/notebooks/intro.ipynb)에서 본다. scratchpad(`empty.ipynb`)는 열자마자 CPU 런타임에 연결되고 시간당 약 0.08단위를 쓴다.
- 오른쪽 위가 "연결 중" 인 동안 탭은 GPU 를 계속 다시 요청하고, 6분쯤 지나면 T4 로 연결되기도 한다. T4 가 연결되면 바로 지운다. 그만두려면 탭을 닫거나 다른 주소로 옮긴 뒤 세션 관리에 남은 세션이 없는지 본다.

**주의**

- Ultra 에서 연 Chrome 탭에만 붙는다. 다른 노트북에서 연 Colab 탭이나 Claude 앱의 내장 브라우저에는 붙지 않는다.
- 셀을 실행하면 런타임이 저절로 연결된다. A100 을 골라 둔 노트북이면 그때부터 단위가 쓰이므로, 런타임을 삭제한 뒤에는 그 노트북에서 셀을 실행하지 않는다.
- 학습하는 동안 Ultra 를 켜 두고 그 탭을 닫지 않는다. 체크포인트와 로그는 Drive 에 남긴다.
- Claude 세션이 끝나면 연결도 끊긴다. 새 세션에서 돌고 있는 노트북에 다시 붙는 방법: 2번에서 열린 연결 창의 "별도의 탭 연결" 에서 토큰을 복사하고 Connect 를 누른다. 그 scratchpad 탭을 닫고, 돌고 있는 노트북에서 Ctrl+Shift+P > "로컬 Colab MCP 서버에 연결" 에 토큰을 붙여 넣는다.

**확인한 범위** (2026-12-25, CPU 런타임, 등록한 설정을 그대로 읽는 시험용 클라이언트)

- 확인함: 연결, 셀 실행, 도는 중 출력 읽기, 호출을 취소해도 셀이 끝까지 도는 것, 런타임 유형을 바꿔도 연결이 유지되는 것. Ultra 에서 새로 연 프로젝트 스레드가 서버를 띄우고 도구 목록을 읽는 것.
- 확인하지 않음: 실제 Claude 세션에서 노트북에 연결하기, GPU 학습, Drive 연결, 돌고 있는 노트북에 다시 붙기(모의 연결로만 확인), 셀에서 `runtime.unassign()` 으로 런타임 반납하기.

**등록 내용**: Ultra 의 `~/.claude.json` 에 이 폴더 전용으로 들어 있고 git 에는 없다. README 의 설정과 다른 점은 세 가지다.

- 버전 고정: README 대로 등록하면 서버가 뜰 때마다 GitHub 의 최신 커밋과 그때의 최신 패키지를 쓴다. 단위를 쓰는 학습 중에 시험하지 않은 버전이 뜨지 않도록 시험한 커밋을 주소 끝에 붙이고, 패키지는 `UV_EXCLUDE_NEWER` 시각까지 나온 것만 쓰게 했다. 버전을 올릴 때는 두 값을 함께 바꾸고 CPU 런타임에서 연결을 다시 시험한다.
- `UV_PYTHON_INSTALL_DIR`: Claude 앱 안에서는 uv 가 AppData 에 Python 을 설치하지 못해 서버가 뜨지 않는다. `C:\Dacon\WM_Runtime\uv\python` 은 서버가 쓰는 Python 이므로 지우지 않는다.
- `timeout`: 30초면 Connect 를 기다리는 호출이 끊겨서 10분으로 늘렸다.

다시 등록할 때는 `claude mcp remove colab-mcp -s local` 로 빼고 Git Bash 에서 아래를 실행한다.

```
claude mcp add-json colab-mcp '{"type":"stdio","command":"uvx","args":["git+https://github.com/googlecolab/colab-mcp@b9ab3899e0f1fa493390b1fd6d54aa2e464ecdf1"],"env":{"UV_PYTHON_INSTALL_DIR":"C:\\Dacon\\WM_Runtime\\uv\\python","UV_EXCLUDE_NEWER":"2026-12-24T17:00:00Z"},"timeout":600000}' --scope local
```

## DACON 제출 (공식 API)

제출은 프로젝트 스레드 "DACON에 CSV 직접 제출하기" 가 한다. 검증을 통과한 CSV 의 경로와 sha256 을 받은 뒤에만 올리고, 시험 삼아 올리지 않는다.
CSV 가 약 27.8MB 라 브라우저 첨부 도구(10MB 미만)로는 올릴 수 없어서 [DACON 제출 API](https://dacon.io/en/forum/403557) 를 쓴다.

- 준비 (한 번): 토큰은 JINWOO 가 직접 저장한다 (`tools/submit_dacon.py` 맨 위의 PowerShell 명령, 이 Windows 계정만 풀 수 있게 암호화된다). 에이전트는 토큰을 묻거나 출력하지 않는다. DACON 의 파이썬 패키지는 설치하지 않는다. 스크립트가 같은 요청을 직접 보내며, 이유는 스크립트 맨 위에 있다.
- 확인: `.venv-ultra5060\Scripts\python.exe tools\submit_dacon.py check --csv <파일> --sha256 <검증된 값>` (아무것도 보내지 않는다)
- 제출: `check` 를 `submit` 으로 바꾸고 `--memo "<설명>"` 을 붙인다. 업로드가 끝나기 전에 끊기지 않게 명령의 시간 제한을 15분 이상으로 잡는다. 한 번만 보내고 다시 시도하지 않는다.
- 기록: `C:\Dacon\WM_Shared\submissions\dacon_submissions.jsonl`. 보내기 직전과 응답을 받은 뒤에 한 줄씩 남고, DACON 의 응답이 그대로 들어간다. 같은 파일은 마지막 줄의 `submitted` 가 `false` 일 때만 다시 보낼 수 있다.
- 점수는 [제출 페이지](https://www.dacon.io/competitions/official/236736/mysubmission) 에서 읽는다. 결과가 `unknown outcome` 이면 페이지에 올라갔는지 먼저 보고, 올라가지 않은 것을 확인했을 때만 그 줄의 `submitted` 를 `false` 로 고친다.
- 첫 제출(2026-12-25)에서 확인한 것: 마감된 대회의 제출도 받는다. 27.8MB 파일의 업로드와 채점이 약 11초 만에 끝났고, 두 점수가 바로 제출 페이지에 나왔다. 같은 날 두 번째 제출도 받아 주었다. 마감 뒤의 하루 한도가 몇 번인지는 아직 모른다 (규칙 페이지에는 10회).
- 응답의 `message`: `ok` 접수 (이때 `data` 는 Public 점수다), `day_max_count` 하루 횟수 초과, `over_max_count` 전체 횟수 초과, `wrong` 파일 오류. `wrong` 의 `data` 는 1·901 머리글, 2·902 파싱, 3·903 행 개수, 4·904 그 밖의 값, 21 데이터 타입, 9021 숫자 자리에 문자.
- 제출 페이지의 "제출선택" 과 "최종 저장" 은 누르지 않는다 (최종 채점 파일을 바꾸는 버튼이고 Public 순위와는 관계없다).

## 기록

- 2026-10-05: 두 노트북(Pro 360) 구성을 위해 Syncthing 교환·참여 코드 페어링을 만들었다가, Ultra 단독 결정에 따라 모두 지웠다 (git 기록에 남아 있음). Pro 에 설치된 것은 `scripts/uninstall_pro360.ps1` 로 지운다.
- AFDA 프로젝트(github.com/jinw00ch01/Dacon_AFDA_Challenge)에서 가져온 교훈:
  - Store 앱(Claude 데스크톱) 터미널은 `%LOCALAPPDATA%` 쓰기를 앱 샌드박스로 돌린다 (이 Ultra 에서도 확인). 런타임 상태는 `C:\Dacon\WM_Runtime` 에 두고, 오래 도는 프로세스는 작업 스케줄러로만 띄운다.
  - GPU 드라이버 리셋(TDR)으로 학습이 죽을 수 있다. 체크포인트를 자주 저장하고, 죽은 작업은 `lost` 로 표시해 새 작업으로 재개한다.
  - 검증 데이터가 학습에 섞이지 않게 데이터셋 단위 분할을 고정한다 (`configs/splits/`).
- 무인 `claude -p` 루프(AFDA 방식)는 쓰지 않는다. Claude Code 권한 검사가 스스로 권한을 허용하는 에이전트 생성을 막았고, 에이전트는 사람이 보는 프로젝트 스레드로만 돈다.

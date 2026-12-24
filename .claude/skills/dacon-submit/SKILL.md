---
name: dacon-submit
description: 검증을 통과한 제출 CSV 를 DACON 대회(236736)에 실제로 제출하고, Public/Private 점수와 순위를 읽어 기록하는 절차. "제출해", "CSV 올려", "DACON 에 업로드", "점수 나왔어?", "우리 몇 위야?" 같은 요청을 받았을 때, 제출 스레드가 새 CSV 의 경로와 sha256 을 받았을 때 반드시 쓴다. 제출은 되돌릴 수 없으므로 보내기 전 확인 목록과 누르면 안 되는 버튼을 먼저 읽는다.
---

# DACON 제출

제출은 되돌릴 수 없고 하루 한도가 있다. 같은 파일이 두 번 나가지 않게 스레드 "DACON에 CSV 직접 제출하기" 한 곳에서만 낸다. 다른 스레드라면 제출하지 말고 `candidate-gate` 스킬 4절의 틀로 그 스레드에 넘긴다.

프로젝트 지침이 직접 제출을 맡겼으므로, 아래 확인을 모두 통과한 CSV 는 건마다 JINWOO 에게 다시 묻지 않는다.

## 1. 보내기 전 확인

- 사전 등록한 판정을 통과했다: `docs/STATUS.md` 의 등록 항목과 `verdict.json` 의 `"PASS": true`.
- 검증 스레드가 독립 검증을 통과시켰고, Ultra 에 있는 파일의 sha256 이 그 스레드가 알려 준 값과 같다.
- 제출킷이 만든 CSV 그대로다. 고치거나 다른 CSV 와 합친 파일은 내지 않는다 (규칙 6).
- 처음 내는 파일이다: `C:\Dacon\WM_Shared\submissions\dacon_submissions.jsonl` 과 제출 페이지 목록에 없다.
- 오늘 낸 횟수가 한도 안이다. 규칙 페이지의 한도는 하루 10회다 (마감 뒤에도 같은지는 미확인).
- JINWOO 가 제출을 멈추라고 하지 않았다.

하나라도 아니면 내지 않고, 무엇이 빠졌는지 알린다.

## 2. 제출

공식 제출 API 로 낸다 (2026-12-25, JINWOO 결정). CSV 가 약 27.8MB 라 브라우저 첨부 도구(10MB 미만)로는 붙일 수 없다. 응답 코드의 뜻과 기록 규칙은 `docs/OPERATIONS.md` 의 "DACON 제출 (공식 API)" 절에 있고, 이 스킬과 다르면 그 절을 따른다.

두 명령 모두 Ultra 에서, 최신 `main` 이 들어 있는 저장소 폴더 안에서 실행한다.

```powershell
$py = "C:\Dacon\RobotWorldModel_ActionVideo\.venv-ultra5060\Scripts\python.exe"
& $py tools\submit_dacon.py check  --csv <파일> --sha256 <검증된 값>
& $py tools\submit_dacon.py submit --csv <파일> --sha256 <검증된 값> --memo "<제출 N, 바꾼 것>"
```

1. `check` 는 아무것도 보내지 않는다. `ready` 가 나왔을 때만 다음으로 간다. `refused` 가 나오면 이유를 읽고 멈춘다.
2. `submit` 은 한 번만 실행한다. 명령의 시간 제한은 15분 이상으로 잡고, 도구의 상한이 더 짧으면 백그라운드로 돌린다. 백그라운드로 돌렸으면 끝난 것을 확인할 때까지 턴을 끝내지 않는다. 턴이 끝나면 Ultra 의 세션이 몇 분 안에 멈추고 업로드도 함께 끊긴다. 업로드 도중에 끊기면 제출됐는지 알 수 없게 된다.
3. DACON 이 거절하면 (`"submitted": false`) 응답 코드를 읽는다. 하루 횟수 초과면 다음 날 내고, 파일 오류면 리드에게 돌려보낸다.
4. `unknown outcome` 이 나오면 제출 페이지에 올라갔는지 먼저 본다. 확인하기 전에는 다시 보내지 않는다.

토큰은 JINWOO 가 직접 암호화해 저장한다. 달라고 하거나, 출력하거나, 채팅, 기록, 커밋에 적지 않는다. 만료됐으면 `tools/submit_dacon.py` 맨 위의 저장 명령을 알려 드린다.

첫 제출(2026-12-25)에서 확인한 것: 마감된 대회의 제출도 받는다. 업로드와 채점은 약 11초 걸렸고, 접수되면 (`"message": "ok"`) 응답의 `data` 가 Public 점수다. Private 은 제출 페이지에만 나온다.

## 3. 점수와 순위 읽기

- 점수: https://www.dacon.io/competitions/official/236736/mysubmission 의 목록. "최신순" 탭에서 파일 이름과 시각으로 찾는다. 점수 칸의 위가 Public, 아래가 Private 이다.
- **"제출선택" 동그라미와 "최종 저장" 버튼은 누르지 않는다.** 최종 채점 파일을 바꾸는 버튼이고 Public 순위와는 관계없다. JINWOO 가 말할 때만 누른다.
- 순위: https://www.dacon.io/competitions/official/236736/leaderboard 는 PRIVATE 탭이 먼저 열린다. PUBLIC 탭을 눌러 1위 점수와 우리 순위를 함께 적는다. 1위 점수가 `docs/TARGETS.md` 와 다르면 목표도 고친다.
- 순위표에는 팀의 가장 좋은 Public 이 남으므로, 새 점수가 나빠도 순위는 내려가지 않는다.

## 4. 판독, 기록, 알림

1. `python tools/targets.py read --public <값> --private <값> --changed <바뀐 클립 수>` 로 승패와 닿은 목표를 본다. 후보마다 등록한 기준으로 읽어야 하므로, 넘겨받은 틀의 "판독" 줄에 적힌 옵션을 그대로 쓴다. 제출 5 와 비교하기로 먼저 등록한 후보(`v5_24k`, `v5_32k`, `n1`, `n12`)는 `--changed` 대신 `--candidate <이름>` 이다 (STATUS 39).
2. `docs/EXPERIMENTS.md` 의 제출 행과 `docs/STATUS.md` 에 점수, C, 판독을 적어 PR 로 올린다 (`pr-merge` 스킬).
3. JINWOO 에게 알린다. 첫 문장에 Public 점수와 순위, 다음 목표까지 남은 차이를 쓴다. 그다음에 Private, 판독 결과, 페이지 링크를 붙인다.
4. 모델 스레드와 검증 스레드에 같은 숫자를 전한다. 둘 다 Ultra 에서 도므로 코디네이터에게 전달을 부탁한다.

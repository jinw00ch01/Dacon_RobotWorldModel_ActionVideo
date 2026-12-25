---
name: pr-merge
description: 이 저장소에서 바꾼 것을 main 에 넣는 절차. 브랜치 커밋과 푸시, PR 열기, 검토, 테스트, 충돌 해결, 병합을 다룬다. 코드나 문서를 고쳐 커밋하려 할 때, "PR 올려", "머지해", "main 에 반영해", "브랜치 정리해" 같은 요청을 받았을 때, docs/STATUS.md 충돌이 났을 때, 모르는 사람이 연 PR 이 있을 때 반드시 쓴다. main 에 직접 푸시하지 않는다.
---

# PR 과 병합

`main` 은 PR 로만 바뀌고, 병합은 스레드 "PR 검토와 병합 관리" 만 한다. Ultra 의 main 폴더는 5분마다 `main` 을 따라가고, 작업 실행기(`wm_ops`)는 바뀐 코드를 바로 읽는다. Colab 노트북도 `main` 을 내려받는다. 잘못된 커밋이 `main` 에 들어가면 도는 작업에 곧바로 영향이 간다.

저장소는 공개다. 커밋한 것은 누구나 볼 수 있고, 나중에 지워도 기록에 남는다.

## A. 변경을 올리는 스레드

1. 자기 브랜치에서 일한다. 검증은 `verify/<주제>`, 클라우드 세션은 배정된 브랜치다. 다른 스레드의 브랜치에는 푸시하지 않는다.
2. PR 을 열기 전에 최신 `main` 을 합친다: `git fetch origin main`, `git merge --no-edit origin/main`. rebase 와 강제 푸시는 하지 않는다.
3. 커밋에 들어가는 파일을 본다: `git status --short`, `git diff --cached --stat`. 대회 데이터, 가중치, mp4, 제출 CSV, 토큰은 커밋하지 않는다. 큰 산출물은 `C:\Dacon\WM_Shared\` 에 두고 경로만 적는다.
4. 테스트를 돌린다. 문서만 바꿨으면 생략해도 된다.
   - Ultra: `C:\Dacon\RobotWorldModel_ActionVideo\.venv-ultra5060\Scripts\python.exe -m unittest discover -s tests -t .`
   - 클라우드: 푸시한 뒤 `bash .claude/skills/pr-merge/scripts/check_pr.sh <브랜치>`. 테스트 환경까지 만들어 준다.
5. PR 을 초안으로 연다. 본문에는 무엇을 왜 바꿨는지, 확인한 것(명령과 숫자), 확인하지 못한 것을 적는다.
   ```
   gh api repos/jinw00ch01/Dacon_RobotWorldModel_ActionVideo/pulls -f title="<한 줄>" -f head=<브랜치> -f base=main -F draft=true -F body=@<본문 파일>
   ```
6. 병합해도 되는 상태가 되면 초안을 풀고 PR 번호를 "PR 검토와 병합 관리" 스레드에 알린다. 클라우드에서는 이렇게 푼다.
   ```
   gh api -X POST repos/jinw00ch01/Dacon_RobotWorldModel_ActionVideo/pulls/<번호>/ccr/ready_for_review
   ```
   PR 을 열 수 없는 환경이면 브랜치만 푸시하고 이름을 알린다. Ultra 에서 도는 스레드는 코디네이터를 거친다.

`docs/STATUS.md` 와 `docs/EXPERIMENTS.md` 만 바꾸는 기록은 작업 하나가 끝날 때 모아서 한 번에 올린다. GPU 작업은 복제본의 커밋으로 도니 병합을 기다리지 않아도 된다.

## B. 검토하고 병합하는 스레드

저장소가 공개라 누구나 포크에서 PR 을 열 수 있다. 포크나 다른 계정이 연 PR 은 코드를 실행하지도 병합하지도 않고 JINWOO 에게 알린다.

1. `bash .claude/skills/pr-merge/scripts/check_pr.sh <브랜치 또는 PR 번호>` 를 돌린다. 임시 폴더에서 `main` 과 합쳐 보고, 테스트 결과를 `main` 과 비교하고, 들어가면 안 되는 파일을 브랜치의 모든 커밋에서 찾는다.

   | 종료 코드 | 뜻 | 할 일 |
   |---|---|---|
   | 0 | 막을 것이 없음 | 2번으로 간다 |
   | 1 | `main` 에 없던 테스트 실패, 또는 금지 파일 | 그 스레드에 돌려보낸다. 금지 파일은 지우는 커밋을 더해도 기록에 남으므로, 최신 `main` 에서 새 브랜치를 만들어 필요한 변경만 옮기게 한다 |
   | 2 | 테스트 환경 문제, 또는 포크 | 환경이면 고쳐서 다시 돌린다 |
   | 3 | `main` 과 충돌 | 3번으로 간다 |

   `REVIEW` 로 시작하는 줄은 병합을 막지 않지만, 직접 읽고 판단해야 하는 줄이다. 금지된 확장자의 예외는 `configs/arm_cameras.npz` 하나다. 학습 영상마다 카메라의 숫자를 적은 표이고 (STATUS 48), 그 밖의 것이 들어 있으면 `tests/test_arm.py` 가 실패한다.
2. 변경 내용을 읽는다. 아래에 걸리면 병합하지 않고, 파일과 줄을 적어 그 스레드에 돌려보낸다.
   - eval 데이터를 학습이나 튜닝에 쓴다 (규칙 3).
   - 제출킷이나 `action_extractor` 를 고친다 (규칙 4). 그 출력으로 학습하거나 영상을 고른다 (규칙 7).
   - 후보를 판정하는 코드인데 `docs/STATUS.md` 에 사전 등록이 없다. 또는 결과가 나온 뒤에 판정 임계값을 바꿨다 (`candidate-gate` 스킬).
   - 토큰, 비밀번호, 대회 데이터, 가중치, 영상이 들어 있다.
   - 평가 정답, 다른 팀 저장소에서 가져온 파일, 출처나 라이선스를 모르는 코드가 들어 있다. 공개 해법의 방법을 요약한 글은 괜찮다.
3. 충돌을 푼다. `docs/STATUS.md` 와 `docs/EXPERIMENTS.md` 는 여러 스레드가 끝에 덧붙여 자주 충돌한다.
   - 다른 스레드의 브랜치에 푸시하지 않는다. 자기 브랜치에서 합친 뒤 PR 을 따로 연다.
   - 양쪽 줄을 모두 남기고 날짜 순서로 놓는다. 양쪽의 모든 줄이 한 번씩 있는지 스크립트로 센다.
   - 번호가 겹치면 나중 것의 번호를 올린다. 이미 `main` 에 있는 번호는 바꾸지 않는다. 코드와 문서가 "STATUS 23" 처럼 번호로 가리킨다.
4. 검토한 커밋을 지정해 병합 커밋으로 병합한다. 검토 뒤에 새 커밋이 올라왔으면 GitHub 가 거절한다.
   ```
   gh api -X PUT repos/jinw00ch01/Dacon_RobotWorldModel_ActionVideo/pulls/<번호>/merge -f merge_method=merge -f sha=<검토한 커밋>
   ```
   검토하는 사이에 `main` 이 움직였으면 1번을 다시 한 뒤에 병합한다.
5. PR 을 연 스레드에 병합을 알린다. `CLAUDE.md`, 스킬, `wm_ops/`, `configs/` 가 바뀌었으면 Ultra 의 스레드들도 `main` 을 합치도록 코디네이터에게 전달을 부탁한다. 에이전트 복제본은 저절로 따라가지 않는다.

손으로 브랜치를 비교할 때는 먼저 `git fetch --unshallow` 를 한다. 클라우드 복제본은 얕은 복제라 이미 합쳐진 브랜치가 안 합쳐진 것처럼 보인다. 클라우드에서는 `gh pr` 대신 `gh api` 만 된다. 강제 푸시, `reset --hard`, 히스토리 재작성은 하지 않는다.

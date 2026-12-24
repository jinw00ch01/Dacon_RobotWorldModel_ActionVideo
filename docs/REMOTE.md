# 다른 노트북에서 할 일 (원격 작업 안내)

Ultra(이 PC)는 켜 두고 AC 전원에 연결해 둔다. Claude 는 Ultra 에서 계속 일하고, 진우님은 다른 노트북의 브라우저와 Claude 앱만 쓰면 된다.

## 1. Colab 의 L4 로 v5 이어 학습 (2026-12-25)

A100 이 켜지지 않아서, 더 큰 모델(Cosmos3-Nano)은 Ultra 에서 먼저 학습한다. 그동안 멈춰 있는 v5 의 나머지 학습은 Colab 에서 L4 가 켜지면 그쪽에 맡기는 것을 권한다. 이유와 비용은 `docs/GPU_RENTAL.md` 3절에 있다. 단위는 원래 더 큰 모델에 쓰기로 한 것이라, v5 에 쓰기 전에 스레드에서 진우님께 확인받는다.

**L4 가 켜지는지 보기 (2~3분)**

2026-12-25 02:30~02:50 KST 에 Claude 가 Ultra 의 Chrome 에서 대신 해 봤다. L4, G4, A100 모두 배정되지 않았다 (`docs/GPU_RENTAL.md` 4절). 다시 볼 때도 Claude 에게 맡길 수 있다.

1. [Colab](https://colab.research.google.com/) 에서 아무 노트북이나 열고 런타임 > 런타임 유형 변경 > L4 GPU > 저장. 오른쪽 위 연결을 누른다.
2. 연결되면 런타임 > 리소스 보기에 나오는 GPU 이름과 "사용률: 약 N/시간" 을 스레드에 적는다. 안 되면 나온 문구를 적는다.
3. 런타임 > 런타임 연결 해제 및 삭제. 연결만 해 둬도 단위가 줄어든다.

L4 가 켜지지 않으면 더 할 일은 없다. v5 는 Nano 의 첫 학습이 끝난 뒤 Ultra 에서 이어 간다.

**켜지면: 파일 옮기기 (Ultra 에서, 무료)**

4. 모델 스레드가 주는 복사 명령을 PowerShell 에 붙여 넣는다. v5 의 마지막 체크포인트(`adapter_last.pt`, `optimizer_last.pt`)와 `latent_idm_v1.pt` 를 `G:\내 드라이브\dacon_wm` 아래로 복사하는 명령이다. `open.zip` 은 필요 없다.
5. Google Drive 앱에서 업로드가 끝났는지 확인한다.

**학습**

6. 노트북 열기: https://colab.research.google.com/github/jinw00ch01/Dacon_RobotWorldModel_ActionVideo/blob/main/colab/train_cosmos_ac_v5.ipynb
   (L4 에 맞게 고친 노트북이 `main` 에 있다. 4번의 파일이 Drive 에 없으면 어느 파일인지 알리고 멈춘다.)
7. 런타임 > 런타임 유형 변경 > L4 GPU > 저장, 이어서 런타임 > 모두 실행. Google Drive 접근 허용 창이 뜨면 허용한다.
8. 마지막 셀에 `resumed at step ...` 이 나오는지 본다. `initialised from ...` 이 나오면 처음부터 다시 학습하는 것이므로 런타임을 멈추고 스레드에 알린다.
9. 세션은 12시간쯤에 끊긴다. 다시 모두 실행하면 Drive 에 저장된 마지막 체크포인트부터 이어진다.
10. 학습이 멈춰 있을 때는 런타임 > 런타임 연결 해제 및 삭제.

단위는 스레드에서 말하기 전에는 더 사지 않는다.

Ultra 앞에 있을 때는 셀 실행과 진행 확인을 Claude 에게 맡길 수 있다 (colab-mcp, `docs/OPERATIONS.md`). Ultra 의 Chrome 에서 연 노트북에만 되고, 다른 노트북에서 연 Colab 탭에는 되지 않는다.

**A100 이나 G4 가 켜지면** 스레드에 먼저 알린다. Nano 를 480x640 으로 학습할 수 있는 GPU 라서 맡길 일이 달라지고, 그때는 `C:\Dacon\RobotWorldModel_ActionVideo\open.zip` (9.21GB) 도 `G:\내 드라이브\dacon_wm` 에 복사해야 한다. 이 파일은 공유하지 않는다.

## 2. 학습이 끝난 뒤

진우님이 할 일은 없다. Ultra 에서 학습한 체크포인트는 판정(STATUS 23, 25)과 CSV 생성까지 자동으로 이어진다. Colab 에서 학습한 체크포인트는 Drive 에 저장되고, 모델 스레드가 받아서 판정한다.
판정을 통과하면 검증 스레드가 다시 확인하고, 제출 스레드가 DACON 에 낸다.

## 3. 제출

- 스레드 "DACON에 CSV 직접 제출하기" 가 제출한다 (2026-12-25, 프로젝트 지침). 진우님이 CSV 를 내려받거나 올릴 필요는 없다.
- 점수(Public, Private)도 그 스레드가 제출 페이지에서 읽어 알리고 기록한다. 순서는 `.claude/skills/dacon-submit/SKILL.md` 에 있다.
- 지금까지 최고: 2026-12-25 에 낸 제출 5 + 방식 바꾸기 (Public 0.1886, 20위 / Private 0.2089).

## 4. 주의

- Ultra 가 재부팅되면 GPU 작업은 로그인 때 자동으로 이어지지만, 이 스레드는 Ultra 에서 Claude 앱을 열어야 다시 연결된다. 원격으로는 재부팅하지 않는다.
- Drive 의 `dacon_wm` 폴더는 지우지 않는다 (학습 입력과 v5 체크포인트가 있다).

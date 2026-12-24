# 다른 노트북에서 할 일 (원격 작업 안내)

Ultra(이 PC)는 켜 두고 AC 전원에 연결해 둔다. Claude 는 Ultra 에서 계속 일하고, 진우님은 다른 노트북의 브라우저와 Claude 앱만 쓰면 된다.

## 1. Colab 으로 Cosmos3-Nano 학습 (2026-12-25)

**02:00 KST 현재 보류:** A100 이 켜지지 않아 Nano 의 첫 학습은 Ultra 에서 한다. 진우님이 지금 할 일은 없다. Colab 에서 쓸 GPU 가 나오면 아래 순서를 그 GPU 와 맡길 일에 맞춰 고친다 (`docs/GPU_RENTAL.md` 3절).

v5 는 Ultra 에서 학습 중이라 Colab 에서 돌리지 않는다. Colab 단위는 더 큰 모델인 Cosmos3-Nano 에 쓴다. 비용과 주의할 점은 `docs/GPU_RENTAL.md` 에 있다.

**준비 (무료)**

1. 남은 단위 확인: [Colab](https://colab.research.google.com/) 에서 아무 노트북이나 열고 런타임 > 리소스 보기. Google AI Pro 구독이면 매달 200단위가 들어온다.
2. 학습 영상 올리기 (Ultra 에서): 탐색기에서 `C:\Dacon\RobotWorldModel_ActionVideo\open.zip` (9.21GB)을 `G:\내 드라이브\dacon_wm` 에 복사한다. Google Drive 앱에서 업로드가 끝났는지 확인한다. 이 파일은 공유하지 않는다.

**충전 (유료, 단위가 모자랄 때만)**

3. https://colab.research.google.com/signup 에서 Pay As You Go 100단위를 산다. A100 이 실제로 나오는지 보기 전에는 더 사지 않는다.

**학습**

4. 노트북 열기: https://colab.research.google.com/github/jinw00ch01/Dacon_RobotWorldModel_ActionVideo/blob/main/colab/train_cosmos3_nano.ipynb
   (모델 스레드가 만들고 있다. `main` 에 병합된 뒤에 열린다.)
5. 런타임 > 런타임 유형 변경 > A100 GPU > 저장. A100 을 쓸 수 없다고 나오면 그대로 두고 스레드에 알린다.
6. 런타임 > 모두 실행. Google Drive 접근 허용 창이 뜨면 허용한다.
7. 세션은 12시간쯤에 끊긴다. 다시 모두 실행하면 Drive 에 저장된 마지막 체크포인트부터 이어진다.
8. 학습이 멈춰 있을 때는 런타임 > 런타임 연결 해제 및 삭제. 연결만 해 둬도 단위가 줄어든다.

Ultra 앞에 있을 때는 셀 실행과 진행 확인을 Claude 에게 맡길 수 있다 (colab-mcp, `docs/OPERATIONS.md`). Ultra 의 Chrome 에서 연 노트북에만 되고, 다른 노트북에서 연 Colab 탭에는 되지 않는다.

## 2. 학습이 끝난 뒤

진우님이 할 일은 없다. v5 는 Ultra 가 24k 와 32k 스텝에서 판정(STATUS 23)과 CSV 생성을 자동으로 한다. Cosmos3-Nano 는 체크포인트가 Drive 에 저장되고, 모델 스레드가 받아서 판정한다.
판정을 통과하면 검증 스레드가 다시 확인하고, 제출 스레드가 DACON 에 낸다.

## 3. 제출

- 스레드 "DACON에 CSV 직접 제출하기" 가 제출한다 (2026-12-25, 프로젝트 지침). 진우님이 CSV 를 내려받거나 올릴 필요는 없다.
- 점수(Public, Private)도 그 스레드가 제출 페이지에서 읽어 알리고 기록한다. 순서는 `.claude/skills/dacon-submit/SKILL.md` 에 있다.
- 지금까지 최고: 제출 5 (Public 0.2263 / Private 0.2141).

## 4. 주의

- Ultra 가 재부팅되면 GPU 작업은 로그인 때 자동으로 이어지지만, 이 스레드는 Ultra 에서 Claude 앱을 열어야 다시 연결된다. 원격으로는 재부팅하지 않는다.
- Drive 의 `dacon_wm` 폴더는 지우지 않는다 (학습 입력과 v5 체크포인트가 있다).

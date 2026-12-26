# 후보 R0n 을 처음부터 다시 만드는 방법

수상 심사 때 낼 재현 문서의 밑그림이다. 지금의 첫 후보 R0n (`docs/STATUS.md` 48번 어, 터)을 기준으로 적었고, 다른 후보가 최고가 되면 그 단계를 더하거나 바꾼다.

R0n 은 이렇게 만든다. 첫 그림과 명령에서 카메라를 찾고, 첫 그림의 팔을 명령대로 옮긴 "거친 영상" 을 만든다. 학습 데이터로 이어 배운 Cosmos3-Nano 가 그 영상에 잡음을 섞은 자리(수준 0.9)에서부터 다시 그린다. 마지막으로 움직이지 않는 배경을 첫 그림의 것으로 되돌린다.

아래의 `C:/Dacon/WM_Shared` 는 산출물을 두는 폴더이고 `open/` 은 대회 데이터다. 모든 명령은 저장소의 맨 위 폴더에서 돌린다. R0n 의 영상과 CSV 는 커밋 `ce12857` 의 코드로 만들었다.

## 1. 준비

- 기기: RTX 5060 Laptop 8GB, RAM 32GB, Windows 11, Python 3.12. 대회 기준(RTX PRO 6000 96GB)보다 작은 기기다.
- 환경: `scripts/setup_env.ps1 -Role ultra5060 -Kit`. 실제 버전은 `requirements/lock-ultra5060.txt` 와 `requirements/lock-kit.txt` 에 있다. 결과를 바꿀 수 있는 것은 torch 2.8.0+cu128, torchvision 0.23.0, timm 1.0.30, diffusers 0.40.0, opencv-python 5.0.0.93, numpy 2.5.2 다.
- 데이터: 제공된 `open/data/train` 만 배운다. 학습 로봇은 116대이고, 홀드아웃 로봇 12대(`configs/splits/`)는 우리 채점에만 쓴다. `arm/holdout` 도 점을 찾는 신경망의 오차를 적는 데만 쓰고 배우지 않는다. `open/data/eval` 은 추론의 입력으로만 읽는다.

| 공개 가중치 | 어디에 쓰나 | 라이선스 |
|---|---|---|
| `nvidia/Cosmos3-Nano` (커밋 `2cb71cf6eccc2a8146b1fe1de958835cdb6266d1`) | 영상을 그리는 모델과 그 VAE | OpenMDW 1.1 |
| `timm/convnext_tiny.fb_in22k_ft_in1k` | 첫 그림에서 팔의 점을 찾는 신경망의 시작 | Apache 2.0 |
| torchvision ResNet-18 (`IMAGENET1K_V1`) | 후보 P1 의 손실에만 (STATUS 48 커). R0n 에는 쓰지 않는다. 신경망 J1 도 여기서 시작했다. 팔을 고르는 데에는 쓰지 않기로 했고 (48 퍼), 두 팔을 함께 움직일지 정하는 데 쓸지는 시험 중이다 (48 노) | torchvision 저장소는 BSD 3-Clause. 같은 가중치라고 적힌 `timm/resnet18.tv_in1k` 도 BSD 3-Clause 다 (48 노) |

제출킷과 그 안의 신경망(DINOv2-S/14, R3D-18, `action_extractor.ckpt`)은 배우거나 그리거나 고르는 데 쓰지 않는다. 4단계의 CSV 를 만들 때 `.venv-kit` 에서만 돌린다.

## 2. 학습

| 단계 | 명령 | 산출물 | 걸린 시간 |
|---|---|---|---|
| 팔이 서로 다른 자리에 있는 프레임 모으기 | `python -m wmgen.arm.frames --out C:/Dacon/WM_Shared/arm/episodes --part 0/2` (와 `1/2`) | `arm/episodes` (2.5GB) | CPU 31분 |
| 홀드아웃 로봇의 같은 프레임 (오차를 적는 데만) | `python -m wmgen.arm.frames --holdout --out C:/Dacon/WM_Shared/arm/holdout` | `arm/holdout`. 없으면 `wmgen.arm.learn` 이 멈춘다 | CPU 몇 분 |
| 학습 로봇의 카메라 맞추기 | `python -m wmgen.arm.fit cameras --out C:/Dacon/WM_Shared/arm/fits --part 0/2` (와 `1/2`), 이어서 `python -m wmgen.arm.fit table --fits C:/Dacon/WM_Shared/arm/fits --frames C:/Dacon/WM_Shared/arm/episodes C:/Dacon/WM_Shared/arm/holdout` | `configs/arm_fits.json` (저장소에 있음) | CPU, 로봇마다 약 1분 |
| 점을 찾는 신경망, 첫 번째 | `python -m wmgen.arm.learn --frames C:/Dacon/WM_Shared/arm/episodes C:/Dacon/WM_Shared/arm/holdout --out C:/Dacon/WM_Shared/arm/finder/finder.pt` (8,000걸음, 시드 0, 커밋 `f6d4d48`) | `arm/finder/finder.pt` | GPU 55분 |
| 점을 찾는 신경망, 두 번째 | `python -m wmgen.arm.learn --frames C:/Dacon/WM_Shared/arm/episodes C:/Dacon/WM_Shared/arm/holdout --start C:/Dacon/WM_Shared/arm/finder/finder.pt --out C:/Dacon/WM_Shared/arm/finder2/finder.pt --steps 4000 --lr 1e-4` (커밋 `4b2c098`) | `arm/finder2/finder.pt`, sha256 `f11acf7f95b5cbcddabd2c22b29b522034d73a06eea1ded7f8f97046bcdef413` | GPU 25분 |
| 영상 모델 (N1, 16,000클립) | 아래 (커밋 `45934e5`) | `adapter_0016000.pt`, sha256 `8d68e1fef23549ddb0104d1ffdb44bfaa7eea5767f3b7155edbd359346eb913f` | GPU 약 4.7시간 (클립마다 1.05초) |

영상 모델의 명령 (`wmgen.c3.n1 --decided` 가 부르는 것과 같다):

```
python -m wmgen.c3.train --size 256 320 --batch 4 --accum 2 --workers 1 --seed 0 --lr 1e-4 --small-lr 5e-5 --action-lr 3e-4 --ema 0.999 --warmup 50 --action-input pose:bridge_orig_lerobot:scaled:-90 --view ego_view --fix-mirrored --fix-wrist --skip-frozen --samples 16000 --out C:/Dacon/WM_Shared/c3/runs/n1w
```

LoRA (순위 64)와 명령을 받는 층만 배우고, 추론에는 평균 가중치(EMA 0.999)를 쓴다. 클립의 순서는 시드 0 으로 정해지고 `plan.npz` (sha256 `eb66274bad760a18edd1ede47c911517044bf58ba92357ab683288ec04772ae9`) 에 남는다.

GPU 시간을 모두 더하면 이 노트북에서 약 6시간이다. 학습의 한도는 RTX PRO 6000 한 장으로 4일이다.

사람이 눈으로 보고 정한 것은 하나다. 맞춘 카메라를 학습 영상 위에 그려 보고 틀린 27대를 `configs/arm_fits_rejected.txt` 에 적었다. 학습 데이터의 잘못을 바로잡는 표(`configs/wrist_zero.json`, `configs/frozen_videos.json`, `wmgen/mirrored.py`)는 학습 데이터만 보고 만들었다 (STATUS 41).

## 3. 추론

```
python -m wmgen.arm.gen --adapter C:/Dacon/WM_Shared/arm/finder2/finder.pt --eval-root open/data/eval --out C:/Dacon/WM_Shared/submissions/arm_r0_n1/raw/videos --abs-mode keep --repaint 0.9 --painter n1
python -m wmgen.apply_anchor --pred C:/Dacon/WM_Shared/submissions/arm_r0_n1/raw/videos --eval-root open/data/eval --out C:/Dacon/WM_Shared/submissions/arm_r0_n1/anchor_t20/videos --threshold 20
```

- 216클립에 거친 영상이 약 3분, 다시 그리기가 약 26분이다 (클립마다 7.5초, 30걸음, guidance 0, 시드 0). 추론의 한도는 1시간이다.
- 카메라를 믿을 수 없는 클립은 `submissions/sub5_newer` 의 영상을 쓰도록 되어 있다. 평가 216클립에는 그런 클립이 없었다. 그래서 `sub5_newer` 를 만든 모델(Cosmos-Predict2.5-2B)은 R0n 의 결과에 들어가지 않는다. 그 폴더가 없으면 `--fallback none` 을 준다.
- 명령을 세는 방식이 새 LeRobot 인 클립은 `wmgen/conventions.py` 가 그 클립의 명령만 보고 알아내 바꾼다. 평가 입력에서 처음 알게 된 일이라 추론에만 있고 학습에는 들어가지 않는다 (STATUS 38, 40).

## 4. 제출 CSV

```
python -m wmgen.make_kit_csv --videos C:/Dacon/WM_Shared/submissions/arm_r0_n1/anchor_t20/videos --out C:/Dacon/WM_Shared/submissions/arm_r0_n1/submission_arm_r0_n1_abs-mode_keep_repaint_0.9_painter_n1_anchor_t20.csv
```

`.venv-kit` 의 `open/submission_kit/make_submission_csv.py` 를 그대로 부른다. 제출킷의 코드와 체크포인트는 고치지 않았다.

## 5. 후보 R1 은 무엇이 다른가

R1 (STATUS 48 바, 고)은 거친 영상을 다시 그리는 대신 입력으로 받는 모델이다. 1번과 2번을 그대로 마친 뒤 N1 의 상태에서 이어 배운다.

| 단계 | 산출물 | 걸린 시간 |
|---|---|---|
| 이어 배우기 (커밋 `f2095b9`) | `c3/runs/r1/adapter_0064000.pt`, sha256 `d6f10fb4a18abc645a556bea5f9efada298208094ab931355f107c56a54514ee` | GPU 17.8시간 |
| 평가 영상 (커밋 `7674570`) | `submissions/c3_r1` | GPU 65분 (클립마다 17.9초) |

학습하는 클립의 카메라는 저장소의 `configs/arm_cameras.npz` 에 있다. 점을 찾는 첫 번째 신경망으로 `wmgen.arm.label` 이 만든 표다 (STATUS 48 하). 배우기 전에 `arm/finder2/finder.pt` 와 `runs/n1w/plan.npz` 를 `runs/r1` 에 복사해 둔다.

```
python -m wmgen.c3.train --size 256 320 --batch 4 --accum 2 --workers 2 --seed 0 --lr 1e-4 --small-lr 5e-5 --action-lr 3e-4 --ema 0.999 --warmup 50 --action-input pose:bridge_orig_lerobot:scaled:-90 --view ego_view --fix-mirrored --fix-wrist --skip-frozen --rough --rough-dropout 0.1 --rough-only 0.5 --rough-lr 1e-4 --rough-start 0.1 --init-adapter C:/Dacon/WM_Shared/c3/runs/n1w/adapter_0016000.pt --first-sample 16000 --samples 64000 --final-clips 16000 --save-latents C:/Dacon/WM_Shared/c3/latents_256x320 --read-latents C:/Dacon/WM_Shared/c3/latents_256x320 --out C:/Dacon/WM_Shared/c3/runs/r1
python -m wmgen.c3.gen --adapter C:/Dacon/WM_Shared/c3/runs/r1/adapter_0064000.pt --eval-root open/data/eval --out C:/Dacon/WM_Shared/submissions/c3_r1/raw/videos --guidance 2 --steps 30 --seed 0 --abs-mode auto --rough-only
python -m wmgen.apply_anchor --pred C:/Dacon/WM_Shared/submissions/c3_r1/raw/videos --eval-root open/data/eval --out C:/Dacon/WM_Shared/submissions/c3_r1/anchor_t20/videos --threshold 20
python -m wmgen.make_kit_csv --videos C:/Dacon/WM_Shared/submissions/c3_r1/anchor_t20/videos --out C:/Dacon/WM_Shared/submissions/c3_r1/submission_c3_r1_guidance_2_steps_30_seed_0_abs-mode_auto_rough-only_anchor_t20.csv
```

GPU 시간을 1번과 2번의 것까지 모두 더하면 이 노트북에서 약 24시간이다. 65분은 8GB 에 들어가지 않는 가중치를 RAM 에서 흘려 넣으며 잰 시간이다. 추론의 한도 1시간은 RTX PRO 6000 기준이고, 그 기기에서는 재 보지 않았다. 학습은 첫 확인 때 한 번 멈췄다가 이어서 했다.

## 6. 똑같이 나오지 않을 수 있는 곳

- 첫 그림에서 팔의 화소를 고르는 일은 OpenCV 의 GrabCut 이 한다. OpenCV 의 버전이 다르거나 명령의 마지막 자리만 달라도 고른 화소가 조금 달라지는 클립이 있다. 같은 영상을 다시 만들려면 opencv-python 5.0.0.93 을 쓰고, 추론이 남긴 `raw/cameras.json` 을 `--cameras` 로 준다.
- GPU 의 종류나 드라이버가 다르면 셈의 끝자리가 달라 영상이 조금 다를 수 있다.
- N1 의 학습은 세 번 멈췄다가 이어서 했다. 순서표, 옵티마이저, 평균 가중치를 그대로 되살리고 잡음은 클립의 순서로만 정해지지만, 한 번에 배운 가중치와 끝자리까지 같은지는 재 보지 않았다.

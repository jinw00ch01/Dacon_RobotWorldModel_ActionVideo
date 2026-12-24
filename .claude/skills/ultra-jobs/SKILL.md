---
name: ultra-jobs
description: Galaxy Book6 Ultra(RTX 5060 8GB)에서 GPU 작업이나 10분 넘는 작업을 작업 실행기(python -m wm_ops)로 띄우고, 확인하고, 이어서 돌리는 절차. 학습, 잠재 캐시, 영상 생성, 채점, 판정 작업을 시작하기 전, "GPU 뭐 돌고 있어?"나 "학습 어디까지 됐어?"에 답할 때, 작업이 lost 나 failed 로 끝났을 때, 재부팅 뒤 이어서 돌릴 때, GPU 를 멈추거나 비울 때 반드시 쓴다.
---

# Ultra 작업 실행기

세션 안에서 직접 띄운 명령은 앱이 닫히거나 세션이 멈추면 같이 죽는다. 세션은 턴이 끝나고 몇 분 만에 멈추기도 한다. 작업 실행기는 Claude 와 따로 도는 Windows 작업(`WM-Jobs-ultra5060`)이라 작업이 끝까지 간다. GPU 는 한 번에 한 작업만 쓰므로, 줄을 세우는 이 길로만 띄운다.

Ultra 에서 도는 세션만 쓸 수 있다. 클라우드 스레드는 명령 전체와 예상 시간을 적어, 모델 스레드에 전해 달라고 코디네이터에게 부탁한다.

아래에서 `$py` 는 `C:\Dacon\RobotWorldModel_ActionVideo\.venv-ultra5060\Scripts\python.exe` 다. 복제본에는 venv 가 없어서 늘 절대 경로로 쓴다.

## 1. 띄우기 전에

1. `& $py -m wm_ops status`
   - `runner_heartbeat_utc` 가 1분 안쪽이어야 실행기가 살아 있는 것이다 (UTC).
   - `stop_requested` 가 `false` 여야 새 작업이 뜬다.
   - `running` 이나 `queued` 인 작업이 같은 출력 폴더를 쓰지 않는지 본다.
2. `docs/STATUS.md` 의 마지막 항목들을 읽는다. JINWOO 가 GPU 를 멈추라고 했고 그 뒤에 풀지 않았으면 띄우지 않는다.
3. 자기 복제본(`work\agents\<이름>`)에 코드를 커밋한다. 커밋하지 않은 변경이 있으면 GPU 작업은 거절된다. 푸시나 병합은 기다리지 않아도 된다.
4. 제출 후보를 만들거나 판정하는 작업이면 사전 등록이 먼저 커밋돼 있어야 한다 (`candidate-gate` 스킬).

작업은 요청한 폴더의 파일을 그대로 읽고, 커밋 번호는 기록만 한다. 그래서 작업이 대기하거나 도는 동안 그 복제본에서 브랜치를 바꾸거나 작업이 쓰는 코드를 고치지 않는다. 단계마다 새 프로세스를 띄우는 작업(`v5_run` 같은)은 바뀐 코드를 읽는다.

## 2. 띄우기

```powershell
$py = "C:\Dacon\RobotWorldModel_ActionVideo\.venv-ultra5060\Scripts\python.exe"
cd C:\Dacon\RobotWorldModel_ActionVideo\work\agents\lead
& $py -m wm_ops job start --kind gpu --timeout 14400 --name <이름> -- $py -m wmgen.when_on_ac -- $py -m <모듈> <인자>
```

- `--kind`: GPU 를 쓰면 `gpu`, 아니면 `cpu`. GPU 작업은 하나씩 차례로 돌고, CPU 작업은 기다리지 않는다.
- `--timeout`: **초** 단위다. 넘으면 작업이 통째로 죽는다. AC 전원을 기다린 시간과 일시정지된 시간도 들어가므로 예상 시간의 1.5배쯤으로 잡는다.
- `wmgen.when_on_ac`: AC 전원일 때만 돌린다. 배터리로 2분 넘게 있으면 명령을 멈췄다가 처음부터 다시 띄우므로, 이어서 돌 수 있거나 짧은 명령에 쓴다.
- 이어서 도는 명령: `latent_cache` (데이터셋 단위), `train_cosmos_ac` (`--out` 폴더의 `adapter_last.pt`), `gen_cosmos_ac` (이미 있는 mp4 는 건너뜀), `v5_run` (끝난 단계는 건너뜀).
- RAM 은 프로세스 전체가 24GiB 를 넘으면 죽는다.
- `--allow-dirty` 는 몇 분짜리 시험에만 쓴다. 결과를 어느 코드가 냈는지 남지 않는다.

걸리는 시간 (RTX 5060 실측):

| 작업 | 시간 |
|---|---|
| 생성, guidance 3, 30스텝 | 클립당 약 25초, eval 216개 약 93분 |
| 생성, guidance 0 | 클립당 약 13초 |
| v4 판정 (홀드아웃 192창 + 띠 세트 64창) | 약 1.9시간 |
| v5 학습 (배치 2, 보조 손실 포함) | 샘플당 1.46초, 12.8만 샘플 약 52시간 |
| 잠재 캐시 | 초당 약 2.2클립 |

## 3. 확인하기

1. 띄운 뒤 몇 분 안에 로그를 한 번 본다. 경로 오류와 메모리 부족은 대개 여기서 드러난다.
   - 상태: `& $py -m wm_ops job show <id>` (`job list` 는 최근 30개)
   - 로그: 작업을 요청한 폴더의 `runs\<시각>_<이름>_<6자>\stdout.log`, `stderr.log`
2. 작업 번호, 커밋, 예상 종료 시각(KST)을 `docs/STATUS.md` 에 적는다.
3. 끝날 때까지 세션에서 기다리지 않는다. 예상 종료 시각 뒤에 다시 확인하도록 예약하거나, 다음 메시지 때 본다.
4. `succeeded` 여도 산출물을 직접 세어 본 뒤에 끝났다고 말한다 (mp4 개수, `verdict.json`, 체크포인트 스텝).

## 4. 잘못됐을 때

| 상태 | 뜻 | 할 일 |
|---|---|---|
| `queued` 에서 안 넘어감 | 앞 GPU 작업이 돌고 있거나, STOP 이 걸렸거나, 실행기가 꺼짐 | `status` 로 셋 중 무엇인지 본다 |
| `failed` | 명령이 오류로 끝났거나 시간, RAM 한도를 넘음 | `job show` 의 `run_dir` 에서 `process.json` 의 `failure` 와 `stderr.log` 를 본다 |
| `lost` | 재부팅이나 강제 종료로 죽음. 자동으로 다시 뜨지 않는다 | 이어서 도는 명령이면 같은 명령을 새 작업으로 띄운다 |

- 실행기가 꺼졌으면 `Start-ScheduledTask -TaskName WM-Jobs-ultra5060`. Windows 에 로그인할 때도 저절로 켜진다.
- 실행기 기록: `C:\Dacon\WM_Runtime\ultra5060\ops\runner.log`. 시작도 못 한 작업은 같은 폴더의 `jobs\<id>\wrapper.log`.
- 런타임 상태를 `%LOCALAPPDATA%` 아래로 옮기지 않는다. 앱 샌드박스가 쓰기를 가로채 실행기가 못 본다.

## 5. 멈추기

- 작업 하나: `& $py -m wm_ops job cancel <id>`. 자기가 띄운 작업만 취소한다. 다른 스레드의 작업은 JINWOO 나 그 스레드가 말할 때만 취소한다. 긴 작업은 체크포인트가 저장된 직후에 취소하면 덜 잃는다.
- 실행기 끄기: `& $py -m wm_ops stop`. 도는 작업은 계속 돈다. 이미 대기 중인 GPU 작업은 앞 작업이 끝나면 STOP 과 상관없이 이어서 뜨므로, GPU 를 비우려면 대기 작업도 `job cancel` 한다.
- 다시 켜기: `& $py -m wm_ops resume` 다음에 위의 `Start-ScheduledTask`.
- 멈춘 이유와 다시 시작할 명령 전체를 `docs/STATUS.md` 에 적는다. 다음 세션은 그 줄만 보고 이어받는다.

## 새 작업 코드를 쓸 때

작업 안에서 다른 콘솔 프로그램을 띄우면 `subprocess` 에 `creationflags=0x08000000` 을 준다. 빠뜨리면 JINWOO 화면에 창이 뜬다.

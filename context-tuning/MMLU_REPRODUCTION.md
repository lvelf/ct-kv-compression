# MMLU Context Tuning 재현

## 논문과 이번 실행의 설정

| 항목 | 근거 및 실행 설정 |
|---|---|
| 모델, shot 수, 평가 | 논문 §5.1–5.2는 Llama 3.2-3B, 16-shot, 최소 후보 loss를 명시합니다. 공개 base 모델 `meta-llama/Llama-3.2-3B`와 고정 Hub revision을 사용합니다. 논문의 정확한 checkpoint SHA는 확인되지 않았습니다. |
| Full CT-KV | 논문 §4.3, §5.3, Appendix C와 Table 6에 따라 가중치를 동결하고 full K/V, LOO, dropout 0.10, Adam 3e-3, 20 updates, 8×2, cosine, warm-up 0, BF16을 사용합니다. 16개 demo의 전체 answer token 수로 두 microbatch의 loss 합을 정규화합니다. |
| Gradient checkpointing | Appendix C의 batch 4 방법에 이어 checkpointing이 언급되고 Full CT-KV는 다음 문장의 batch 8 그룹에 해당합니다. 이 해석과 BBH 캐시 경로에 맞춰 비활성화합니다. 논문에 Full CT-KV만을 위한 별도 checkpointing 표는 없습니다. |
| Gradient clipping | 논문에서 설정을 확인하지 못했습니다. BBH `bbh_eval/ctkv.py:302`와 MetaICL `train.py:589`를 따라 global norm 1.0을 사용합니다. JSON에서 `null`로 끌 수 있습니다. |
| 데이터 | `cais/mmlu` 과목별 dev와 validation을 합쳐 demo pool로 사용하고 test split 전체를 평가합니다. 30개 과목과 seed 0/1/2는 이번 실험의 선택입니다. |
| 프롬프트·채점 | Figure 3/11을 참고해 질문, 네 선택지, 답안 구분자를 넣습니다. 점수는 선택지 텍스트의 평균 answer-token NLL입니다. prompt와 answer 경계에서 tokenizer merge가 생기면 별도로 토큰화해 네 후보의 prompt 토큰을 동일하게 유지합니다. BOS를 한 번 사용하고 dropout은 demo 위치에 적용합니다. 동점은 원래 후보 순서로 결정합니다. |
| 재현 검증 | 직접 연결된 토큰열과 cached ICL을 BF16 NLL의 절대 허용 오차 0.05와 상대 허용 오차 0.01로 비교합니다. 범위를 초과하면 실패하고 오차 범위 내 1위 교체는 문항 ID와 함께 기록합니다. |

문항 텍스트를 Unicode NFKC, case-fold, 공백 정규화한 후 dev/validation 내부 중복과 test 질문과 겹치는 pool 행을 제외합니다. test 원본 순서를 유지합니다. 이 검사는 편집된 근접 중복이나 모델 사전학습 데이터 오염까지 확인하지는 못합니다. demo pool에 정확히 16개만 남는 과목에서는 seed별로 순서만 달라집니다.

## 확정한 과목과 manifest

데이터 revision은 `c30699e8356da336a370243923dbaf21066bb9fe`로 고정합니다. CLI에서는 이 pin과 다른 revision을 거부합니다. 모델 revision은 접근 권한을 받은 뒤 Hub에서 확인해 pilot과 전체 실행에서 같은 SHA를 사용합니다.

현재 30과목은 정제된 pool 20개 이상이며 seed 0, 1, 2의 문항 구성이 모두 다릅니다. 원본 MMLU 도메인 분류로 STEM 8, Humanities 8, Social Sciences 7, Other 7을 선정했습니다. 각 도메인의 적격 하위 분야에서 pool이 가장 큰 과목을 먼저 하나씩 선택하고, 남은 자리를 pool 크기순으로 채웠습니다. 동률은 과목 ID 순입니다. 모델 점수는 선정에 사용하지 않았습니다. 30과목의 test 합계는 10,724문항입니다.

`results/mmlu_reproduction/manifests/`에 공개 Dataset Viewer 데이터 행으로 생성한 manifest 90개와 과목별 평가 목록 30개가 있습니다. 원본 행 순서, 비복원 16-shot, 서로 다른 seed별 집합, demo/test 정규화 질문 비중복, seed 간 eval ID 및 해시 일치를 확인했습니다. 원격의 고정 revision을 datasets 라이브러리로 로딩했을 때의 일치는 아래 manifest-only 명령으로 확인할 수 있습니다. 기존 manifest와 값이 다르면 실행기는 해당 경로를 덮어쓰지 않고 실패합니다.

각 작업의 네 BF16 baseline은 동일한 prompt formatter와 FP32 후보 NLL 집계를 공유합니다. Zero-shot은 BOS와 query를, Direct ICL은 demo와 query를 이어 붙인 토큰을, Cached ICL은 demo prefill 후 초기 KV를, Full CT-KV는 그 초기 KV를 20회 업데이트한 결과를 사용합니다. 각 후보의 answer token만 loss에 포함합니다. gold index는 정확도 집계와 demo 정답 인코딩에 사용합니다. Full CT-KV는 base model을 eval 및 frozen 상태로 두고 모든 레이어의 K/V를 최적화합니다. LOO는 현재 demo의 KV 구간 전체를 가립니다. dropout은 남은 demo 위치에 적용하며 BOS는 유지합니다. 두 microbatch의 answer-token loss를 16개 demo의 전체 answer-token 수로 나눠 누적한 뒤 Adam을 한 번 호출합니다. causal prefill에서 후속 demo의 KV에 앞선 demo 정보가 반영될 수 있으며 LOO는 직접 위치 접근을 막습니다.

## Vast.ai A100

단일 A100을 전용으로 사용하는 Linux x86_64 인스턴스를 선택합니다. 가능하면 80 GB 모델을 사용하고 실제 GPU 용량을 기록합니다. Python 3.10 환경과 CUDA 12.1 런타임을 지원하는 NVIDIA 호스트 드라이버를 준비합니다. PyTorch 2.4.0 cu121은 기존 저장소의 Torch 버전과 CUDA 배포 가이드를 따른 조합입니다. 아래 설치는 Vast.ai에서 수행합니다. [PyTorch CUDA wheel 설치](https://docs.pytorch.org/get-started/previous-versions/)

```bash
python3.10 -m venv ~/.venvs/ctkv-mmlu
source ~/.venvs/ctkv-mmlu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.4.0
python -m pip install transformers==4.47.1 datasets==3.2.0 huggingface_hub==0.34.4
python -m pip check
nvidia-smi
CUDA_VISIBLE_DEVICES=0 python - <<'PYCODE'
import torch
assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
gpu = torch.cuda.get_device_properties(0)
assert "A100" in gpu.name, gpu.name
x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
assert (x @ x).sum().item() == 4096
print(torch.__version__, torch.version.cuda, gpu.name, gpu.total_memory)
PYCODE
```

Hugging Face에서 [모델 사용 권한](https://huggingface.co/meta-llama/Llama-3.2-3B)을 요청하고 승인된 계정의 읽기 토큰으로 로그인합니다. 아래 명령은 모델 가중치 다운로드 없이 설정 파일 접근과 revision을 확인합니다. [Gated model 인증](https://huggingface.co/docs/hub/models-gated)

```bash
hf auth login
hf auth whoami
MODEL_SHA=$(python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("meta-llama/Llama-3.2-3B").sha)')
export MODEL_SHA
python -c 'import os; from huggingface_hub import hf_hub_download; print(hf_hub_download("meta-llama/Llama-3.2-3B", "config.json", revision=os.environ["MODEL_SHA"]))'
```

저장소 루트에서 가벼운 테스트와 공개 데이터 preflight를 실행합니다.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=context-tuning:context-tuning/tests \
  python -B -m unittest -v test_mmlu_reproduction.TinyLlamaTests
python context-tuning/run_mmlu.py --all-tasks --all-seeds --manifest-only \
  --output-dir results/mmlu_reproduction/manifests
```

## FP32 correctness와 BF16 보고

FP32 correctness는 별도 프로세스에서 Math SDPA 및 TF32 off로 수행합니다. 단일 과목·seed는 전체 평가 문항을 확인합니다. 여러 작업을 묶으면 seed마다 prefix 길이 최소·중앙·최대 과목을 고르고, 각 과목의 원래 배치 중 가장 짧은 배치, 가장 긴 배치, padding 토큰 수가 가장 많은 배치를 확인합니다. 동일 배치는 한 번만 확인합니다. 30×3 범위는 최대 27개 FP32 배치입니다. 질문 배치 4에서는 최대 108문항, 배치 1에서는 최대 27문항입니다. 계획을 만들기 위해 전 범위의 데이터와 tokenizer를 사용하지만 FP32 forward는 이 배치들에만 수행합니다.

FP32 후보 기준은 `abs(cached-direct) <= atol + rtol * abs(direct)`입니다. 후보 한계 초과 또는 한계 합으로 설명할 수 없는 1위 역전은 실패합니다. FP32 기준이 pilot 결과에 맞춰지는 일을 방지하기 위해 코드에 기본 숫자를 넣지 않았습니다. 독립 입력에서 아래 calibration을 수행하고 오차·순위와 근거를 검토한 후 실제 검증을 실행하기 전에 수치 `atol`, `rtol`, 설명 `basis`가 든 JSON을 별도로 고정합니다. calibration artifact는 baseline gate에 사용할 수 없습니다. 예시 calibration 입력은 pilot과 다른 `high_school_statistics/1`이며, 이 입력 하나만으로 전체 범위 정확성을 보장할 수 없습니다.

```bash
root=results/mmlu_reproduction/pilot_v2
CUDA_VISIBLE_DEVICES=0 python context-tuning/run_mmlu.py \
  --task high_school_statistics --seed 1 --model-revision "${MODEL_SHA:?}" \
  --output-dir "${root}_calibration" --validate-fp32 --calibration-only --fp32-batch-size 1 \
  --correctness-artifact "${root}_calibration/fp32-calibration.json"

policy=/absolute/path/to/preregistered-fp32-policy.json
artifact="$root/fp32-correctness.json"
CUDA_VISIBLE_DEVICES=0 python context-tuning/run_mmlu.py \
  --task electrical_engineering --seed 0 --model-revision "${MODEL_SHA:?}" \
  --output-dir "$root" --validate-fp32 --fp32-batch-size 1 \
  --fp32-calibration-artifact "${root}_calibration/fp32-calibration.json" \
  --fp32-policy "$policy" --correctness-artifact "$artifact"

CUDA_VISIBLE_DEVICES=0 python context-tuning/run_mmlu.py \
  --task electrical_engineering --seed 0 --model-revision "${MODEL_SHA:?}" \
  --output-dir "$root" --fp32-batch-size 1 \
  --fp32-calibration-artifact "${root}_calibration/fp32-calibration.json" \
  --fp32-policy "$policy" --correctness-artifact "$artifact" --profile
```

`--fp32-batch-size 1`은 FP32에서 질문 하나의 후보 네 개를 묶습니다. BF16 평가 배치 4와 CT-KV microbatch 8×2는 동일합니다. Production에서 이 옵션은 FP32 artifact의 범위를 재검증할 때만 쓰입니다. Calibration 보고서와 correctness 보고서의 FP32 배치 크기가 같아야 하며, 이전 형식의 보고서는 새 경로에서 재생성해야 합니다. OOM이 발생하면 실패 단계·배치와 완료 배치 수가 기록되고 실패 보고서는 사용할 수 없습니다.

질문 배치 1에서도 같은 문항의 후보 길이가 다르면 padding이 남고, prefix 길이 및 개별 후보의 길이는 줄지 않습니다. 여러 질문을 묶어 생기는 padding과 더 긴 후보가 옆 질문에 주는 padding은 검증 범위에서 빠집니다. 이 경로는 짧고 긴 질문을 섞되 모델 메모리에 들어오는 사전 지정 소형 입력을 배치 2 또는 4로 구성하여, valid token의 Direct/Cached NLL과 배치 1 대 묶음 배치의 NLL을 별도 비교할 수 있습니다. 해당 결과는 배치 1 gate의 검증 범위와 분리해 기록합니다.

전체 실행은 같은 정책과 모델 SHA로 `--all-tasks --all-seeds`를 사용하고 별도 출력 디렉터리와 별도 FP32 artifact를 만듭니다. 검증 artifact는 정확한 요청 범위, 모든 요청 작업의 manifest 해시, 선택된 배치·토큰 해시, 적용한 기준, 환경과 코드 해시에 묶입니다. pilot artifact를 90작업에 재사용할 수 없습니다.

BF16 production은 기존 Auto SDPA와 네 baseline을 사용합니다. 기존 BF16 tolerance는 보고 기준이며 FP32 실패·manifest 불일치·비유한 점수에서는 진행을 중단합니다. BF16 parity는 adaptation 전에 `bf16_parity.json`에 남깁니다. pilot에서는 145문항과 각 네 후보 NLL, 20 updates·40 backward, 네 accuracy, 두 paired 비교, 시간과 peak를 확인합니다. 주 비교는 Cached ICL 대비 Full CT-KV이며 Direct ICL 대비 개선도 따로 보고합니다.

기존 manifest 형식은 유지했습니다. 이전 3-baseline `run.json`과 결과는 v2 실행에서 재사용하지 않으므로 새 출력 디렉터리를 사용합니다. v2 resume는 같은 설정·manifest·artifact와 완전한 baseline 및 parity 결과에서만 동작합니다. 변경된 키는 `icl`에서 `direct_icl`과 `cached_icl`로, `icl_parity`에서 `bf16_parity`로 바뀌었습니다.

## 결과와 비용 계측

- `dataset.json`과 `run.json`은 revision, 환경, 설정 및 코드 해시를 기록합니다.
- `<task>/evaluation.json`은 seed가 공유하는 test ID와 해시입니다. `<task>/<seed>/manifest.json`은 순서가 있는 demo ID, eval ID 및 제외 내역입니다.
- `<task>/<seed>/result.json`은 방법별 accuracy, 문항별 ID·예측·정답·네 후보 NLL, ICL parity, prefill·학습·평가 시간과 peak를 기록합니다. `--profile`이면 단계별 계측도 저장합니다.

| 지표 | 현재 지원 | 측정 범위 또는 구현 방법 |
|---|---|---|
| Accuracy | 직접 | 네 후보 중 최소 NLL의 index와 gold index 비교 |
| KV cache construction | 직접 | teardown이나 모델 로드를 제외한 cache prefill 구간의 동기화된 wall time |
| Forward / backward / optimizer | 직접, `--profile` | forward는 배치 tensor 준비 일부와 loss를 포함합니다. optimizer에는 clipping, scheduler, zero-grad가 포함됩니다. 순수 GPU kernel 시간으로 해석하지 않습니다. |
| Total adaptation | 직접 | 일반 학습 loop wall time과 prefill + loop를 따로 기록합니다. parity, evaluation, 최종 유한성 검사 구간은 제외합니다. |
| Evaluation | 직접 | baseline별 scoring loop, 배치 준비 및 CPU로 점수 복사 포함 |
| Model weights / KV | 텐서 크기 추정 가능 | 현재 JSON에는 없음. parameter·buffer와 각 layer KV의 `numel() * element_size()`를 집계하고 공유 storage를 중복 제거합니다. 할당기 overhead는 별개입니다. |
| Gradient / optimizer state | 상태 샘플링 필요 | 현재 JSON에는 없음. 첫 full update의 clipping 전 gradient와 step 직후 Adam state를 샘플링해야 합니다. BF16이라는 이유만으로 state dtype을 가정하지 않고 실제 tensor dtype을 기록합니다. |
| Activation | 분리 계측 없음 | BBH의 saved-tensors hook을 진단 전용으로 적용해 autograd가 보관하는 storage를 집계할 수 있습니다. 임시 workspace까지 분리하려면 메모리 타임라인 또는 profiler가 필요합니다. |
| Peak GPU allocated / reserved | 직접 | CUDA allocator의 프로세스 내 최대값을 바이트 단위로 기록합니다. 단계별 별도 reset, 상위 peak는 prefill과 학습 loop의 최대값, eval peak는 방법별 별도 기록입니다. |

일반 adaptation은 구간 양끝에서 CUDA 동기화합니다. 상세 프로파일은 새 prefill과 동일 seed로 같은 학습을 한 번 더 실행하고 단계마다 동기화합니다. 두 wall time의 차이는 동기화 비용 외에 워밍 및 할당기 상태 차이의 영향도 받으므로 순수 overhead로 해석하지 않습니다. 평가와 학습 순서에 따른 워밍 효과가 있을 수 있고, 현재 전용 warm-up 반복은 없습니다. optimizer의 warm-up 0은 학습률 설정입니다. `empty_cache()`는 유휴 블록을 반환하며 활성 모델·캐시 메모리는 peak에 계속 포함됩니다. 논문 Appendix F의 batch 1, 1 epoch 메모리 수치와 현재 production peak는 측정 조건이 다릅니다.

## 오프라인 검사

```bash
PYTHONPATH=context-tuning python3 -B -m unittest discover -s context-tuning/tests -v
```

표준 라이브러리 테스트는 split 중복, 샘플 순서, answer span, 점수 및 출력 설정 잠금을 확인합니다. Torch와 Transformers가 있으면 tiny Llama CPU에서 cache parity, LOO gradient, K/V update 및 accumulation도 확인합니다.

## Table 1 부분 재현 모드

Vast.ai에서 venv를 활성화하고, 같은 코드로 생성된 FP32 calibration JSON과 사전 확정한 정책 JSON을 준비합니다. 결과는 pilot 경로와 다른 새 경로에 저장합니다.

```bash
bash context-tuning/scripts/run_mmlu_reproduction.sh \
  /path/to/completed-fp32-calibration.json /path/to/fp32-policy.json \
  results/mmlu_reproduction/table1
```

스크립트는 전체 scope의 FP32 표본 gate를 먼저 생성하고, 통과한 경우에만 BF16 production을 실행합니다. Dtype, backend, 모델·데이터 revision, 고정 manifest, 환경, 배치, calibration, 정책, 코드와 검증 사례가 일치해야 합니다. 배치 1에서는 seed마다 prefix 길이가 최소·중앙·최대인 작업에서 짧은·긴·padding이 많은 원래 배치를 최대 27개 선택합니다. 이 표본은 90개 작업 전체에 대한 전수 검증과 다르며 질문 간 padding은 포함하지 않습니다. 비유한 점수, FP32 tolerance 위반, 허용 오차를 넘어선 예측 역전, 호환되지 않거나 미완성인 검증 artifact에서 중단합니다.

Production에는 Zero-shot, Direct ICL, Full CT-KV만 저장합니다. Initial KV cache는 Full CT-KV를 위해 생성합니다. 주 실행에서 측정한 최적화 loop, prefill, 둘의 합, 전체·adaptation 구간의 peak allocated/reserved와 방법별 평가 시간을 작업별 JSON에 저장합니다. 상세 profiling을 포함한 4-baseline 진단은 원래 실행기에서 계속 사용할 수 있습니다.

중단 후 같은 인수로 재실행하면 종료된 작업의 원자적 JSON을 확인하고 건너뜁니다. 실패한 FP32 artifact는 조사를 위해 남으며 재실행으로 자동 통과시키지 않습니다. 기존 pilot은 4-baseline 실행이라 이 모드의 완료 작업으로 재사용하지 않습니다. 동일 구현·환경에서 얻은 calibration은 재사용할 수 있고, pilot scope의 correctness 통과 파일은 전체 scope 검증 파일을 대체할 수 없습니다.

`summary.json`은 90개 결과가 모두 있어야 생성됩니다. 각 과목의 문항 accuracy를 계산해 seed마다 과목을 동일 가중치로 평균하고, seed 평균과 표본 표준편차를 보고합니다. 논문 Table 1은 5개 seed의 평균·표준편차를 명시합니다. 과목 간 가중치와 표준편차 분모는 현재 논문 텍스트에서 확인되지 않아 위 집계 규칙을 부분 재현의 선택으로 명시합니다.

### 추가 FP32 검증을 생략하는 실행

기존 pilot 검증을 근거로 이번 Table 1 실행의 추가 FP32 검증을 생략할 경우 아래처럼 명시적으로 실행합니다. 기존 검증 경로는 기본값입니다.

```bash
CUDA_VISIBLE_DEVICES=0 bash context-tuning/scripts/run_mmlu_reproduction.sh \
  --skip-fp32-validation results/mmlu_reproduction/table1_bf16_skip_fp32
```

`run.json`과 `summary.json`에는 `fp32_validation.status: skipped`, 배치 수 0 및 artifact 해시 `null`이 기록됩니다. 고정 manifest와 BF16 결과 무결성 검사는 그대로 적용합니다. 재개하려면 같은 출력 경로와 옵션을 사용합니다. 검증 여부가 다른 실행 또는 이전 실행기 해시의 출력은 별도 경로에 둡니다.

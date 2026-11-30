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

각 작업은 동일한 prompt formatter와 FP32 후보 NLL 채점기를 세 baseline에서 공유합니다. Zero-shot은 BOS와 query를, ICL은 demo prefill 후 초기 KV를, Full CT-KV는 그 초기 KV를 20회 업데이트한 결과를 사용합니다. 각 후보의 answer token만 loss에 포함합니다. gold index는 정확도 집계와 demo 정답 인코딩에 사용합니다. Full CT-KV는 base model을 eval 및 frozen 상태로 두고 모든 레이어의 K/V를 최적화합니다. LOO는 현재 demo의 KV 구간 전체를 가립니다. dropout은 남은 demo 위치에 적용하며 BOS는 유지합니다. 두 microbatch의 answer-token loss를 16개 demo의 전체 answer-token 수로 나눠 누적한 뒤 Adam을 한 번 호출합니다. causal prefill에서 후속 demo의 KV에 앞선 demo 정보가 반영될 수 있으며 LOO는 직접 위치 접근을 막습니다.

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

pilot과 전체 실행에는 같은 모델 SHA를 사용합니다.

```bash
CUDA_VISIBLE_DEVICES=0 python context-tuning/run_mmlu.py \
  --task electrical_engineering --seed 0 --model-revision "${MODEL_SHA:?}" --profile \
  --output-dir results/mmlu_reproduction/pilot

CUDA_VISIBLE_DEVICES=0 python context-tuning/run_mmlu.py \
  --all-tasks --all-seeds --model-revision "${MODEL_SHA:?}" \
  --output-dir results/mmlu_reproduction/manifests
```

전체 실행은 검증된 manifest 디렉터리를 재사용합니다. 기본값은 각 test 문항에 직접 연결 ICL 확인을 수행합니다. pilot 성공 기준은 16개 demo, 145개 동일 순서 문항에 대한 baseline별 유한한 4개 NLL, 직접 연결 ICL 허용 오차 검사 통과, 20 updates 및 40 backward, 유한한 학습 loss와 KV, 세 accuracy 및 시간·메모리 필드 저장입니다. Tiny Llama 테스트로 가려진 구간의 gradient와 실제 K/V 업데이트를 별도로 확인합니다. 논문 accuracy는 단일 과목 pilot의 통과 기준으로 사용하지 않습니다.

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

# 공개 추론 패키지와 C ABI

저장소 루트에서 대상 장치의 PyTorch 환경을 활성화한다. 내보내기와 빌드는 같은 환경을 사용한다. 추론 프로세스는 Python 인터프리터 없이 동작하며 빌드 시 기록한 경로의 libtorch와 CUDA 런타임을 사용한다.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2
nice -n 15 ionice -c 2 -n 7 tools/aoti_runner/build_runner.sh
PYTHONPATH=python nice -n 15 ionice -c 2 -n 7 python -m sts2eval.export_aoti \
  latest.pt /tmp/sts2_aoti --weights ema --device cuda --precision fp32_strict \
  --buckets 1:48:96:160:32,8:64:160:2048:48 --dump-parity-fixture /tmp/sts2_fixture
python tools/aoti_runner/verify_fixture.py /tmp/sts2_aoti/bucket_b0.pt2 /tmp/sts2_fixture --device-index 0
```

- 전체 체크포인트는 `--weights ema` 또는 `--weights state`로 선택한다. 추론 전용 파일은 `--weights auto`를 쓴다. CPU는 `--device cpu`와 `--device-index -1`을 쓴다.
- 버킷은 프레임 수, 프레임별 핵심 폭, 프레임별 메모리 폭, 배치 전체 토큰 수, 프레임별 후보 폭 순서다. 다섯 한도를 모두 만족하는 첫 버킷을 고른다. 초과하면 호출자가 별도 경로로 처리한다.
- 첫 버킷의 합성 관측은 `fixture.json`의 frames 순서로 `protocol.parse`에 전달할 수 있다. collated는 조립 직후 텐서, inputs는 공개 입력 순서의 패딩된 텐서, outputs는 eager 결과다. 각 파일은 헤더가 없는 리틀 엔디언 C 순서 배열이다.
- `manifest.json`의 input_specs와 output_specs 순서로 연속 호스트 버퍼를 넘긴다. 출력 버퍼는 호출자가 할당한다. 모양은 버킷별 input_shapes와 output_shapes에 있다. 원소가 0개인 입력도 순서를 유지한다. logits와 v_pub에는 마지막 더미 프레임이 포함되며 실제 프레임과 후보 폭만 읽는다. 중복 제거로 빈 후보 위치의 음의 무한대는 유지한다.
- CUDA는 첫 호출에서 고정 호스트 버퍼와 장치 버퍼 사이의 복사 및 모델 실행을 캡처한다. 이후에는 같은 그래프를 재생한다. 함수 반환 시 복사가 끝나며 동일 핸들의 호출은 직렬화된다. 모든 호출 종료 후 핸들을 해제한다.
- `--precision bf16_trunk`는 후보 임베딩과 인코더에 BF16 autocast를 적용하고 헤드는 FP32로 실행한다. `--no-skip-aux`는 모델이 지원하는 보조 출력을 포함한다. 새 장치나 정밀도에서는 해당 환경에서 다시 내보내고 패리티를 확인한다.

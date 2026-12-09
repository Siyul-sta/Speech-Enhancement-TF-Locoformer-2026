# 2026 신호 및 시스템 2차 챌린지 — TF-Locoformer

팀명: 항정살

## 모델
TF-Locoformer의 DNS-2020 사전학습 가중치를 기반으로 챌린지 Train 1,296쌍과 Dynamic Noise Mixing을 활용해 fine-tuning한 모델입니다. Epoch 08 가중치를 포함합니다. Noisy 음성만 사용하여 추론하며 모델 다운로드는 필요하지 않습니다.

## 실행 방법
```bash
python -m pip install -r requirements.txt
python run_inference.py --input_dir input --output_dir output
```
`input/`에 소문자 확장자 `.wav` 파일을 넣습니다. 입력은 16 kHz 모노로 변환되며 출력은 16 kHz 모노 PCM_16 WAV입니다. 챌린지 규격(16 kHz 모노) 입력은 표본 수가 유지됩니다. 입력 하위 폴더 구조가 출력에도 유지됩니다. CUDA가 있으면 GPU, 없으면 CPU를 자동 선택합니다.

## 알고리즘
Noisy WAV → 에너지 정규화 및 패딩 → Hann Window STFT → TF-Locoformer (시간/주파수 모델링) → 복소 스펙트럼 추정 → ISTFT → 에너지 복원 및 피크 제한 → Enhanced WAV.

## 검증 결과
| 모델 | Validation | PESQ-WB | SNR (dB) |
|---|---:|---:|---:|
| TF-Locoformer Fine-tuned (Epoch 08) | 164쌍 | 3.4010 | 21.8765 |

수치는 원본 제출 ZIP의 README에 기록된 검증 결과입니다. 비공개 테스트 성능이 아니며 이번 재패키징에서 재측정하지 않았습니다. 원본 학습 코드 및 데이터는 이 패키지에 포함하지 않습니다.

## 파일
- `tflocoformer_separator.py`: 모델 구조
- `enhancer.py`: STFT/ISTFT 기반 추론
- `run_inference.py`: 폴더 단위 WAV 처리
- `checkpoints/tflocoformer_ft_best.pt`: Epoch 08 가중치
- `requirements.txt`: 실행 환경

## 출처
- MERL TF-Locoformer: https://github.com/merlresearch/tf-locoformer (Apache-2.0, 원본 코드 저작권 고지 유지)
- Saijo et al., TF-Locoformer: Transformer with Local Modeling by Convolution for Speech Separation and Enhancement, IWAENC 2024.
- DNS-2020 사전학습 모델 (egs2/dns_ins20/enh1)

원본 코드와 가중치의 배포 조건을 준수해야 합니다. 챌린지 음성 데이터는 포함하지 않습니다.

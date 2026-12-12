# 2026 신호 및 시스템 2차 챌린지 — TF-Locoformer External V2

팀명: 항정살

## 모델 및 검증 결과
기존 DNS-2020 사전학습 및 챌린지 fine-tuning 모델(원본 커밋 `648b6418798794905697c07b5b2d6658d49c91d6`)을 출발점으로 외부 음성·잡음만 이용해 추가 학습했습니다. 따라서 전체 학습 이력이 외부 데이터만으로 구성된 것은 아닙니다. V2의 추가 학습에서는 챌린지 Train을 사용하지 않았고 Validation은 평가·모델 선택에만 사용했습니다.

| 단계 | PESQ-WB | SNR(dB) |
|---|---:|---:|
| V2 시작 (step 0) | 3.400907 | 21.876235 |
| V2 최고 (step 9920) | **3.416876** | 21.822544 |
| V2 마지막 평가 (step 15644) | 3.408117 | 21.800329 |

Validation 164쌍의 학습 당시 기록이며, 비공개 테스트 성적이 아닙니다. PESQ +0.015969, SNR -0.053691 dB. 최고 PESQ 가중치를 채택했습니다. 별도 앙상블(3.473848)을 대체하는 것이 아니라 단일 모델 제출 후보입니다. Validation을 반복 사용했으므로 독립 테스트 일반화 성능은 미확인입니다.

## 추가 학습
- LibriSpeech 12,234개, Zeroth-Korean 11,133개 음성; MUSAN 929개, DNS5 500개, DEMAND 5개 잡음 파일(수집 로그 기준).
- Dynamic Noise Mixing, 파형 및 다중 해상도 STFT 손실, 에너지·가중치 보존 항, 외부 데이터로 학습한 PESQ 근사 예측기.
- 출력 레이어/마지막 블록/전체 학습 전환, 320 step마다 검증, 두 번 미개선 또는 큰 하락 시 최고점 복구. 총 15,644 step.
- 데이터 출처와 학습·검증 집계 기록은 `evaluation/`에 있습니다. 음성별 평가 파일과 챌린지 원음은 공개 패키지에서 제외했습니다.

## 추론
```bash
python -m pip install -r requirements.txt
python run_inference.py --input_dir input --output_dir output
```
Noisy WAV만 사용합니다. 체크포인트는 저장소에 포함되며 별도 모델 다운로드는 필요 없습니다. CUDA가 있으면 GPU 사용, 없으면 CPU 사용. 16 kHz mono PCM16 출력, 챌린지 입력 길이 유지, 입력 확장자 대소문자 모두 처리, 파일명 유지 및 빈 출력 폴더 필요. 동일 이름의 입력은 오류로 처리합니다. STFT/ISTFT 및 모델의 수치 처리 자체는 원본 추론 코드와 동일합니다. 모델 구조·가중치 형식·SHA256 및 학습 결과를 대조했으나 이번 패키지에서 실제 추론/PESQ 재측정은 하지 않았습니다.

## 참고 자료
- TF-Locoformer (MERL, Apache-2.0): https://github.com/merlresearch/tf-locoformer
- LibriSpeech: https://www.openslr.org/12/
- Zeroth-Korean: https://www.openslr.org/40/
- MUSAN: https://www.openslr.org/17/
- DNS Challenge: https://github.com/microsoft/DNS-Challenge
- DEMAND: https://zenodo.org/records/1227121

코드 라이선스 및 각 데이터·사전학습 가중치의 재배포 조건은 별도로 확인해야 합니다.

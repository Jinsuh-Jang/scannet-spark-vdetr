# Indoor point cloud의 3차원 object detection과 Input의 density별 성능 평가 시스템 및 연구

실내 점군에서 V-DETR로 물체의 종류와 3차원 박스를 추정한다. 사용자 점군의 입력 비율을 바꾸며 같은 물체를 계속 검출하는지 확인할 수 있다. ScanNetV2 실험에서는 점군 밀도에 따른 재현율과 공간 보존율, Apache Spark를 사용한 전처리 시간을 비교했다.

## 보고서 결과 검산

저장소 루트에서 아래 명령을 실행하면 공개된 CSV와 JSON으로 보고서의 표 1부터 표 3까지 다시 계산하고 README와 대조한다. Python 3.12 표준 라이브러리만 사용한다. 원본 데이터, GPU, Spark가 없어도 된다.

```powershell
python -X utf8 verify_results.py --check-readme
```

[ScanNetV2 공식 검증 목록](scannetv2_val.txt) 312장면에 점 유지율 100%, 50%, 25%를 적용했다. [장면별 검출 기록](val312_density_predictions/scenes.csv) 936행과 [정답 객체별 기록](density_analysis/objects.csv) 4,364개를 대조했다. 모든 조건에 동일한 V-DETR 540 epoch 공개 가중치를 사용했다.

### 표 1. 점 유지율에 따른 복셀 보존율과 객체 검출 결과

| 점 유지율 | 입력 점 수 | 복셀 보존율 | 검출 객체 수 | Recall@0.50 | 하락 폭 (%p) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 49,540,568 | 100.00% | 3,220 | 73.79% | 0.00 |
| 50% | 24,770,205 | 91.11% | 3,124 | 71.59% | 2.20 |
| 25% | 12,385,029 | 72.99% | 2,839 | 65.05% | 8.73 |

검출 객체 수는 [탐지 결과](val312_density_predictions/summary.json)의 `tp50`이다. 클래스별 3차원 NMS 기준은 IoU 0.25이며 물체 점수가 0.25를 초과한 박스를 사용했다. 각 예측을 같은 종류에서 가장 많이 겹치는 정답과 비교해 IoU가 0.50 이상인 정답을 한 번만 센다. 재현율은 검출한 정답 수를 전체 정답 수로 나눈 값이다.

[복셀 보존율](density_analysis/spark_density_312.csv)은 5cm 격자에서 점이 하나 이상 남은 칸 수의 합을 원본 점유 칸 수의 합으로 나눈 값이다. 재현율 하락 폭은 원본과 축소 조건의 검출 수 차이를 정답 수로 나눈 뒤 백분율로 환산했다.

### 표 2. 점 유지율별 검출 수와 원본 대비 재현율 하락 폭

| 물체 종류 | 정답 수 | 100% 검출 | 50% 검출 | 25% 검출 | 25% 유지 시 하락 폭 (%p) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 액자 | 222 | 99 | 89 | 40 | 26.58 |
| 창문 | 282 | 157 | 136 | 104 | 18.79 |
| 문 | 467 | 298 | 279 | 245 | 11.35 |
| 의자 | 1,368 | 1,260 | 1,250 | 1,215 | 3.29 |

보고서에서 비교한 네 종류를 발췌했다. [18종 전체 Spark SQL 집계](density_analysis/spark_objects_by_class.csv)에서 각 종류의 하락 폭은 `100 × (detected_100 - detected_25) / gt`로 계산한다.

### 표 3. 장면 수에 따른 순차 Python과 Spark의 전처리 성능

| 장면 수 | 입력 점 수 | 순차 Python (초) | Spark (초) | 상대 처리량 |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 4,146,747 | 0.84 | 1.96 | 0.43배 |
| 100 | 15,727,080 | 3.45 | 2.72 | 1.27배 |
| 312 | 49,540,568 | 10.04 | 5.08 | 1.98배 |

표 3은 모든 규모에서 Spark `local[4]`, 파티션 16개, 장면 순서대로 분할한 조건이다. [설정별 측정 결과](density_analysis/spark_scaling.csv)에서 `method=serial`과 `method=spark, slots=4, partitions=16, balance=False` 두 행을 장면 수별로 비교했다. 25장면과 100장면은 전처리 시간 측정에만 썼다.

파일 캐시를 준비한 뒤 [세 번의 측정값](density_analysis/spark_scaling.json)에서 중앙값을 구했다. 상대 처리량은 반올림 전 순차 처리 시간을 Spark 처리 시간으로 나눈 값이다. 파일 읽기, 입력 검사, 점 선택, 점유 복셀 계산, 결과 수집과 파티션별 Python 기동을 포함한다. Spark 세션 시작, 첫 실행, 파티션 계획, GPU 추론과 SQL 집계는 제외했다.

## 실행 방법

| 목적 | 준비할 자료 | 명령 |
| --- | --- | --- |
| 사용자 장면의 객체 탐지 | XYZRGB 점군, 모델, GPU 한 장 | `python run_custom.py data/my_rooms --densities 100 --out runs/od` |
| 사용자 장면의 밀도별 재현율 비교 | 같은 점군과 모델, 장면별 정답 박스 | `python run_custom.py data/my_rooms --densities 100 50 25 --out runs/density` |
| 검증 실험 재실행 | 승인받은 ScanNetV2 검증 자료, 모델, GPU 한 장, Spark | 아래 ScanNetV2 전체 실행 파이프라인 |

## 모델 준비

검증 환경은 Windows 10, AMD Ryzen 5 7600, NVIDIA RTX 4060 Ti 한 장, Python 3.12, CUDA 12.9용 PyTorch 2.8.0이다. 명령은 저장소 루트에서 PowerShell로 실행한다. [V-DETR 원본](https://github.com/V-DETR/V-DETR)에 [Windows용 패치](vdetr_windows.patch)를 적용한다. [원본 라이선스](V-DETR-LICENSE.txt)를 함께 수록했다.

```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
git clone https://github.com/V-DETR/V-DETR.git V-DETR
git -C V-DETR switch --detach 9062d75fe2c91e5d4a771b5325483fc330a3e827
git -C V-DETR apply ../vdetr_windows.patch
$env:CUDA_VISIBLE_DEVICES = '0'
```

[ScanNet 540 epoch 가중치](https://huggingface.co/byshen/vdetr/blob/main/scannet_540ep.pth)를 저장소 루트에 `scannet_540ep.pth`로 둔다. 추론 시 SHA-256과 노출된 GPU 수를 확인한다. 이미 준비한 경우 `VDETR_ROOT`와 `VDETR_CHECKPOINT`로 패치된 코드 폴더와 모델 파일을 지정할 수 있다.

## 사용자 점군 실행

[run_custom.py](run_custom.py)는 ScanNet 다운로드나 Spark 없이 실행한다. 한 폴더에 여러 장면을 넣을 수 있다. 아래 예시의 장면 ID는 room01이다.

| 파일 | NumPy 배열 | 기준 |
| --- | --- | --- |
| `room01_vert.npy` | N행 6열, X Y Z R G B | 실내 좌표계에서 정렬한 점군, 미터 단위, 위쪽이 Z축, 색상 0에서 255 |
| `room01_bbox.npy` | M행 7열, cx cy cz dx dy dz nyu40id | 같은 좌표계의 축 정렬 정답 박스. 중심 좌표, 세 변의 전체 길이, 클래스 ID |

정답이 없으면 점군만 넣는다. 평가할 때는 모든 장면에 정답을 제공한다. 정답이 0개인 장면은 0행 7열로 저장한다. 예측 대상은 다음 18종이다. 별도 라벨 체계는 아래 NYU40 번호로 변환한다.

```text
3 cabinet    4 bed      5 chair      6 sofa            7 table     8 door
9 window    10 bookshelf 11 picture  12 counter        14 desk     16 curtain
24 refrigerator   28 shower curtain   33 toilet   34 sink   36 bathtub   39 garbage bin
```

```powershell
python run_custom.py data/my_rooms --densities 100 --out runs/od
python run_custom.py data/my_rooms --densities 100 50 25 --out runs/density
```

공식 실험과 별도로 사용자 입력은 1부터 100 사이의 정수 백분율을 지정할 수 있다. 입력의 세 축에 모두 공간 범위가 남을 만큼 충분한 점이 있어야 한다. 장면 ID와 원본 점 순서를 유지하면 25% 입력의 모든 점이 50% 입력에도 포함된다. 실행마다 새 출력 폴더를 지정한다.

| 출력 | 내용 |
| --- | --- |
| `boxes.csv` | 박스별 장면, 입력 비율, 클래스, 물체 점수, 원래 좌표계의 중심과 세 변 길이 |
| `scenes.csv` | 장면별 점 수, 5cm 점유 복셀 수, 박스 수. 정답 제공 시 정답 수와 검출 수 |
| `objects.csv` | 정답 제공 시 생성. 정답 배열의 행 번호(0부터 시작)별 IoU 0.25와 0.50 검출 여부 |
| `summary.csv` | 밀도별 합계. 정답 제공 시 전체 정답 기준 재현율을 0에서 1 사이로 표시. 분모가 0이면 빈칸 |
| `<비율>/<장면>.npz` | 출력 후보와 후처리에서 선택한 인덱스 |

예를 들어 `summary.csv`에서 허용할 수 있는 재현율 하락 폭을 정한 뒤, `objects.csv`에서 같은 장면과 정답 행 번호를 비교하면 입력을 줄일 때 놓친 물체를 찾을 수 있다. 5cm 격자는 공간 보존 정도를 측정한다. 모델은 선택한 XYZRGB 점을 입력으로 받는다.

## ScanNetV2 전체 실행 파이프라인

1. [정답 생성](prepare_annotations.py)에서 장면별 메시를 정렬하고, 같은 정답 객체에 속하는 점의 축별 최솟값과 최댓값으로 박스를 만든다.
2. [Spark 전처리](sweep_spark.py)는 장면 목록을 파티션으로 나눈다. [mapPartitions](SparkSceneTasks.java)가 파티션당 Python 프로세스 하나를 실행해 [점 수와 5cm 격자 점유량](benchmark_spark.py)을 계산한다. 미터 단위의 좌표를 0.05로 나눈 후 내림하여 격자 번호를 정한다.
3. [단일 GPU 추론](infer_density.py)은 장면 ID로 난수 시드를 고정해 원본 점군에서 [같은 표본 규칙](density_data.py)으로 점을 선택하고 [Windows 희소 연산](val_sparse.py)과 V-DETR로 박스를 예측한다. Spark가 만든 통계표는 모델에 전달하지 않는다.
4. [평가](check_density_results.py)와 [객체 분석](analyze_density_objects.py)에서 장면별 재현율 계산에 필요한 검출 수와 정답 객체별 검출 변화를 기록한다.
5. [Spark SQL](check_spark_objects.py)에서 밀도별 점 수와 복셀 수, 클래스별 검출 변화와 잔존 점 수 중앙값을 집계해 Python 결과와 대조한다.

[ScanNet](https://github.com/ScanNet/ScanNet)의 사용 승인을 받은 환경에서 [공식 검증 목록](https://github.com/ScanNet/ScanNet/blob/master/Tasks/Benchmark/scannetv2_val.txt) 전체 312장면을 준비한다. data 폴더 또는 SCANNET_CACHE 환경 변수로 지정한 폴더에 장면별 파일을 둔다. 원본, 정답 파일, 장면별 예측 배열, 가중치는 저장소에 포함하지 않았다.

- sceneXXXX_YY_vert.npy: 축을 정렬한 전 해상도 XYZRGB 배열. 전처리만 실행할 때 필요한 파일이다.
- sceneXXXX_YY_bbox.npy: 중심 좌표 3개, 변 길이 3개, NYU40 클래스 번호를 담은 정답 박스.
- sceneXXXX_YY_ins_label.npy 및 sceneXXXX_YY_sem_label.npy: 원본 점 순서와 일치하는 인스턴스 및 의미 라벨. 객체별 점 수를 분석할 때 필요하다.

전처리와 SQL에는 JDK 17과 Spark 3.5.8을 사용했다. `SCANNET_V2_SCANS_URL`에 승인받은 다운로드 도구의 HTTPS v2/scans 경로를 지정한다. 이미 모든 입력 배열을 준비했으면 `prepare_annotations.py`는 건너뛴다. 재실행은 집계 파일을 갱신하므로 별도 복제본을 권장한다.

```powershell
python -m pip install --target runtime_pkgs pyspark==3.5.8
python prepare_annotations.py
.\run_spark.ps1 -Jdk 'C:\path\to\jdk-17' -Repeat 3
python infer_density.py
python check_density_results.py
python analyze_density_objects.py
python check_spark_objects.py
python -X utf8 verify_results.py --rerun
```

기존 예측 파일은 건너뛴다. `val312_density_predictions`에 각 밀도별로 공식 검증 장면 312개가 모두 있어야 평가할 수 있다. 별도 PowerShell에서 SQL만 실행할 때는 `JAVA_HOME`과 `SPARK_HOME`을 먼저 지정한다.

기본 전처리 명령은 표 3에 사용한 두 방식만 실행한다. 재측정 시간은 `density_analysis/spark_scaling_report.csv`와 같은 이름의 JSON에 별도로 저장한다. `--rerun`은 이 파일을 읽는다. 실행 환경에 따라 시간은 달라질 수 있다. `python plot_spark_scaling.py`와 `python summarize_spark_scaling.py`는 표 3의 공개 측정값을 사용하며, `--rerun`을 붙이면 재측정값을 사용한다.

전체 설정을 다시 측정하려면 별도 복제본에서 `run_spark.ps1`에 `-FullSweep`을 붙인다. 이 옵션은 추가 비교군을 포함한 `spark_scaling.csv`와 `spark_scaling.json`을 갱신한다.

[장면별 복셀 수](density_analysis/scaling_scene_voxels_312.csv), [밀도별 실행 계획](density_analysis/spark_sql_density_312_plan.txt), [객체별 실행 계획](density_analysis/spark_sql_objects_plan.txt), [객체 크기별 집계](density_analysis/objects_summary.json)

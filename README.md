# ScanNetV2 점군 밀도와 객체 탐지

입력 점 수를 줄였을 때 V-DETR의 검출 결과와 5cm 격자의 점유율이 어떻게 달라지는지 비교했다. 같은 전처리를 순차 Python과 단일 PC의 Apache Spark에서 실행해 장면 수와 파티션 설정에 따른 시간을 측정했다.

## 제출 결과 검산

저장소 최상위에서 다음 명령을 실행한다. Python 3.12 표준 라이브러리만 사용한다. 데이터 다운로드, GPU, Spark 실행 없이 저장된 집계 결과를 대조한다.

```text
python verify_results.py
```

[ScanNetV2 검증 312장면](scannetv2_val.txt) 전체에서 정답 객체 4,364개를 평가했다. V-DETR 저자가 공개한 [ScanNet 540 epoch 가중치](https://huggingface.co/byshen/vdetr/blob/main/scannet_540ep.pth)를 고정했다. 장면별로 같은 순열에서 50%와 25%를 추출했다. 기존 100장면의 예측 300개를 검증하고 212장면에서 636개를 추가로 계산했다. 장면별 세 조건을 합쳐 936개다.

| 남긴 점 | 점 수 | 5cm 점유 복셀 보존율 | 검출 객체 | IoU 0.50 재현율 |
| ---: | ---: | ---: | ---: | ---: |
| 100% | 49,540,568 | 100.00% | 3,220 | 73.79% |
| 50% | 24,770,205 | 91.11% | 3,124 | 71.59% |
| 25% | 12,385,029 | 72.99% | 2,839 | 65.05% |

클래스별 3D NMS의 IoU 임계값은 0.25이며, objectness가 0.25를 넘는 예측만 평가했다. 각 예측을 같은 클래스에서 가장 많이 겹치는 정답에 배정하고 검출된 정답을 한 번씩 셌다. 재현율은 검출된 정답 수를 전체 정답 수로 나눈 값이다.

| 장면 수 | 순차 Python | Spark 작업 4개, 파티션 16개 | 순차 대비 처리량 |
| ---: | ---: | ---: | ---: |
| 25 | 0.84초 | 1.96초 | 0.43배 |
| 100 | 3.45초 | 2.72초 | 1.27배 |
| 312 | 10.04초 | 5.08초 | 1.98배 |

25장면과 100장면은 입력 규모에 따른 시간 비교를 위한 부분집합이다. 전처리 시간은 기존 312장면 실험값을 사용했고 전체 936행을 다시 계산해 일치 여부를 확인했다. Spark에서 동시 작업 수와 파티션 수를 각각 8개로 설정한 경우 2.86초로 순차 대비 3.51배였다. 파일 캐시 준비 후 3회 중앙값이다. 파일 읽기와 검사, 밀도별 샘플링, 점유 복셀 계산, 결과 수집과 파티션별 프로세스 시작을 포함한다. 세션 시작, 첫 실행, 사전 파티션 계획, 추론, SQL 집계는 제외했다. 결과 파일에는 별도 대조군인 상주 Python 워커의 측정값도 있다.

## 소스 및 측정 기록

- [샘플링](density_data.py), [단일 GPU 추론](infer_density.py), [Windows 희소 연산](val_sparse.py), [탐지 평가](check_density_results.py), [객체 분석](analyze_density_objects.py)
- [장면 단위 전처리](benchmark_spark.py), [파티션 실행](SparkSceneTasks.java), [설정별 실험](sweep_spark.py), [Spark SQL 검산](check_spark_objects.py)
- [탐지 요약](val312_density_predictions/summary.json), [장면별 탐지 결과 936행](val312_density_predictions/scenes.csv), [기존 100장면 검산 기준](val100_density_predictions/summary.json), [객체별 기록](density_analysis/objects.csv), [부피별 집계](density_analysis/objects_summary.json), [클래스별 SQL 결과](density_analysis/spark_objects_by_class.csv)
- [100장면 초기 실험 5회](density_analysis/spark_benchmark.json), [확장 실험 3회](density_analysis/spark_scaling.json), [설정별 중앙값](density_analysis/spark_scaling.csv), [312장면별 복셀 수](density_analysis/scaling_scene_voxels_312.csv)
- [전체 밀도별 합계](density_analysis/spark_density_312.csv), [밀도별 SQL 실행 계획](density_analysis/spark_sql_density_312_plan.txt), [객체별 SQL 실행 계획](density_analysis/spark_sql_objects_plan.txt). 공개본에서 임시 파일 경로는 대체했다.

## 원자료로 재실행

실험 환경은 Windows 10, Ryzen 5 7600, RTX 4060 Ti 한 장, Python 3.12, JDK 17, Spark 3.5.8이다. 아래 명령은 저장소 최상위에서 PowerShell로 실행한다. 재실행하면 일부 집계 파일을 갱신하므로 측정용 복제본을 따로 둔다.

[ScanNet](https://github.com/ScanNet/ScanNet)의 사용 승인을 받은 환경에서 [공식 검증 목록](https://github.com/ScanNet/ScanNet/blob/master/Tasks/Benchmark/scannetv2_val.txt) 전체 312장면을 준비한다. data 폴더 또는 SCANNET_CACHE 환경 변수로 지정한 폴더에 장면별 파일을 둔다. 원본, 정답 파일, 장면별 예측 배열, 가중치는 저장소에 포함하지 않았다.

- sceneXXXX_YY_vert.npy: 축을 정렬한 전 해상도 XYZRGB 배열. 전처리만 실행할 때 필요한 파일이다.
- sceneXXXX_YY_bbox.npy: 중심 좌표 3개, 변 길이 3개, NYU40 클래스 번호를 담은 정답 박스.
- sceneXXXX_YY_ins_label.npy 및 sceneXXXX_YY_sem_label.npy: 원본 점 순서와 일치하는 인스턴스 및 의미 라벨. 객체별 점 수를 분석할 때 필요하다.

```powershell
python -m pip install -r requirements.txt
python -m pip install --target runtime_pkgs pyspark==3.5.8
```

[정답 생성 코드](prepare_annotations.py)는 승인받은 ScanNet 다운로드 도구의 v2/scans HTTPS 디렉터리를 SCANNET_V2_SCANS_URL 환경 변수로 읽는다. 이미 준비된 파일은 재사용한다. 필요한 파일은 메시, 축 정렬 메타데이터, 장면별 aggregation 및 segmentation JSON, 공통 라벨표다. 점별 라벨은 메시의 정점 순서에 대응하므로 순서를 바꾸거나 미리 샘플링한 점군과 섞지 않는다.

```powershell
python prepare_annotations.py
.\run_spark.ps1 -Jdk 'C:\path\to\jdk-17'
.\run_spark.ps1 -Jdk 'C:\path\to\jdk-17' -Scaling -Repeat 3
python check_spark_objects.py
python summarize_spark_scaling.py
```

첫 번째 Spark 명령은 초기 100장면의 기준 실험이다. 두 번째 명령은 25장면, 100장면, 312장면의 처리 시간을 각각 측정한다. 마지막 SQL 검산은 저장된 312장면의 처리 결과와 객체별 표를 이용한다. 새 추론 없이 이 단계만 실행하려면 JDK 17의 JAVA_HOME 및 PySpark 3.5.8의 SPARK_HOME을 설정한 뒤 check_spark_objects.py를 실행한다. 스케일링 실험에 사용한 100장면 목록은 [validation100.json](manifest/validation100.json)에 있다.

## 객체 탐지 재실행

[공식 V-DETR 코드](https://github.com/V-DETR/V-DETR)를 아래 버전으로 준비한다. Windows 추론에 필요한 변경만 [패치](vdetr_windows.patch)로 제공한다. 원본 저장소의 [라이선스](V-DETR-LICENSE.txt)를 함께 수록했다. CUDA 12.9용 PyTorch 2.8.0을 사용했다. 공개 가중치를 저장소 최상위에 scannet_540ep.pth로 저장하면 추론 코드가 SHA-256을 검사한다.

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
git clone https://github.com/V-DETR/V-DETR.git V-DETR
git -C V-DETR switch --detach 9062d75fe2c91e5d4a771b5325483fc330a3e827
git -C V-DETR apply ../vdetr_windows.patch
$env:CUDA_VISIBLE_DEVICES = '0'
python infer_density.py
python check_density_results.py
python analyze_density_objects.py
python check_spark_objects.py
```

기존 예측 파일은 건너뛴다. 출력은 val312_density_predictions에 저장한다. 검산 코드는 312장면의 세 조건이 모두 있어야 동작한다. 기존 100장면은 전처리 성능 대조군 및 공개 집계표 검산용이다. 환경이나 드라이버가 바뀌면 작은 수치 차이로 경계 부근의 검출 개수도 달라질 수 있다.

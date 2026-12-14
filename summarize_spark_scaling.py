"""Write a compact Korean record of the measured scaling experiments."""
import argparse
import csv
import json
from pathlib import Path

from report_tables import fixed_timings

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "density_analysis"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Summarize the local report-only benchmark")
    args = parser.parse_args()
    stem = "spark_scaling_report" if args.rerun else "spark_scaling"
    data = json.loads((OUT / f"{stem}.json").read_text(encoding="utf-8"))
    with (OUT / "scaling_scene_voxels_312.csv").open(encoding="utf-8-sig", newline="") as stream:
        coords = list(csv.DictReader(stream))
    voxels = {r: sum(int(x["occupied_voxels_5cm"]) for x in coords if x["density_percent"] == r)
              for r in ("100", "50", "25")}
    lines = [
        "Course410 ScanNetV2 Spark 스케일링 실험",
        "",
        f"공식 validation 312장면: {sum(int(x['points']) for x in coords if x['density_percent'] == '100'):,}점.",
        f"전체의 5cm 점유 복셀은 {voxels['100']:,}개. 50% 입력 보존율 {voxels['50']/voxels['100']:.2%}, "
        f"25% 입력 보존율 {voxels['25']/voxels['100']:.2%}.",
        "V-DETR 추론은 세 밀도 모두 validation 312장면을 사용했다. 추론 시간은 전처리 측정에서 제외했다.",
        "",
        f"동일 장면 ETL의 {data['repeats']}회 중앙값. OS 파일 캐시 준비 뒤 데이터 로드부터 결과 수집까지 측정했다.",
        "Spark JVM 시작, 첫 작업, 사전 파티션 계획, 별도 SQL 집계는 시간에서 제외했다.",
        "Spark의 파티션별 Python 프로세스 기동 시간을 포함했다.",
        "",
        "표 3. 순차 Python과 Spark local[4], 파티션 16개",
        "장면 수     입력 점 수    순차 Python     Spark      상대 처리량",
    ]
    for n, points, seq, spark, factor in fixed_timings(data["rows"]):
        lines.append(f"{n:6}   {points:12,}     {seq:7.2f}초    {spark:6.2f}초      {factor:.2f}배")
    filename = "SCALING_RERUN.txt" if args.rerun else "SCALING_RESULTS.txt"
    (OUT / filename).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

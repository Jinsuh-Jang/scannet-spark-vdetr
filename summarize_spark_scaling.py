"""Write a compact Korean record of the measured scaling experiments."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "density_analysis"


def main():
    data = json.loads((OUT / "spark_scaling.json").read_text())
    manifest = json.loads((ROOT / "scale_validation" / "manifest.json").read_text())
    with (OUT / "scaling_scene_voxels_312.csv").open(encoding="utf-8-sig", newline="") as stream:
        coords = list(csv.DictReader(stream))
    voxels = {r: sum(int(x["occupied_voxels_5cm"]) for x in coords if x["density_percent"] == r)
              for r in ("100", "50", "25")}
    lines = [
        "Course410 ScanNetV2 Spark 스케일링 실험",
        "",
        f"공식 validation 312장면: {manifest['points']:,}점. 추가 212장면 원본: {manifest['new_raw_bytes']:,}바이트.",
        f"전체의 5cm 점유 복셀은 {voxels['100']:,}개. 50% 입력 보존율 {voxels['50']/voxels['100']:.2%}, "
        f"25% 입력 보존율 {voxels['25']/voxels['100']:.2%}.",
        "V-DETR 추론은 세 밀도 모두 validation 312장면을 사용했다. 추론 시간은 전처리 측정에서 제외했다.",
        "",
        f"동일 장면 ETL의 {data['repeats']}회 중앙값. OS 파일 캐시 준비 뒤 데이터 로드부터 결과 수집까지 측정했다.",
        "Spark JVM 시작, 첫 작업, 사전 파티션 계획, 별도 SQL 집계는 시간에서 제외했다.",
        "Spark의 파티션별 Python 프로세스 기동은 포함했다. Python pool은 준비된 6개 워커를 재사용했다.",
        "순차 Python과 모든 Spark 조건의 장면·밀도별 행을 비교해 검증했다.",
        "",
    ]
    for size in (25, 100, 312):
        rows = [r for r in data["rows"] if r["scenes"] == size]
        if not rows:
            continue
        lines.extend([f"{size}장면, 입력 {rows[0]['input_points']:,}점",
                      "방식                       슬롯 / 파티션   중앙값     순차 대비 처리량"])
        for r in rows:
            label = r["method"] + (" / 균형" if r["balance"] else "")
            lines.append(f"{label:26} {r['slots']:2} / {r['partitions']:2}          "
                         f"{r['median_seconds']:6.2f}초    {r['speedup_vs_serial']:.2f}배")
        lines.append("")
    (OUT / "SCALING_RESULTS.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

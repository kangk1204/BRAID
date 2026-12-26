#!/bin/bash
set -euo pipefail

BRAID_DATA_DIR="${BRAID_DATA_DIR:-real_benchmark}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_DIR"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

QKI_DIR="$BRAID_DATA_DIR/rtpcr_benchmark/qki"
GTF="$BRAID_DATA_DIR/annotation/gencode.v38.nochr.gtf"
mkdir -p benchmarks/results/qki_rmats
RMATS_DIR=$(mktemp -d "$PWD/benchmarks/results/qki_rmats/run.XXXXXXXX")
RMATS_TMP=$RMATS_DIR/tmp
OUTPUT_JSON=$QKI_DIR/qki_rmats_benchmark_results.json
THREADS=${RMATS_THREADS:-8}

mkdir -p "$RMATS_DIR" "$RMATS_TMP"

python3 benchmarks/liftover_qki_targets.py \
    --qki-dir "$QKI_DIR"

CTRL1=$QKI_DIR/ctrl_rep1.bam
CTRL2=$QKI_DIR/ctrl_rep2.bam
KD1=$QKI_DIR/qki_kd.bam
B1=$RMATS_DIR/b1.txt
B2=$RMATS_DIR/b2.txt

printf "%s,%s\n" "$CTRL1" "$CTRL2" > "$B1"
printf "%s\n" "$KD1" > "$B2"

for bam in "$CTRL1" "$CTRL2" "$KD1"; do
    test -s "$bam"
    samtools quickcheck -v "$bam"
done
rmats.py \
        --b1 "$B1" \
        --b2 "$B2" \
        --gtf "$GTF" \
        --od "$RMATS_DIR" \
        --tmp "$RMATS_TMP" \
        -t single \
        --readLength 50 \
        --variable-read-length \
        --libType fr-unstranded \
        --nthread "$THREADS" \
        --task both
[[ -s "$RMATS_DIR/SE.MATS.JC.txt" || -s "$RMATS_DIR/SE.MATS.JunctionCountOnly.txt" ]]

python3 benchmarks/qki_rmats_benchmark.py \
    --rmats-dir "$RMATS_DIR" \
    --qki-dir "$QKI_DIR" \
    --output "$RMATS_DIR/result.json" \
    --tolerance 50 \
    --min-overlap-fraction 0.5 \
    --min-total-count 1 \
    --n-replicates 200 \
    --confidence-level 0.95 \
    --fdr-threshold 0.05 \
    --seed 42

echo ""
test -s "$RMATS_DIR/result.json"
temp=$(mktemp "$QKI_DIR/.result.XXXXXXXX")
cp "$RMATS_DIR/result.json" "$temp"
mv -- "$temp" "$OUTPUT_JSON"
echo "Saved benchmark JSON to $OUTPUT_JSON"

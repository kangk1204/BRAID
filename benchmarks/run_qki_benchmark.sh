#!/bin/bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
BRAID_DATA_DIR="${BRAID_DATA_DIR:-real_benchmark}"
QKI_DIR="$BRAID_DATA_DIR/rtpcr_benchmark/qki"
HISAT2_IDX="$BRAID_DATA_DIR/reference/grch38/genome"
GTF="$BRAID_DATA_DIR/annotation/gencode.v38.nochr.gtf"
CONTROL_BAM="$QKI_DIR/ctrl_rep1.bam"
KD_BAM="$QKI_DIR/qki_kd.bam"
OUTPUT_JSON="$QKI_DIR/braid_benchmark_results.json"
python3 benchmarks/liftover_qki_targets.py --qki-dir "$QKI_DIR"
stage=$(mktemp -d "$QKI_DIR/.align.XXXXXXXX")
align_sample() {
    local src=$1 bam=$2 label=$3
    local temp="$stage/$label.bam"
    if [[ ! -s "$bam" || "$src" -nt "$bam" ]]; then
        test -s "$src"
        hisat2 -x "$HISAT2_IDX" -U "$src" --dta -p 8 --no-unal 2>"$QKI_DIR/hisat2_$label.log" | \
            samtools sort -@ 4 -o "$temp" -
        samtools quickcheck -v "$temp"
        samtools index "$temp"
        test -s "$temp.bai"
        mv -- "$temp" "$bam"
        mv -- "$temp.bai" "$bam.bai"
    else
        samtools quickcheck -v "$bam"
        samtools index "$bam"
    fi
}
align_sample "$QKI_DIR/SRR1173996.fastq" "$CONTROL_BAM" ctrl1
align_sample "$QKI_DIR/SRR1173998.fastq" "$KD_BAM" kd
python3 benchmarks/qki_benchmark.py \
    --sample-bam "ctrl_rep1=$CONTROL_BAM" --sample-bam "qki_kd=$KD_BAM" \
    --qki-dir "$QKI_DIR" --gtf "$GTF" --output "$stage/results.json"
test -s "$stage/results.json"
mv -- "$stage/results.json" "$OUTPUT_JSON"
rmdir "$stage"
echo "Saved benchmark JSON to $OUTPUT_JSON"

#!/bin/bash
# Wait for active transfers. An exited downloader is not proof of a valid BAM.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRAID_DATA_DIR="${BRAID_DATA_DIR:-real_benchmark}"
BAM_DIR="$BRAID_DATA_DIR/bam"
GM_BAM="$BAM_DIR/GM12878_ENCFF550SET.bam"
IMR_BAM="$BAM_DIR/IMR90_ENCFF560TMJ.bam"
for bam in "$GM_BAM" "$IMR_BAM"; do
    while pgrep -f "(wget|curl).*$(basename "$bam" .bam | cut -d_ -f2)" >/dev/null; do
        sleep 30
    done
    test -s "$bam"
    samtools quickcheck -v "$bam"
done
samtools index -@ 8 "$GM_BAM" &
gm_pid=$!
samtools index -@ 8 "$IMR_BAM" &
imr_pid=$!
status=0
wait "$gm_pid" || status=1
wait "$imr_pid" || status=1
if (( status )); then echo "BAM indexing failed" >&2; exit 1; fi
RESULTS="$BRAID_DATA_DIR/results"
mkdir -p "$RESULTS"
stage=$(mktemp -d "$RESULTS/.assemble.XXXXXXXX")
GENCODE_CHR="$BRAID_DATA_DIR/annotation/gencode.v38.annotation.gtf"
for ds in GM12878 IMR90; do
    if [[ $ds == GM12878 ]]; then bam=$GM_BAM; else bam=$IMR_BAM; fi
    python -m braid assemble "$bam" --reference "$BRAID_DATA_DIR/reference/grch38/genome.fa" \
        -o "$stage/braid_$ds.gtf" -t 8 --bootstrap
    test -s "$stage/braid_$ds.gtf"
    gffcompare -r "$GENCODE_CHR" -o "$stage/rs_$ds" "$stage/braid_$ds.gtf"
    echo "=== $ds ==="
    grep -E "Intron level|Transcript level" "$stage/rs_$ds.stats"
done
mv -- "$stage"/* "$RESULTS/"
rmdir "$stage"
echo "Both benchmark jobs completed."

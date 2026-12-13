#!/bin/bash
# Download the model files into models/qwen4-gsq. Asks before downloading. Resumable; every downloaded file is checked by sha256.
# usage: run/download.sh [directory]
set -e
R="$(cd "$(dirname "$0")/.." && pwd)"; D="${1:-$R/models/qwen4-gsq}"
Q=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed
F=https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
N=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
# url | local name | bytes | sha256
FILES="$Q/$N-00001-of-00002.gguf|$N-00001-of-00002.gguf|15537914144|6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033
$Q/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf|$N-00002-of-00002.gguf|21760487616|537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
$Q/mmproj-Qwen4-35B-A3B-BF16.gguf|mmproj-Qwen4-35B-A3B-BF16.gguf|902822048|93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a
$F/model.safetensors|dflash2.safetensors|790326352|50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
command -v python3 >/dev/null || { echo "python3 is required"; exit 1; }
mkdir -p "$D"
need=0
while IFS='|' read -r url name size sha; do
  [ -f "$D/$name" ] && [ ! -f "$D/$name.parts" ] && [ "$(stat -Lc %s "$D/$name")" = "$size" ] && continue
  need=$((need + size))
done <<< "$FILES"
[ $need = 0 ] && { echo "All files are present in $D"; exit 0; }
free=$(($(df -Pk "$D" | awk 'NR==2{print $4}') * 1024))
printf 'To download: %d.%d GB into %s (free: %d GB)\n' $((need / 1000000000)) $((need % 1000000000 / 100000000)) "$D" $((free / 1000000000))
[ $free -gt $need ] || { echo "Not enough disk space"; exit 1; }
read -r -p "Continue? [y/N] " a; [ "$a" = y ] || [ "$a" = Y ] || exit 1
while IFS='|' read -r url name size sha <&3; do
  [ -f "$D/$name" ] && [ ! -f "$D/$name.parts" ] && [ "$(stat -Lc %s "$D/$name")" = "$size" ] && continue
  python3 "$R/run/hf_get.py" "$url" "$D/$name" "$size" "$sha"
done 3<<< "$FILES"
echo "Done: $D"

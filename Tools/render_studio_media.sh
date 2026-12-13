#!/bin/bash
# The camera moves around an unchanged predicted field.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: $0 STUDIO_EXECUTABLE RELEASE_MANIFEST NEW_OUTPUT_DIR" >&2
  exit 2
fi
studio=$1
manifest=$2
out=$3
mkdir "$out"
work=$(mktemp -d)
render() {
  local name=$1 frame
  shift
  "$studio" --manifest "$manifest" --case Fastback --domain surface --variant fp16 --export-frames 72 "$work/$name" "$@"
  cp "$work/$name/frame_0000.png" "$out/$name.png"
  ffmpeg -nostdin -hide_banner -loglevel error -framerate 18 -i "$work/$name/frame_%04d.png" \
    -filter_complex 'fps=18,scale=1008:-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4' \
    -loop 0 "$out/$name.gif"
  for frame in "$work/$name"/frame_*.png; do rm -- "$frame"; done
  rmdir "$work/$name"
}
render surface-pressure --field pressure
render wall-shear-comparison --field shear --compare Squareback
rmdir "$work"

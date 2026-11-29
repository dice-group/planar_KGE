#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ "$#" -eq 0 ]; then
    set -- new
fi
for draft in "$@"; do
    case "$draft" in
        new|new_v3|supplementary|additional_results) figure_dir=figures ;;
        new_updated) figure_dir=figures_margin4 ;;
        *) echo "Unknown draft: $draft" >&2; exit 2 ;;
    esac
    export TEXINPUTS="$PWD:$PWD/paper_assets:$PWD/$figure_dir:"
    export BIBINPUTS="$PWD/paper_assets:"
    latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error \
        -outdir="build/$draft" "$draft.tex"
    cp "build/$draft/$draft.pdf" "$draft.pdf"
done

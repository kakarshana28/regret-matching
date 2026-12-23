#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

TEMP_PDF="/tmp/regret_matching_research_paper.pdf"

pandoc paper/regret_matching_research_paper.md \
    --from=markdown+tex_math_dollars \
    --resource-path=paper \
    --pdf-engine=xelatex \
    -V geometry:margin=0.8in \
    -V fontsize=10pt \
    -o "$TEMP_PDF"

test -s "$TEMP_PDF"

# Replace the existing PDF only after successful compilation.
mv "$TEMP_PDF" paper/regret_matching_research_paper.pdf

echo "PDF build completed."

#!/bin/sh
# Download the two models and the dataset at the revisions used in the study.
set -eu
cd "$(dirname "$0")"

hf download Qwen/Qwen2.5-0.5B-Instruct \
    --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
    --local-dir assets/Qwen--Qwen2.5-0.5B-Instruct
hf download sentence-transformers/all-MiniLM-L6-v2 \
    --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
    --local-dir assets/sentence-transformers--all-MiniLM-L6-v2
hf download rajpurkar/squad_v2 --repo-type dataset \
    --revision 3ffb306f725f7d2ce8394bc1873b24868140c412 \
    --local-dir assets/rajpurkar--squad_v2

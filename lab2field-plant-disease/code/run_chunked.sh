#!/bin/bash
# usage: run_chunked.sh <backbone> [metafile] [tag]
b=$1; mf=${2:-meta.csv}; tag=${3:-}
N=$(python3 -c "import pandas as pd;print(len(pd.read_csv('${L2F_ROOT:-.}/data/$mf')))")
rm -f ${L2F_ROOT:-.}/results/part${tag}_${b}_*.npy
for ((lo=0; lo<N; lo+=2048)); do LO=$lo HI=$((lo+2048)) python3 -I ${L2F_ROOT:-.}/code/features.py $b $mf $tag || exit 1; done

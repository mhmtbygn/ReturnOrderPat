#!/usr/bin/env bash
# Two parallel queues (one per core); each job resumes from finished chunks.
cd "$(dirname "$0")"
q() { for j in "$@"; do set -- $j; octave --no-gui --quiet --eval "extract('$1','$2',$3)" 2>&1 | grep -v "X11\|disabling\|shadows\|called from\|^$"; done; }
q "STEW biomarkerpat 5" "STEW BioTWavePat 15" "STEW CodonPat 5" > log_stew.txt &
q "MAT biomarkerpat 5" "MAT BioTWavePat 15" "MAT CodonPat 5" > log_mat.txt &
wait
echo ALLDONE >> log_stew.txt

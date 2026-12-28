#!/bin/sh
# Usage: sh run_all.sh   (needs git, python3, packages in requirements.txt)
set -e
[ -d data_repo ] || git clone https://github.com/MayankGangwal-code/ev-battery-soc-estimation data_repo
[ -d ageing_repo ] || git clone https://github.com/abdulrehman0306/Battery_State_Estimation ageing_repo
cp protocol.json protocol.written.json
for s in ident main extra stats patch dev test ident0 patch3 pilot final cool ageing identc patch4 dev4 final2; do echo "== $s"; python3 $s.py; done

#!/usr/bin/env bash
set -euo pipefail

# Default models can be overridden via: MODELS="mace mace-onehot mace-mlp-2" bash run-ood-experiments.sh
MODELS="${MODELS:-mace}"

# Note: duplicate atomic number 70 (Yb) was removed from the third group (now 9 unique elements).
GROUP_1=(51 11 34 44 65 39 89 35)
GROUP_2=(92 48 19 22 77 68 52 20)
GROUP_3=(70 69 93 38 67 65 21 23 39)
GROUP_4=(14 53 75 68 49 71 73 52 15 17)

# ood-list
python code/evaluate.py --experiment_type ood-list --model_type ${MODELS} --excluded_elements_list "${GROUP_1[@]}"
python code/evaluate.py --experiment_type ood-list --model_type ${MODELS} --excluded_elements_list "${GROUP_2[@]}"
python code/evaluate.py --experiment_type ood-list --model_type ${MODELS} --excluded_elements_list "${GROUP_3[@]}"
python code/evaluate.py --experiment_type ood-list --model_type ${MODELS} --excluded_elements_list "${GROUP_4[@]}"

# ood-list-train-iid-scaled
python code/evaluate.py --experiment_type ood-list-train-iid-scaled --model_type ${MODELS} --excluded_elements_list "${GROUP_1[@]}"
python code/evaluate.py --experiment_type ood-list-train-iid-scaled --model_type ${MODELS} --excluded_elements_list "${GROUP_2[@]}"
python code/evaluate.py --experiment_type ood-list-train-iid-scaled --model_type ${MODELS} --excluded_elements_list "${GROUP_3[@]}"
python code/evaluate.py --experiment_type ood-list-train-iid-scaled --model_type ${MODELS} --excluded_elements_list "${GROUP_4[@]}"

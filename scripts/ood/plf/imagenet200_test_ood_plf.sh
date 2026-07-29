#!/bin/bash
# sh scripts/ood/react/imagenet200_test_ood_react.sh
export CUDA_VISIBLE_DEVICES=0

############################################
# alternatively, we recommend using the
# new unified, easy-to-use evaluator with
# the example script scripts/eval_ood.py
# especially if you want to get results from
# multiple runs

# ood
python scripts/eval_ood.py \
    --id-data imagenet200 \
    --root ~/workspace/OpenOOD/outputs/plf/imagenet200_resnet18_224x224_base_e90_lr0.1_default  \
    --postprocessor plf \
    --save-score --save-csv  2>&1 | tee ~/workspace/OpenOOD/outputs/plf/imagenet200_resnet18_224x224_base_e90_lr0.1_default/eval_results_2.log

# full-spectrum ood
# python scripts/eval_ood.py \
#     --id-data imagenet200 \
#     --root ~/workspace/OpenOOD/outputs/plf/imagenet200_resnet18_224x224_base_e90_lr0.1_default \
#     --postprocessor plf \
#     --save-score --save-csv --fsood 2>&1 | tee ~/workspace/OpenOOD/outputs/plf/imagenet200_resnet18_224x224_base_e90_lr0.1_default/eval_results.log

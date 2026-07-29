#!/bin/bash
# sh scripts/ood/react/imagenet_test_ood_react.sh
export CUDA_VISIBLE_DEVICES=3

############################################
# we recommend using the
# new unified, easy-to-use evaluator with
# the example script scripts/eval_ood_imagenet.py

# available architectures:
# resnet50, swin-t, vit-b-16
# ood
# python scripts/eval_ood_imagenet.py \
#    --tvs-pretrained \
#    --arch resnet50 \
#    --postprocessor react \
#    --save-score --save-csv #--fsood

# full-spectrum ood
python scripts/eval_ood_imagenet.py \
   --tvs-pretrained \
   --arch resnet50 \
   --postprocessor plf \
   --save-score --save-csv  2>&1 | tee ~/workspace/OpenOOD/outputs/plf/imagenet/eval_results_2.log

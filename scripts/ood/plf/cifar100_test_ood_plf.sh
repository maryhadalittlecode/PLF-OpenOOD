export CUDA_VISIBLE_DEVICES=1
############################################
# alternatively, we recommend using the
# new unified, easy-to-use evaluator with
# the example script scripts/eval_ood.py
# especially if you want to get results from
# multiple runs
python scripts/eval_ood.py \
   --id-data cifar100 \
   --root ~/workspace/OpenOOD/outputs/plf/cifar100_resnet18_32x32_base_e100_lr0.1_default \
   --postprocessor plf \
   --save-score --save-csv 2>&1 | tee  ~/workspace/OpenOOD/outputs/plf/cifar100_resnet18_32x32_base_e100_lr0.1_default/eval_results_2.log

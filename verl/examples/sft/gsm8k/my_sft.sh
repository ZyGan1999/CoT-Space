set -x

# if [ "$#" -lt 2 ]; then
#     echo "Usage: run_gemma_7b.sh <nproc_per_node> <save_path> [other_configs...]"
#     exit 1
# fi

nproc_per_node=8
save_path=$HOME/checkpoint/verl_sft

# Shift the arguments so $@ refers to the rest
shift 2

PYTHONPATH=/home/yihao.yi/.conda/envs/verl/bin/python3.10 torchrun --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys=['question'] \
    data.response_dict_keys=['answer'] \
    data.micro_batch_size_per_gpu=4 \
    model.partial_pretrain=/data/oss_bucket_0/yihao/model/hf/Qwen_Qwen3-0.6B \
    model.fsdp_config.model_dtype=fp16 \
    trainer.default_local_dir=$save_path \
    trainer.project_name=gsm8k-sft \
    trainer.experiment_name=gsm8k-sft-qwen3-0.6B \
    trainer.total_epochs=4 \
    trainer.logger='["console"]' \
    trainer.resume_mode=disable $@

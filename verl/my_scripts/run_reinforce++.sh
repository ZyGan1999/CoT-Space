

# set -x
set -x

declare -A model_path_dict

model_path_dict['qwen2.5-7b']="Qwen_Qwen2.5-7B"

data_file_dir='data'
val_files='["data/gsm8k/test.parquet","data/math/test.parquet"]'
checkpoint_save_path='checkpoints'
project_name='cot-space'

model_name=qwen2.5-7b

dataset_name=math

algo_name=reinforce_plus_plus
script_name=my_scripts/GRPO.sh
train_file=${data_file_dir}/${dataset_name}/train.parquet
max_prompt_length=1024
max_response_length=2048

bash ${script_name} ${train_file} \
                            ${model_path_dict[${model_name}]} \
                            ${project_name} \
                            ${model_name}_${dataset_name}_${algo_name} \
                            ${algo_name} \
                            ${max_prompt_length} \
                            ${max_response_length} \
                            ${checkpoint_save_path} \
                            ${val_files}
wait


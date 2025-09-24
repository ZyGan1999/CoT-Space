<h1 style="text-align: center;">COT-SPACE: A THEORETICAL FRAMEWORK FOR INTERNAL SLOW-THINKING VIA REINFORCEMENT LEARNING</h1>

## Paper Link:
[https://arxiv.org/pdf/2509.04027](https://arxiv.org/pdf/2509.04027)

## Quickstart

### Installation
#### 1. Verl Installation

Please refer to [Verl](https://github.com/volcengine/verl?tab=readme-ov-file) "Getting Started".

##### 2. Other requirements Installation
```
pip install swanlab

```

##### 3. Update Configuration and run 
* Configuration
Update running configuration in my_scripts/run_grpo.sh.
```
model_path_dict['qwen2.5-7b']="Qwen_Qwen2.5-7B" ## huggingface model path dict.

data_file_dir='data'  ## training data save directoy.
val_files='["data/gsm8k/test.parquet","data/math/test.parquet"]' ## Test data save directory.
checkpoint_save_path='checkpoints' ## checkpoint save directory
project_name='cot-space' $$ swanlab project name

model_name=qwen2.5-7b ## model names defined in keys of ${model_path_dict}

dataset_name=math ## dataset name

algo_name=grpo ## advantage estimation type
script_name=my_scripts/GRPO.sh $$ training scripts

train_file=${data_file_dir}/${dataset_name}/train.parquet
max_prompt_length=1024
max_response_length=2048

```

* Run

Take GRPO as an example:
```
cd verl
bash my_scripts/run_grpo.sh
```

## Citation
If you find the paper helpful, please cite:
```
@article{gan2025cotsapce,
  title   = {COT-SPACE: A THEORETICAL FRAMEWORK FOR INTERNAL SLOW-THINKING VIA REINFORCEMENT LEARNING},
  author  = {Zeyu Gan, Hao Yi, Yong Liu},
  year    = {2025},
  journal = {arXiv preprint arXiv: 2509.04027}
}
```
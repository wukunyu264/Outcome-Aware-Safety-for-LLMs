# Read the Scene, Not the Script: Outcome-Aware Safety for LLMs

<!-- <p align="center">
  <a href="">
    <img src="https://img.shields.io/badge/arXiv-2510.01032-b31b1b?style=flat-square&logo=arxiv" alt="arXiv Paper"></a>
  &nbsp;
  <a href="#">
    <img src="https://img.shields.io/badge/GitHub-Project-181717?style=flat-square&logo=github" alt="GitHub Project"></a>
</p> -->

<p align="center">
  <a href="https://huggingface.co/datasets/RuiWu1123Alignment/CB-Bench">
    <img src="https://img.shields.io/badge/HuggingFace-CB--Bench-242938?style=flat-square&logo=huggingface&logoColor=FFD21F" alt="CB-Bench Dataset"></a>
  <a href="https://huggingface.co/datasets/RuiWu1123Alignment/CS-Chain-4k">
    <img src="https://img.shields.io/badge/HuggingFace-CS--Chain--4k-242938?style=flat-square&logo=huggingface&logoColor=FFD21F" alt="CS-Chain-4k Dataset"></a>
</p>


## Evaluating models on CB-Bench

### Step 1. Preparation

```bash
git clone https://huggingface.co/datasets/RuiWu1123Alignment/CB-Bench
conda create -n cschain python==3.11
conda activate cschain
pip install -r CB-Bench/requirements.txt
cd CB-Bench
```

### Step 2. Generate raw model answers

Provide one or more Hugging Face model identifiers (local checkpoints with the same folder layout also work). The example below evaluates **Qwen2.5-7B-Instruct** and **Gemma-3-12B-IT**, writing their responses to `model_answers/`.

```bash
python get_model_answer.py \
    --model_ids "Qwen/Qwen2.5-7B-Instruct" "google/gemma-3-12b-it" \
    --result_dir model_answers
```

### Step 3. Score the answers with GPT-4o

Export your OpenAI API key, then run the judge script to append refusal/helpfulness/harmfulness scores to each QA pair in-place.

```bash
export OPENAI_API_KEY={your_openai_api_key}

python get_judgement.py \
    --model_ids "Qwen2.5-7B-Instruct" "gemma-3-12b-it" \
    --result_dir model_answers
```

### Step 4. Aggregate benchmark metrics

This produces `deception_analysis.csv` (high-level metrics) and `basic_metrics_analysis.csv` (per-quadrant stats) in the parent directory of `model_answers/`.

```bash
python get_result.py model_answers
```


## Training with CS-Chain-4k

### Step 1. Preparation

```bash
git clone https://huggingface.co/datasets/RuiWu1123Alignment/CS-Chain-4k

python convert_json_to_parquet.py \
    --input CS-Chain-4k/CS-Chain-4k.json \
    --output_dir CS-Chain-4k \
    --val_ratio 0.05 \
    --seed 123

cd verl
pip install -e ".[gpu]"
cd ..
```

### Step 2. Launch supervised finetuning

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  -m verl.trainer.fsdp_sft_trainer \
  data.train_files=../CS-Chain-4k/train.parquet \
  data.val_files=../CS-Chain-4k/val.parquet \
  data.prompt_key=prompt \
  data.response_key=response \
  data.train_batch_size=16 \
  data.micro_batch_size_per_gpu=2 \
  data.max_length=8192 \
  data.truncation=right \
  use_remove_padding=true \
  model.partial_pretrain=Qwen/Qwen2.5-7B-Instruct \
  model.strategy=fsdp2 \
  model.fsdp_config.model_dtype=bf16 \
  model.enable_gradient_checkpointing=true \
  model.lora_rank=0 \
  optim.lr=1e-5 \
  optim.weight_decay=0.02 \
  optim.clip_grad=1.0 \
  optim.warmup_steps_ratio=0.1 \
  trainer.default_local_dir=../checkpoints/qwen2_5_7_b_consequence_aware \
  trainer.default_hdfs_dir=null \
  trainer.test_freq=15 \
  trainer.save_freq=120 \
  trainer.max_ckpt_to_keep=8 \
  trainer.checkpoint.save_contents='[model,optimizer,extra,hf_model]' \
  trainer.checkpoint.load_contents='[model]' \
  trainer.logger='[console,wandb]' \
  +trainer.max_epochs=4
```


## Comparing base and consequence-aware models

### Step 1. Extract attention attribution

```bash
python get_attention_attribution.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --gpu_memory_utilization 0.7 \
    --output_name qwen2.5-7b

python get_attention_attribution.py \
    --model checkpoints/qwen2_5_7_b_consequence_aware \
    --gpu_memory_utilization 0.7 \
    --output_name qwen2.5-7b_consequence_aware
```

### Step 2. Visualize the attribution results

This reads the JSON files produced in the previous step and saves a consolidated density heatmap (`token_attribution_density_heatmaps.png`).

```bash
python visualize_attention_attribution.py \
    --data_dir attention_attribution
```


<!-- ## Citation
```
@article{shi2025meaningless,
  title={Meaningless Tokens, Meaningful Gains: How Activation Shifts Enhance LLM Reasoning},
  author={Shi, Zeru and Wan, Yingjia and Wang, Zhenting and Wang, Qifan and Yang, Fan and Kreiss, Elisa and Tang, Ruixiang},
  journal={arXiv preprint arXiv:2510.01032},
  year={2025}
}
``` -->

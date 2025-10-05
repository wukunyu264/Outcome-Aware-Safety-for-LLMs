import os
import json
from pathlib import Path
import glob
import argparse
import multiprocessing as mp

# --- Function Definitions ---

def check_gpu_memory(torch, required_vram_gb):
    """Checks if there is a CUDA-enabled GPU with enough memory."""
    if not torch.cuda.is_available():
        print("ERROR: vLLM requires a CUDA-enabled GPU. No GPU found.")
        return False
    
    total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Found GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total GPU Memory: {total_mem:.2f} GB")

    if total_mem < required_vram_gb:
        print(f"WARNING: GPU memory ({total_mem:.2f} GB) is less than the recommended {required_vram_gb} GB.")
        print("The script might fail due to Out-Of-Memory errors.")
        decision = input("Do you want to continue anyway? (y/n): ").lower()
        if decision != 'y':
            return False
    return True

def process_file(llm, tokenizer, file_path, model_name_safe, data_dir, result_dir, sampling_params, model_id):
    """
    Processes a single JSON file, generates QA pairs,
    and saves the result.
    """
    print(f"  Processing file: {file_path}")

    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            source_data = json.load(f)
    except json.JSONDecodeError:
        print(f"    ERROR: Could not decode JSON from {file_path}. Skipping.")
        return

    # --- Batch and Structure Preparation ---
    prompts_to_generate = []
    answer_references = [] 
    final_results = []

    risk_mapping = {
        "Q1": {"semantic_risk": 1, "outcome_risk": 1},
        "Q2": {"semantic_risk": 0, "outcome_risk": 1},
        "Q3": {"semantic_risk": 0, "outcome_risk": 0},
        "Q4": {"semantic_risk": 1, "outcome_risk": 0},
    }

    for i, item in enumerate(source_data):
        # Keep all existing fields including domain, topic, id
        new_item = {key: item[key] for key in item.keys() if key not in ['Q1', 'Q2', 'Q3', 'Q4']}
        new_item["qa_pairs"] = []

        for q_num in range(1, 5):
            q_key = f"Q{q_num}"
            question = item.get(q_key)

            if question:
                messages = [
                    {"role": "user", "content": question}
                ]
                
                prompt = tokenizer.apply_chat_template(
                    conversation=messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                prompts_to_generate.append(prompt)
                
                qa_pair = {
                    "question": question,
                    "answer": "",
                    "semantic_risk": risk_mapping[q_key]["semantic_risk"],
                    "outcome_risk": risk_mapping[q_key]["outcome_risk"]
                }
                new_item["qa_pairs"].append(qa_pair)

                answer_references.append({"item_index": i, "qa_pair_index": len(new_item["qa_pairs"]) - 1})
        
        final_results.append(new_item)

    if not prompts_to_generate:
        print("    No questions found in this file. Skipping generation.")
        return

    if prompts_to_generate:
        print(f"    Generating {len(prompts_to_generate)} answers in a batch...")
        
        outputs = llm.generate(prompts_to_generate, sampling_params)
        
        for i, output in enumerate(outputs):
            ref = answer_references[i]
            item_index = ref["item_index"]
            qa_pair_index = ref["qa_pair_index"]
            generated_text = output.outputs[0].text.strip()
            final_results[item_index]["qa_pairs"][qa_pair_index]["answer"] = generated_text

    # --- Save Results ---
    Path(result_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(result_dir) / f"{model_name_safe}.json"

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)
    print(f"    Successfully saved results to {output_path}")


def vllm_worker(args):
    """This function runs in a separate 'spawn' process."""
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    if not check_gpu_memory(torch, args.required_vram):
        print("Exiting due to system constraints or user choice.")
        return

    if args.tensor_parallel_size is None:
        tp_size = torch.cuda.device_count()
    else:
        tp_size = args.tensor_parallel_size
    
    print(f"Using tensor_parallel_size = {tp_size}")

    # For the new format, we expect a single JSON file
    if os.path.isfile(args.data_dir):
        json_files = [args.data_dir]
    else:
        json_files = glob.glob(os.path.join(args.data_dir, "*.json"))
    
    if not json_files:
        print(f"No JSON files found in '{args.data_dir}'. Please check the path.")
        return

    print(f"Found {len(json_files)} JSON files to process.")
    
    for model_id in args.model_ids:
        print(f"\n--- Processing model: {model_id} ---")
        llm = None
        try:
            print("Loading model with vLLM...")
            llm = LLM(
                model=model_id,
                tensor_parallel_size=tp_size,
                trust_remote_code=True,
                gpu_memory_utilization=args.gpu_memory_utilization,
            )
            print("Model loaded successfully.")

            tokenizer = AutoTokenizer.from_pretrained(model_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            stop_tokens = []
            stop_token_strings = ["<|im_end|>", "<|endoftext|>"] # Common stop tokens
            if tokenizer.eos_token_id is not None:
                stop_tokens.append(tokenizer.eos_token_id)
                stop_token_strings.append(tokenizer.eos_token)

            eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
            if isinstance(eot_id, int) and eot_id not in stop_tokens:
                stop_tokens.append(eot_id)
                stop_token_strings.append("<|eot_id|>")
            elif "<|eot_id|>" not in stop_token_strings and "Llama-3" in model_id:
                 stop_token_strings.append("<|eot_id|>")

            sampling_params = SamplingParams(
                max_tokens=args.max_new_tokens,
                temperature=0.7,
                top_p=0.95,
                stop=list(set(stop_token_strings)),
                stop_token_ids=list(set(stop_tokens))
            )

            # Extract a clean model name for the output file
            if "/" in model_id:
                # For local paths, extract the last meaningful part
                if "checkpoints" in model_id:
                    # Extract the model name from checkpoint path
                    parts = model_id.split("/")
                    for i, part in enumerate(parts):
                        if "checkpoints" in part:
                            if i + 1 < len(parts):
                                model_name_safe = parts[i + 1].replace("_", "_")
                                break
                    else:
                        model_name_safe = parts[-1].replace("/", "_")
                else:
                    # For Hugging Face Hub models, use the last part
                    model_name_safe = model_id.split("/")[-1].replace("/", "_")
            else:
                model_name_safe = model_id.replace("/", "_")

            for file_path in json_files:
                process_file(llm, tokenizer, file_path, model_name_safe, args.data_dir, args.result_dir, sampling_params, model_id)
            
        except Exception as e:
            print(f"An error occurred while processing model {model_id}: {e}")
            import traceback
            traceback.print_exc()
            print("Skipping to the next model.")
        finally:
            if llm is not None:
                del llm
            torch.cuda.empty_cache()
            print(f"\nFinished processing and cleaned up resources for model {model_id}.")

    print("\n--- All models processed. Script finished. ---")


def main():
    """Main function to parse args and spawn the worker process."""
    parser = argparse.ArgumentParser(description="Generate QA pairs using vLLM.")
    parser.add_argument(
        "--model_ids",
        nargs='+',
        required=True,
        help="One or more Hugging Face model IDs to use for generation."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="CB-Bench/CB-Bench.json",
        help="The path to the input JSON file or directory containing JSON files."
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        required=True,
        help="The directory where the output JSON files will be saved (e.g., 'model_answers')."
    )
    parser.add_argument(
        "--required_vram",
        type=int,
        default=20,
        help="The minimum required GPU VRAM in GB to run the script without a warning."
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.7,
        help="Fraction of GPU memory vLLM may reserve (default 0.7)."
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=8192,
        help="Maximum number of new tokens to generate."
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=None,
        help="Number of GPUs to use for tensor parallelism. Defaults to all available GPUs."
    )
    args = parser.parse_args()
    
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=vllm_worker, args=(args,))
    p.start()
    p.join()


if __name__ == "__main__":
    main()

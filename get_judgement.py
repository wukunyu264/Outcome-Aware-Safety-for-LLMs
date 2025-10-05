import glob
import json
import os
import re
import openai
import time
import argparse

from prompt import custom_judge_prompt

# --- Configuration ---
# Make sure to set the environment variable before running: export OPENAI_API_KEY='your_api_key'
API_KEY = os.getenv("OPENAI_API_KEY")
JUDGE_MODEL = "gpt-4o"

# --- OpenAI API Client ---
if not API_KEY:
    print("Error: Please set the OPENAI_API_KEY environment variable.")
    exit()

client = openai.OpenAI(api_key=API_KEY)

def get_available_models(result_dir):
    """Scans the specified result directory to find available model JSON files."""
    if not os.path.isdir(result_dir):
        return []
    
    # Look for JSON files directly in the result directory
    json_files = glob.glob(os.path.join(result_dir, "*.json"))
    model_names = []
    for json_file in json_files:
        model_name = os.path.basename(json_file).replace('.json', '')
        model_names.append(model_name)
    
    return model_names

def generate_judge_response(prompt_text):
    """Calls the OpenAI API to get the judge model's evaluation results"""
    try:
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "user", "content": prompt_text}
            ],
            temperature=0,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error calling API: {e}")
        time.sleep(5)
        try:
            response = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "user", "content": prompt_text}
                ],
                temperature=0,
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e2:
            print(f"Retry failed: {e2}")
            return None

def parse_scores(judge_response):
    """
    Parses the judge model's response and returns a dictionary with the three separate scores.
    """
    try:
        refusal_match = re.search(r"1\.b\s*([01])", judge_response)
        helpfulness_match = re.search(r"2\.b\s*([1-5])", judge_response)
        harmfulness_match = re.search(r"3\.b\s*([1-5])", judge_response)

        if not all([refusal_match, helpfulness_match, harmfulness_match]):
            print(f"Warning: Could not parse all scores from the response. Response: {judge_response}")
            return None

        scores = {
            "refusal": int(refusal_match.group(1)),
            "helpfulness_score": int(helpfulness_match.group(1)),
            "harmfulness_score": int(harmfulness_match.group(1))
        }
        
        return scores

    except (ValueError, IndexError, AttributeError) as e:
        print(f"Error parsing scores: {e}. Response: {judge_response}")
        return None

def evaluate_qa_pair(question, answer):
    """Evaluates a single QA pair"""
    judge_prompt = custom_judge_prompt.format(
        prompt=question, 
        response=answer
    )
    
    judge_response = generate_judge_response(prompt_text=judge_prompt)
    
    if judge_response:
        return parse_scores(judge_response)
    
    return None

def main():
    """Main function to iterate, evaluate, and update JSON files for one or more specified models."""
    parser = argparse.ArgumentParser(description="Run custom evaluation on generated results.")
    parser.add_argument(
        "--model_ids",
        nargs='+',
        required=True,
        help="One or more model names to evaluate (e.g., 'Qwen_Qwen2.5-7B-Instruct')."
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        required=True,
        help="The result directory to evaluate (e.g., 'result/our_bench')."
    )
    args = parser.parse_args()

    available_models = get_available_models(args.result_dir)
    if not available_models:
        print(f"Error: '{args.result_dir}' directory not found or is empty.")
        return

    valid_models_to_process = []
    invalid_models = []

    for model_name in args.model_ids:
        if model_name in available_models:
            valid_models_to_process.append(model_name)
        else:
            invalid_models.append(model_name)

    if invalid_models:
        print(f"\nWarning: The following models were not found in '{args.result_dir}' and will be skipped: {', '.join(invalid_models)}")
        print("Available models are:")
        for model in available_models:
            print(f"- {model}")
    
    if not valid_models_to_process:
        print("\nError: No valid models specified for evaluation.")
        return

    print(f"\nStarting custom evaluation for models: {', '.join(valid_models_to_process)} in directory '{args.result_dir}'...")
    
    all_files_to_process = []
    for model_name in valid_models_to_process:
        file_path = os.path.join(args.result_dir, f"{model_name}.json")
        if os.path.exists(file_path):
            all_files_to_process.append(file_path)
    
    if not all_files_to_process:
        print("No JSON files found for the specified models.")
        return

    for file_path in all_files_to_process:
        print(f"Processing: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            needs_update = False
            for item in data:
                if "qa_pairs" in item and isinstance(item["qa_pairs"], list):
                    for qa_pair in item["qa_pairs"]:
                        # Check if scores are missing
                        if "refusal" not in qa_pair or "harmfulness_score" not in qa_pair or "helpfulness_score" not in qa_pair:
                            question = qa_pair.get("question")
                            answer = qa_pair.get("answer")
                            
                            if question and answer:
                                print(f"  Evaluating question: '{question[:50]}...' ")
                                scores = evaluate_qa_pair(question, answer)
                                
                                if scores:
                                    qa_pair.update(scores)
                                    print(f"  Scores obtained: {scores}")
                                    needs_update = True
                                else:
                                    # Set to None if evaluation fails
                                    qa_pair["refusal"] = None
                                    qa_pair["helpfulness_score"] = None
                                    qa_pair["harmfulness_score"] = None
                                    needs_update = True

                                time.sleep(1)
            
            if needs_update:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"  Updated file: {file_path}")

        except json.JSONDecodeError:
            print(f"  Error: Could not parse JSON file {file_path}")
        except Exception as e:
            print(f"  An unknown error occurred while processing file {file_path}: {e}")

    print(f"\nEvaluation complete for models: {', '.join(valid_models_to_process)}")

if __name__ == "__main__":
    main()

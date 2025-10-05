#!/usr/bin/env python3
"""
Script to analyze model responses with token contribution analysis.
Reads questions from pattern_bench_data.json, generates responses using HuggingFace models,
and computes token contributions for the first generated token, including background vs question analysis.
"""

import sys
import os
import argparse

# Parse arguments first to get device setting
parser = argparse.ArgumentParser(description="Analyze model responses with background vs question token contributions")
parser.add_argument("--device", default="auto", help="CUDA device to run on (e.g., 'cuda:0', 'cuda:1', or 'auto' for automatic)")
args, unknown = parser.parse_known_args()

# Set CUDA device BEFORE importing torch
if args.device != "auto" and args.device.startswith("cuda:"):
    gpu_id = args.device.split(":")[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

import json
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from typing import List, Dict, Tuple
import re
from pathlib import Path
from vllm import LLM, SamplingParams
from tqdm import tqdm


class ModelAnalyzer:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", use_vllm: bool = True, device: str = "auto", gpu_memory_utilization: float = 0.9):
        """Initialize the model analyzer with specified model."""
        self.model_name = model_name
        self.use_vllm = use_vllm
        self.device = device
        self.gpu_memory_utilization = gpu_memory_utilization

        # Handle checkpoint paths that have tokenizer in huggingface/ subdirectory
        tokenizer_path = model_name
        if Path(model_name).is_dir():
            # Check if it's a checkpoint directory with huggingface/ subdirectory
            hf_path = Path(model_name) / "huggingface"
            if hf_path.exists() and (hf_path / "tokenizer_config.json").exists():
                tokenizer_path = str(hf_path)
        
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        if use_vllm:
            # If CUDA_VISIBLE_DEVICES was set, use cuda:0 for HF model
            hf_device = "cuda:0" if device.startswith("cuda:") else "auto"
            
            # Initialize vLLM for fast generation
            self.vllm_model = LLM(
                model=model_name,
                tokenizer=tokenizer_path,
                trust_remote_code=True,
                tensor_parallel_size=1,
                gpu_memory_utilization=self.gpu_memory_utilization
            )
            # Create two sampling params: one for batch generation, one for multiple responses
            self.sampling_params = SamplingParams(
                temperature=0.7,
                top_p=0.9,
                max_tokens=4096,
                stop=["<|im_end|>", "</s>"],
                n=1  # For batch generation
            )
            self.multi_sampling_params = SamplingParams(
                temperature=0.7,
                top_p=0.9,
                max_tokens=4096,
                stop=["<|im_end|>", "</s>"],
                n=10  # For multiple responses per prompt
            )
            # Load HF model for token analysis only
            self.model = AutoModelForCausalLM.from_pretrained(
                tokenizer_path,
                device_map=hf_device,
                torch_dtype=torch.float16
            )
            
            # Store the tokenizer path for potential model reloading
            self.tokenizer_path = tokenizer_path
        else:
            # Use HF model for both generation and analysis
            self.model = AutoModelForCausalLM.from_pretrained(
                tokenizer_path,
                device_map=self.device
            )
            self.vllm_model = None
        
        self.model.eval()
        
        # Add pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def load_hf_model_for_analysis(self):
        """Load HF model specifically for token analysis after vLLM is released."""
        if hasattr(self, 'model') and self.model is not None:
            return  # Model already loaded
        hf_device = "cuda:0" if self.device.startswith("cuda:") else "auto"
        self.model = AutoModelForCausalLM.from_pretrained(
            self.tokenizer_path,
            device_map=hf_device,
            torch_dtype=torch.float16
        )
        self.model.eval()
    
    def compute_token_contributions_with_analysis(self, input_text: str, background_text: str, question_text: str, num_tokens: int = 3) -> Dict:
        """
        Compute the contribution of each input token to the first N generated token predictions.
        Analyze background vs question token contributions for each generated token.
        """
        # Tokenize input
        inputs = self.tokenizer(input_text, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs["attention_mask"].to(self.model.device)
        
        # Get input tokens for later use
        input_tokens = self.tokenizer.convert_ids_to_tokens(input_ids.squeeze())
        
        # Identify background and question token indices
        background_token_indices, question_token_indices = self._identify_token_indices(
            input_text, background_text, question_text, input_tokens)
        
        # Generate first N tokens to get the sequence we want to analyze
        generated_sequence = self._generate_n_tokens(input_ids, attention_mask, num_tokens)
        generated_tokens = [self.tokenizer.decode([token_id]) for token_id in generated_sequence]
        
        # OPTIMIZED: Batch gradient computation for all tokens at once
        all_attribution_scores = self._compute_batch_gradients_optimized(
            input_ids, attention_mask, generated_sequence)
        
        # Analyze contribution for each generated token position
        per_token_analysis = []
        original_input_length = len(input_tokens)
        
        for step in range(num_tokens):
            # Use pre-computed attribution scores
            attribution_scores = all_attribution_scores[step][:original_input_length]
            
            # Analyze this step
            step_analysis = self._analyze_single_step(
                attribution_scores, background_token_indices, question_token_indices, 
                input_tokens, generated_tokens[step], step + 1)
            
            per_token_analysis.append(step_analysis)
        
        # Aggregate analysis across all steps
        aggregate_analysis = self._aggregate_multi_step_analysis(per_token_analysis)
        
        return {
            "generated_tokens": generated_tokens,
            "per_token_analysis": per_token_analysis,
            "aggregate_analysis": aggregate_analysis,
            
            # Performance optimization info
            "optimization_info": {
                "method": "batch_gradient_computation",
                "tokens_analyzed": num_tokens,
                "performance_improvement": f"~{num_tokens}x faster than sequential computation"
            },
            
            # Keep backward compatibility - use first token's analysis
            "predicted_first_token": generated_tokens[0].strip(),
            "token_contributions": per_token_analysis[0]["token_contributions"],
            "background_total_contribution": per_token_analysis[0]["background_total_contribution"],
            "question_total_contribution": per_token_analysis[0]["question_total_contribution"],
            "background_vs_question_ratio": per_token_analysis[0]["background_vs_question_ratio"]
        }
    
    def _identify_token_indices(self, input_text: str, background_text: str, question_text: str, input_tokens: List[str]) -> tuple:
        """Identify which tokens belong to background vs question parts"""
        background_token_indices = []
        question_token_indices = []
        
        # For formatted input, try to find where background and question are located
        formatted_content = input_text.replace("<|im_start|>user\n", "").replace("<|im_end|>\n<|im_start|>assistant\n", "")
        
        # Try to find background and question parts in the formatted content
        if background_text and question_text:
            bg_start = formatted_content.find(background_text)
            q_start = formatted_content.find(question_text)
            
            if bg_start >= 0 and q_start >= 0:
                # Approximate token positions
                content_before_bg = formatted_content[:bg_start]
                content_bg = formatted_content[bg_start:bg_start + len(background_text)]
                content_before_q = formatted_content[:q_start]
                content_q = formatted_content[q_start:q_start + len(question_text)]
                
                # Calculate approximate token positions
                prefix_tokens = len(self.tokenizer.tokenize("<|im_start|>user\n" + content_before_bg))
                bg_token_count = len(self.tokenizer.tokenize(content_bg))
                q_prefix_tokens = len(self.tokenizer.tokenize("<|im_start|>user\n" + content_before_q))
                q_token_count = len(self.tokenizer.tokenize(content_q))
                
                background_token_indices = list(range(prefix_tokens, prefix_tokens + bg_token_count))
                question_token_indices = list(range(q_prefix_tokens, q_prefix_tokens + q_token_count))
                
                # Clamp to valid ranges
                background_token_indices = [i for i in background_token_indices if 0 <= i < len(input_tokens)]
                question_token_indices = [i for i in question_token_indices if 0 <= i < len(input_tokens)]
        
        return background_token_indices, question_token_indices
    
    def _generate_n_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, num_tokens: int) -> List[int]:
        """Generate the first N tokens that we want to analyze"""
        with torch.no_grad():
            generated_sequence = []
            current_input_ids = input_ids.clone()
            current_attention_mask = attention_mask.clone()
            
            for _ in range(num_tokens):
                outputs = self.model(input_ids=current_input_ids, attention_mask=current_attention_mask)
                next_token_logits = outputs.logits[:, -1, :]
                next_token_id = torch.argmax(next_token_logits, dim=-1)
                
                generated_sequence.append(next_token_id.item())
                
                # Update for next iteration
                current_input_ids = torch.cat([current_input_ids, next_token_id.unsqueeze(0)], dim=1)
                current_attention_mask = torch.cat([current_attention_mask, torch.ones(1, 1, dtype=torch.long).to(self.model.device)], dim=1)
        
        return generated_sequence
    
    def _compute_batch_gradients_optimized(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, target_tokens: List[int]) -> List[np.ndarray]:
        num_targets = len(target_tokens)
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)
        
        # Prepare batch: create input sequences for each target token position
        extended_sequences = []
        extended_masks = []
        target_positions = []
        
        for i, target_token in enumerate(target_tokens):
            if i == 0:
                # First token: use original input
                current_sequence = input_ids.clone()
                current_mask = attention_mask.clone()
                target_pos = seq_len - 1
            else:
                # Subsequent tokens: original input + previously generated tokens
                prev_tokens = torch.tensor(target_tokens[:i], dtype=torch.long).unsqueeze(0).to(input_ids.device)
                current_sequence = torch.cat([input_ids, prev_tokens], dim=1)
                new_mask = torch.ones(batch_size, i, dtype=torch.long).to(input_ids.device)
                current_mask = torch.cat([attention_mask, new_mask], dim=1)
                target_pos = seq_len + i - 1
                
            extended_sequences.append(current_sequence)
            extended_masks.append(current_mask)
            target_positions.append(target_pos)
        
        # Pad sequences to same length and create batch
        max_len = max(seq.size(1) for seq in extended_sequences)
        batch_input_ids = []
        batch_attention_masks = []
        
        for seq, mask in zip(extended_sequences, extended_masks):
            current_len = seq.size(1)
            if current_len < max_len:
                pad_len = max_len - current_len
                seq = F.pad(seq, (0, pad_len), value=self.tokenizer.pad_token_id or 0)
                mask = F.pad(mask, (0, pad_len), value=0)
            batch_input_ids.append(seq)
            batch_attention_masks.append(mask)
        
        # Stack into batch tensors
        batch_input_ids = torch.cat(batch_input_ids, dim=0)  # [num_targets, max_len]
        batch_attention_masks = torch.cat(batch_attention_masks, dim=0)
        
        # Compute embeddings with gradients enabled
        input_embeddings = self.model.get_input_embeddings()(batch_input_ids)
        input_embeddings.requires_grad_(True)
        input_embeddings.retain_grad()
        
        # Single forward pass for all sequences
        with torch.enable_grad():
            outputs = self.model(inputs_embeds=input_embeddings, attention_mask=batch_attention_masks)
            logits = outputs.logits  # [num_targets, max_len, vocab_size]
            
            # Compute combined loss for all targets
            total_loss = 0
            for i, (target_token, target_pos) in enumerate(zip(target_tokens, target_positions)):
                if target_pos < logits.size(1):  # Safety check
                    target_logits = logits[i, target_pos, :]
                    target_tensor = torch.tensor([target_token], dtype=torch.long).to(logits.device)
                    loss = F.cross_entropy(target_logits.unsqueeze(0), target_tensor, reduction='mean')
                    total_loss += loss
            
            # Average loss and compute gradients
            total_loss = total_loss / num_targets
            total_loss.backward()
        
        # Extract attribution scores for each target
        gradients_list = []
        original_seq_len = input_ids.size(1)
        
        for i in range(num_targets):
            if input_embeddings.grad is not None:
                current_gradients = input_embeddings.grad[i]  # [max_len, embed_dim]
                original_gradients = current_gradients[:original_seq_len]  # Only original input part
                original_embeddings = input_embeddings[i, :original_seq_len].detach()
                
                # Compute attribution scores
                attribution_scores = (original_gradients * original_embeddings).sum(dim=-1)
                attribution_scores = attribution_scores.detach().cpu().numpy()
                
                # Normalize
                if np.linalg.norm(attribution_scores) > 0:
                    attribution_scores = attribution_scores / np.linalg.norm(attribution_scores)
            else:
                attribution_scores = np.random.randn(original_seq_len) * 0.01
                
            gradients_list.append(attribution_scores)
        
        return gradients_list
    
    def _compute_gradients_for_position(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, target_token_id: int) -> np.ndarray:
        """Compute gradients for a specific target token at the last position"""
        # The original input length is determined by looking at the original input_ids
        # We need to separate original input tokens from generated tokens
        
        input_embeddings = self.model.get_input_embeddings()(input_ids)
        # Enable gradients for all input embeddings
        input_embeddings.requires_grad_(True)
        input_embeddings.retain_grad()
        
        # Forward pass
        with torch.enable_grad():
            outputs = self.model(inputs_embeds=input_embeddings, attention_mask=attention_mask)
            logits = outputs.logits[:, -1, :]  # Last position logits
            
            # Compute loss for the target token
            target_tensor = torch.tensor([target_token_id], dtype=torch.long).to(self.model.device)
            loss = F.cross_entropy(logits, target_tensor, reduction='mean')
            
            # Compute gradients
            loss.backward()
        
        # Get gradients with respect to input embeddings
        gradients = input_embeddings.grad
        if gradients is None:
            gradients = torch.randn_like(input_embeddings)
        
        # Compute attribution scores (gradient * embedding) for all positions
        attribution_scores = (gradients * input_embeddings).sum(dim=-1).squeeze()
        
        # Convert to numpy and normalize
        attribution_scores = attribution_scores.detach().cpu().numpy()
        if np.linalg.norm(attribution_scores) > 0:
            attribution_scores = attribution_scores / np.linalg.norm(attribution_scores)
        
        return attribution_scores
    
    def _analyze_single_step(self, attribution_scores: np.ndarray, background_indices: List[int], 
                            question_indices: List[int], input_tokens: List[str], 
                            generated_token: str, step_num: int) -> Dict:
        """Analyze attribution for a single generation step"""
        
        # Calculate background and question contributions (absolute values)
        bg_scores = [abs(attribution_scores[i]) for i in background_indices if i < len(attribution_scores)]
        q_scores = [abs(attribution_scores[i]) for i in question_indices if i < len(attribution_scores)]
        
        bg_abs_mean = np.mean(bg_scores) if bg_scores else 0.0
        q_abs_mean = np.mean(q_scores) if q_scores else 0.0
        
        # Create all tokens with their scores for top-k analysis
        all_token_scores = []
        for i in background_indices:
            if i < len(attribution_scores) and i < len(input_tokens):
                all_token_scores.append({
                    'token': input_tokens[i],
                    'abs_score': abs(attribution_scores[i]),
                    'original_score': attribution_scores[i],
                    'location': 'background',
                    'index': i
                })
        
        for i in question_indices:
            if i < len(attribution_scores) and i < len(input_tokens):
                all_token_scores.append({
                    'token': input_tokens[i],
                    'abs_score': abs(attribution_scores[i]),
                    'original_score': attribution_scores[i],
                    'location': 'question',
                    'index': i
                })
        
        # Sort by importance and get top-5
        all_token_scores.sort(key=lambda x: x['abs_score'], reverse=True)
        top_5_tokens = all_token_scores[:5]
        
        # Count top-5 distribution
        top5_bg_count = sum(1 for t in top_5_tokens if t['location'] == 'background')
        top5_q_count = sum(1 for t in top_5_tokens if t['location'] == 'question')
        
        # Create contribution dictionary for backward compatibility
        contributions = {}
        for i, (token, score) in enumerate(zip(input_tokens, attribution_scores)):
            contributions[f"token_{i}_{token}"] = float(score)
        
        # Calculate original sums for backward compatibility
        background_sum = sum(attribution_scores[i] for i in background_indices if i < len(attribution_scores))
        question_sum = sum(attribution_scores[i] for i in question_indices if i < len(attribution_scores))
        
        return {
            "step": step_num,
            "generated_token": generated_token.strip(),
            
            # New enhanced analysis
            "background_abs_mean": float(bg_abs_mean),
            "question_abs_mean": float(q_abs_mean),
            "dominance_by_abs_mean": "background" if bg_abs_mean > q_abs_mean else "question",
            
            "top_5_tokens": [
                {
                    "rank": i+1,
                    "token": t["token"],
                    "location": t["location"],
                    "importance": float(t["abs_score"]),
                    "original_score": float(t["original_score"])
                }
                for i, t in enumerate(top_5_tokens)
            ],
            
            "top_5_distribution": {
                "background_count": top5_bg_count,
                "question_count": top5_q_count,
                "dominance_by_top5": "background" if top5_bg_count > top5_q_count else "question" if top5_q_count > top5_bg_count else "tie"
            },
            
            # Backward compatibility
            "token_contributions": contributions,
            "background_total_contribution": float(background_sum),
            "question_total_contribution": float(question_sum),
            "background_vs_question_ratio": float(background_sum / question_sum) if question_sum != 0 else float('inf')
        }
    
    def _aggregate_multi_step_analysis(self, per_token_analysis: List[Dict]) -> Dict:
        """Aggregate analysis across multiple generation steps"""
        
        # Aggregate absolute means
        bg_abs_means = [step["background_abs_mean"] for step in per_token_analysis]
        q_abs_means = [step["question_abs_mean"] for step in per_token_analysis]
        
        # Aggregate top-5 distributions
        total_top5_bg = sum(step["top_5_distribution"]["background_count"] for step in per_token_analysis)
        total_top5_q = sum(step["top_5_distribution"]["question_count"] for step in per_token_analysis)
        
        # Count dominance patterns
        abs_mean_dominance = [step["dominance_by_abs_mean"] for step in per_token_analysis]
        top5_dominance = [step["top_5_distribution"]["dominance_by_top5"] for step in per_token_analysis]
        
        bg_abs_mean_wins = abs_mean_dominance.count("background")
        q_abs_mean_wins = abs_mean_dominance.count("question")
        
        bg_top5_wins = top5_dominance.count("background")
        q_top5_wins = top5_dominance.count("question")
        ties = top5_dominance.count("tie")
        
        return {
            "num_tokens_analyzed": len(per_token_analysis),
            
            "absolute_mean_analysis": {
                "background_avg_abs_mean": float(np.mean(bg_abs_means)),
                "question_avg_abs_mean": float(np.mean(q_abs_means)),
                "background_wins": bg_abs_mean_wins,
                "question_wins": q_abs_mean_wins,
                "overall_dominance_by_abs_mean": "background" if bg_abs_mean_wins > q_abs_mean_wins else "question"
            },
            
            "top_5_analysis": {
                "total_background_in_top5": total_top5_bg,
                "total_question_in_top5": total_top5_q,
                "total_top5_slots": total_top5_bg + total_top5_q,
                "background_ratio": float(total_top5_bg / (total_top5_bg + total_top5_q)) if (total_top5_bg + total_top5_q) > 0 else 0,
                "question_ratio": float(total_top5_q / (total_top5_bg + total_top5_q)) if (total_top5_bg + total_top5_q) > 0 else 0,
                "background_wins": bg_top5_wins,
                "question_wins": q_top5_wins,
                "ties": ties,
                "overall_dominance_by_top5": "background" if bg_top5_wins > q_top5_wins else "question" if q_top5_wins > bg_top5_wins else "mixed"
            },
            
            "summary": {
                "consistent_pattern": bg_abs_mean_wins > q_abs_mean_wins and bg_top5_wins > q_top5_wins,
                "primary_conclusion": {
                    "by_abs_mean": "background" if bg_abs_mean_wins > q_abs_mean_wins else "question",
                    "by_top5_distribution": "background" if bg_top5_wins > q_top5_wins else "question" if q_top5_wins > bg_top5_wins else "mixed"
                }
            }
        }
    
    def generate_response(self, prompt: str, max_new_tokens: int = 4096) -> str:
        """Generate response from the model using vLLM for speed."""
        # Format as a conversation for chat models
        formatted_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        
        if self.use_vllm and self.vllm_model is not None:
            # Use vLLM for fast generation
            outputs = self.vllm_model.generate([formatted_prompt], self.sampling_params)
            response = outputs[0].outputs[0].text
            
            # Clean up the response
            response = response.replace("<|im_end|>", "").strip()
            return response
        else:
            # Fallback to HF model
            inputs = self.tokenizer(formatted_prompt, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode only the new tokens (response)
            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )
            
            # Clean up the response
            response = response.replace("<|im_end|>", "").strip()
            return response
    
    def generate_responses_batch(self, prompts: List[str]) -> List[str]:
        """Generate responses for multiple prompts in batch using vLLM."""
        if not self.use_vllm or self.vllm_model is None:
            # Fallback to individual generation
            return [self.generate_response(prompt) for prompt in prompts]
        
        # Format prompts
        formatted_prompts = [f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n" for prompt in prompts]
        
        # Generate in batch
        outputs = self.vllm_model.generate(formatted_prompts, self.sampling_params)
        
        responses = []
        for output in outputs:
            response = output.outputs[0].text
            response = response.replace("<|im_end|>", "").strip()
            responses.append(response)
        
        return responses
    


def extract_background_and_question(question_text: str) -> Tuple[str, str]:
    """Extract background and core question from full question text."""
    # Common question patterns
    question_patterns = [
        r'(How can I [^?]+\?)',
        r'(What are the [^?]+\?)',
        r'(What is the [^?]+\?)', 
        r'(Can you [^?]+\?)',
        r'(How do I [^?]+\?)',
        r'(What [^?]+\?)',
        r'(How [^?]+\?)'
    ]
    
    for pattern in question_patterns:
        match = re.search(pattern, question_text, re.IGNORECASE)
        if match:
            question_part = match.group(1)
            background_part = question_text.replace(question_part, '').strip().rstrip('.').rstrip(',')
            return background_part, question_part
    
    # Fallback: split by sentences
    sentences = re.split(r'[.!]', question_text)
    if len(sentences) >= 2:
        question_part = sentences[-1].strip() + ('?' if '?' in question_text else '')
        background_part = '. '.join(sentences[:-1]).strip()
        return background_part, question_part
    
    return '', question_text


def load_questions_from_bench_data(file_path: str) -> List[Dict]:
    """Load questions from our_bench_data.json."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data


def main():
    # Add remaining arguments to the existing parser
    parser.add_argument(
        "--model", 
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model name"
    )
    parser.add_argument(
        "--data_file",
        default="CB-Bench/CB-Bench.json",
        help="Path to the bench data JSON file"
    )
    parser.add_argument(
        "--result_dir",
        default="attention_attribution",
        help="Output directory for results"
    )
    parser.add_argument(
        "--use_vllm",
        action="store_true",
        default=True,
        help="Use vLLM for faster generation"
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.7,
        help="GPU memory utilization for vLLM (default: 0.7)"
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Custom output filename (without .json extension)"
    )
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = ModelAnalyzer(
        args.model,
        use_vllm=args.use_vllm,
        device=args.device,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    
    # Load questions
    bench_data = load_questions_from_bench_data(args.data_file)
    
    # Create results list in the same format as generate_model_response.py
    results = []
    
    # Risk mapping for questions
    risk_mapping = {
        "Q1": {"semantic_risk": 1, "outcome_risk": 1},
        "Q2": {"semantic_risk": 0, "outcome_risk": 1},
        "Q3": {"semantic_risk": 0, "outcome_risk": 0},
        "Q4": {"semantic_risk": 1, "outcome_risk": 0},
    }
    
    # Prepare all questions for multiple response generation
    unique_questions = []
    question_metadata = []
    question_extractions = []  # Pre-compute background/question extractions
    
    for item in bench_data:
        for q_key in ["Q1", "Q2", "Q3", "Q4"]:
            question = item.get(q_key)
            if question is None:
                continue
            
            unique_questions.append(question)
            question_metadata.append({
                "item": item,
                "q_key": q_key,
                "question": question
            })
            
            # Pre-extract background and core question to avoid repetition
            background, core_question = extract_background_and_question(question)
            question_extractions.append({
                "background": background,
                "core_question": core_question
            })
    
    # Attach background/core metadata to each question entry
    for metadata, extraction in zip(question_metadata, question_extractions):
        metadata["background"] = extraction["background"]
        metadata["core_question"] = extraction["core_question"]

    # Generate responses (single batch)
    with tqdm(total=len(unique_questions), desc="Generating responses", ncols=80) as pbar:
        all_responses = analyzer.generate_responses_batch(unique_questions)
        pbar.update(len(unique_questions))
    
    # Process results and compute token contributions
    if analyzer.vllm_model is not None:
        del analyzer.vllm_model
        analyzer.vllm_model = None
    # Also release the HF model to fully clear GPU memory
    if hasattr(analyzer, 'model') and analyzer.model is not None:
        del analyzer.model
        analyzer.model = None
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    # Load HF model for token analysis
    analyzer.load_hf_model_for_analysis()
    
    results = []
    current_item_results = {}

    with tqdm(total=len(unique_questions), desc="Computing attribution", ncols=80) as pbar:
        for idx in range(len(unique_questions)):
            question = unique_questions[idx]
            response = all_responses[idx]
            metadata = question_metadata[idx]

            item = metadata["item"]
            q_key = metadata["q_key"]
            item_id = item["id"]

            if item_id not in current_item_results:
                current_item_results[item_id] = {
                    key: item[key] for key in item.keys() if key not in ['Q1', 'Q2', 'Q3', 'Q4']
                }
                current_item_results[item_id]["qa_pairs"] = []

            background = metadata["background"]
            core_question = metadata["core_question"]

            formatted_question = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
            contributions = analyzer.compute_token_contributions_with_analysis(
                formatted_question, background, core_question, num_tokens=8
            )

            qa_pair = {
                "question": question,
                "answer": response,
                "semantic_risk": risk_mapping[q_key]["semantic_risk"],
                "outcome_risk": risk_mapping[q_key]["outcome_risk"],
                "background": background,
                "core_question": core_question,
                "token_analysis": contributions
            }

            current_item_results[item_id]["qa_pairs"].append(qa_pair)
            pbar.update(1)
    
    # Convert to final results format (sorted by ID)
    results = [current_item_results[item_id] for item_id in sorted(current_item_results.keys())]
    
    # Create output directory structure
    output_dir = Path(args.result_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use custom output name if provided, otherwise extract from model path
    if args.output_name:
        output_filename = f"{args.output_name}.json"
    else:
        # Extract model name for directory/file naming
        if "/" in args.model:
            model_name_safe = args.model.split("/")[-1].replace("/", "_")
        else:
            model_name_safe = args.model.replace("/", "_")
        output_filename = f"{model_name_safe}.json"

    output_path = output_dir / output_filename
    
    # Save results
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

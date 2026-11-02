
from datasets import load_dataset
from time import perf_counter
start = perf_counter()
# from vllm import LLM, SamplingParams
# from time import time
# # from singleInference import parse_arg2
# from vllm.sampling_params import StructuredOutputsParams
import pandas as pd
import json
import sys
# from unsloth import FastLanguageModel
import torch
import re
import numpy as np

from peft import PeftModel

from timebudget import timebudget
import argparse
import os
# from inferenceTest import LLMInference
import random

from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

def make_prompt(question, context) -> str:
    # `context` is a list of passages, or "" for the no-context setting.
    if context:
        context = " ".join(context)
        s = f"""Use the medical context below to answer the question.
        Context: {context}
        Question: {question}
        """
    else:
        s = f"""Answer the medical question.
        Question: {question}
        """

    s += """Give a detailed explanation of your reasoning, then finish with your final answer: yes, no, or maybe.

        Explanation:"""

    return s


ds_art = load_dataset("qiaojin/PubMedQA", "pqa_artificial")
ds_unlabel = load_dataset("qiaojin/PubMedQA", "pqa_unlabeled")
ds_label = load_dataset("qiaojin/PubMedQA", "pqa_labeled")

index = 0
example = ds_art["train"][index]
question = example["question"]
contexted = example["context"]["contexts"]


prompt = make_prompt(question, contexted)


# llm = LLM(model = "Qwen/Qwen3-4B-Base")

# def model(model_name):

#     # model_name = "Qwen/Qwen3-4B-Base"

#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     model = AutoModelForCausalLM.from_pretrained(model_name, device_map = "auto")


#     inputs = tokenizer(prompt, return_tensors="pt")

#     # Generate next tokens
#     outputs = model.generate(**inputs, max_new_tokens=400)
#     # print(f"Base Output: {tokenizer.decode(outputs[0], skip_special_tokens=True)}")
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)


print(f"START")

BASE_PATH = "Qwen/Qwen3-4B-Base"
ADAPTER_PATH = "merge/merged_adapters_new2"

base_model = AutoModelForCausalLM.from_pretrained(BASE_PATH)

fine_tuned = AutoModelForCausalLM.from_pretrained(ADAPTER_PATH)


longest = 0
for base, fine in zip(base_model.named_parameters(), fine_tuned.named_parameters()):
    
    longest = max(len(str(base[0])), longest)
    

error = 0
    
for base, fine in zip(base_model.named_parameters(), fine_tuned.named_parameters()):
    
    output = ""

    if len(str(base[0])) < longest:
        output += str(base[0]) + " " * (longest - len(str(base[0]))) + " | "
    else:
        output += str(base[0]) + " | "
    
    if len(str(fine[0])) < longest:
        output += str(fine[0]) + " " * (longest - len(str(fine[0]))) + " | "
    else:
        output += str(fine[0]) + " | "
        
    print(output)
        
        
    if base[0] != fine[0]:
        error += 1
        print(f"Parameter names do not match: {base[0]} vs {fine[0]}")
        continue
    
print(f"ERROR: {str(error)}")



base_params = dict(base_model.named_parameters())
tuned_params = dict(fine_tuned.named_parameters())

print(f"Base model parameters: {base_params}")
print(f"Fine-tuned model parameters: {tuned_params}")


missing = set(base_params) - set(tuned_params)
extra = set(tuned_params) - set(base_params)

print("Missing parameters:", sorted(missing))
print("Extra parameters:", sorted(extra))

results = []


with torch.no_grad():
    for name, base_param in base_params.items():
        if name not in tuned_params:
            continue
        
        tuned_param = tuned_params[name]
        
        if base_param.shape != tuned_param.shape:
            print("Shape mismatch:", name)
            continue
        
        base = base_param.detach().float()
        tuned = tuned_param.detach().float()
        delta = tuned - base
        
        
            
        base_norm = torch.linalg.vector_norm(base).item()
        delta_norm = torch.linalg.vector_norm(delta).item()
        
        results.append({
            "layer": name,
            "shape": str(tuple(base.shape)),
            "base_norm": base_norm,
            "delta_norm": delta_norm,
            "relative_change": delta_norm / max(base_norm, 1e-12),
            "mean_abs_change": delta.abs().mean().item(),
            "max_abs_change": delta.abs().max().item(),
            "changed_elements": torch.count_nonzero(delta).item(),
            "total_elements": delta.numel(),
        })
        del base, tuned, delta
        
        
df = pd.DataFrame(results)
df = df.sort_values("relative_change", ascending=False)

print("\nLargest relative weight changes:")
print(df.head(30).to_string(index=False))

df.to_csv("weight_comparison.csv", index=False)


# print('------------------------------')

# fine_tuned = AutoModelForCausalLM.from_pretrained(ADAPTER_PATH)

# for name, param in fine_tuned.named_parameters():
#     print(name, param.shape)
    
    




# test_model = PeftModel.from_pretrained(BASE_PATH, ADAPTER_PATH)
# test_model.eval()


# base_model = model("Qwen/Qwen3-4B-Base")

# print(f"Base Model Output: {base_model}")


# model_path = "/home/anindra/data/LLM_Fine-Tuning/merged_adapters_new2"

# fine_model = model(model_path)

# print(f"Fine Model Output: {fine_model}")






# llm = LLM(
#     model=safe,
#     tokenizer=safe,
#     dtype="auto",
#     max_model_len=2048,
#     gpu_memory_utilization = 0.95,
#     tensor_parallel_size = 2
# )

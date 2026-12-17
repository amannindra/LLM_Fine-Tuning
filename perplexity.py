from time import perf_counter
start = perf_counter()
import os
import torch
from datasets import load_dataset
from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer
from singleInference import load_data
from datasets import Dataset
import math
from tqdm import tqdm


end = perf_counter()


elapsed = end - start
print(f"Executed in: {elapsed:.6f} seconds")
print("Perplexity.py Imports Loaded")


start = perf_counter()
ds_art, __, __ = load_data()
end = perf_counter()
print(f"Executed in: {elapsed:.6f} seconds")
print("Perplexity.py Imports Loaded")

data_size = 1000

test = ds_art['train'].select(range(data_size))

print("First:", test[0])
print(f"test[0].keys(): {test[0].keys()}")
# print(f"Type test: {type(test)}, Keys: {test.keys()}, len(test.values()): {len(test)}")

import torch

def format_sample(example):
    # print(f"example: {example}")
    return f"###Question: {example['question']}\n###Answer: {example['long_answer']}"


repo_id = 'Qwen/Qwen3-4B-Base'
repo_id = "google/gemma-4-E2B"
tokenizer = AutoTokenizer.from_pretrained(
   repo_id
)

bnb_config = BitsAndBytesConfig(
   load_in_4bit=True,
   bnb_4bit_quant_type="nf4",
   bnb_4bit_use_double_quant=True,
   bnb_4bit_compute_dtype=torch.float16
)

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model = AutoModelForCausalLM.from_pretrained(
   repo_id, device_map=device, quantization_config=bnb_config
)

def calculate_sequence_ppl(text):
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]

    if input_ids.size(1) <= 1:
        return float('inf')

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        neg_log_likelihood = outputs.loss
        perplexity = torch.exp(neg_log_likelihood).item()

    return perplexity

recorded_perplexity = []
for i, example in tqdm(enumerate(test)):
    formatted_text = format_sample(example)
    ppl = calculate_sequence_ppl(formatted_text)
    recorded_perplexity.append(ppl)
    # if i % 100 == 0:
    #     print(f"Processed {i} samples, Current Perplexity: {ppl:.4f}")

p_avg = sum(recorded_perplexity) / len(recorded_perplexity)
variance = sum((x - p_avg) ** 2 for x in recorded_perplexity) / len(recorded_perplexity)
p_std = math.sqrt(variance)

print("--- Perplexity Statistics ---")
print(f"Count: {len(recorded_perplexity)}")
print(f"Min: {min(recorded_perplexity):.4f}")
print(f"Max: {max(recorded_perplexity):.4f}")
print(f"Average: {p_avg:.4f}")
print(f"Std Dev: {p_std:.4f}")

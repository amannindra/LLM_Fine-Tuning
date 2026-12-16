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

end = perf_counter()


elapsed = end - start
print(f"Executed in: {elapsed:.6f} seconds")
print("fine2.py Imports Loaded")


ds_art, __, __ = load_data()
data_size = 10000

test = ds_art['train'][:data_size]
print(f"Type test: {type(test)}, Keys: {test.keys()}, len(test.values()): {len(test)}")
# mtrain  = test["train"]
new_dict = []

# print("context::::::::",type(test["context"][0]), "length: ", len(test["context"][0]))

# print("context::::::::",test["context"])

# print(f'Question: {test["question"][0]}')
# print(f'Long answer: {test["long_answer"][0]}')
# # print(f'context: {test["context"][0]["contexts"]}')
# # print(f'context: {type(test["context"][0]["contexts"])}')

# L = ""
# for i in test["context"][0]["contexts"]:
#     L += i 
# print(f'context: {L}')
# sys.exit()

for i in range(data_size):
    question = test["question"][i]
    # print(f"get question: {question}")
    answer = test["long_answer"][i]
    # print(f"get answer: {question}")    
    context = ""
    for j in test["context"][i]["contexts"]:
        context += " " + j
    # print(f"get context: {context}")    
        
    system_message = "You are an assistant helping doctors with their questions. You are given the question and the important context you need to answer that question."
    
    message = {
                "prompt": [
                {"role": "system", "content": system_message},
                {"role": "user", "content":f"{question} {context}"},
            ],
            "completion": [
                {
                    "role": "assistant",
                    "content": answer
                }
            ]
    }

    new_dict.append(message)
    

# print(new_dict)

dataset = Dataset.from_list(new_dict)
split = dataset.train_test_split(
    test_size=0.2,
    seed=42
)
train_data = split["train"]
test_data = split["test"]



bnb_config = BitsAndBytesConfig(
   load_in_4bit=True,
   bnb_4bit_quant_type="nf4",
   bnb_4bit_use_double_quant=True,
   bnb_4bit_compute_dtype=torch.float16
)
repo_id = 'Qwen/Qwen3-4B-Base'
model = AutoModelForCausalLM.from_pretrained(
   repo_id, device_map="cuda:0", quantization_config=bnb_config
)

print(f"Model: {model}")
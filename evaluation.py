import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image
from IPython.display import display
from transformers import LlavaForConditionalGeneration, AutoProcessor
import traceback
import random
import numpy as np
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from utils import *
from transformers import TrainingArguments, Trainer, default_data_collator
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F
from IPython.display import display
from datasets import load_dataset
import argparse
import sys

from metric_utils import *
from pycocoevalcap.spice.spice import Spice
from pycocoevalcap.cider.cider import Cider
from evaluate import load
from rouge_score import rouge_scorer


parser = argparse.ArgumentParser()
parser.add_argument('--name', help='name of trainning save dir of')
args = parser.parse_args()

if args.name is None:
    print("Please provide the trainning save dir by --name [name]")
    exit()    

today_dir = args.name
max_samples = 120
metric_data_max_size = 10
similarity_threshold = 0.1
think_mode = True
merged_path = "tinyllava-lora/"+today_dir+"/merged"


# Load the full merged model (LoRA already merged into base)
model = CustomLlavaForConditionalGeneration.from_pretrained(
    merged_path,
    torch_dtype=torch.float16,
    device_map="cuda",
)

# Load the processor (tokenizer + vision processor)
processor = AutoProcessor.from_pretrained(merged_path)
processor.patch_size = 14
model.set_token_mixer_processor(processor)
model.token_mixer.similarity_threshold = similarity_threshold
model.token_mixer.think_mode = think_mode
model.eval()



# Load validation data (raw dataset, not load_llava_instruct_150k_local)
metric_data = load_dataset(
    "unsloth/llava-instruct-mix-vsft-mini",
    split="test",  # Use train split as validation (adjust if needed)
    streaming=False
).shuffle(seed=126).select(range(metric_data_max_size))  




# Load base model with custom class
base_model_id = "bczhou/tiny-llava-v1-hf"
base_model = CustomLlavaForConditionalGeneration.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    device_map="cuda"
)
base_processor = AutoProcessor.from_pretrained(base_model_id)
base_model.eval()
print("✓ Base TinyLLaVA loaded in FP16 on CUDA")


# Run with one sample, greedy decoding
seed = 4
# test_ds = load_dataset(
#     # "unsloth/llava-instruct-mix-vsft-mini",
#     "liuhaotian/LLaVA-Instruct-150K",
#     split="test",
#     streaming=True
# ).shuffle(seed=seed)

# load_data = load_llava_instruct_150k_local(
#     processor=processor,
#     max_samples=max_samples,
#     seed=42,
#     num_samples_to_show=3,
#     image_dir = "../coco/train2017/"
# )

# Run comparison
# compare_infer_results(
#     ds=load_data,
#     base_model=base_model,
#     base_processor=base_processor,
#     fine_tuned_model=model,
#     fine_tuned_processor=processor,
#     idxes=list(range(8)),
#     max_new_tokens=64,
#     do_sample=False  # Greedy decoding for consistency
# )



print("###############################BERT Score###############################")
# Example BERTScore calculation
example_predictions = ["Cat is on mat"]
example_references = ["The cat is sitting on the mat"]
P, R, F1 = score(example_predictions, example_references, lang="en", model_type="roberta-large")
print(f"Example BERTScore (F1): {F1.item():.4f}")  # Expected: ~0.8-0.9 depending on model

# Compute validation BERTScore
torch.cuda.empty_cache()
bertscore = compute_bertscore(
    model=model,
    processor=processor,
    val_data=metric_data,
    max_new_tokens=64,
    do_sample=False
)
print(f"Validation BERTScore after LORA fine tuning: {bertscore:.4f}\n")




print("###############################METEOR Score###############################")
# Example METEOR calculation
example_predictions = ["Cat is on mat"]
example_references = ["The cat is sitting on the mat"]
meteor = load("meteor")
meteor_score = meteor.compute(predictions=example_predictions, references=example_references)['meteor']
print(f"Example METEOR: {meteor_score:.4f}")  # Expected: ~0.3-0.4

# Compute validation METEOR
torch.cuda.empty_cache()
meteor_score = compute_meteor(
    model=model,
    processor=processor,
    val_data=metric_data,
    max_new_tokens=64,
    do_sample=False
)
print(f"Validation METEOR after LORA fine tuning: {meteor_score:.4f}\n")



print("###############################CIDEr Score###############################")
# Example CIDEr calculation
example_predictions = ["Cat is on mat"]
example_references = [["The cat is sitting on the mat"]]
gts = {0: example_references[0]}
res = {0: [example_predictions[0]]}
cider_scorer = Cider()
example_cider, _ = cider_scorer.compute_score(gts, res)
print(f"Example CIDEr: {example_cider:.4f}")  # Expected: ~0.2-0.5 depending on n-gram overlap

# Compute validation CIDEr
torch.cuda.empty_cache()
cider_score = compute_cider(
    model=model,
    processor=processor,
    val_data=metric_data,
    max_new_tokens=64,
    do_sample=False
)
print(f"Validation CIDEr after LORA fine tuning: {cider_score:.4f}\n")




print("###############################ROUGE Score###############################")
# Example ROUGE-L calculation
example_predictions = ["Cat is on mat"]
example_references = ["The cat is sitting on the mat"]
scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
rouge_l = scorer.score(example_references[0], example_predictions[0])['rougeL'].fmeasure
print(f"Example ROUGE-L (F1): {rouge_l:.4f}")  # Expected: ~0.5-0.6

# Compute validation ROUGE-L
torch.cuda.empty_cache()
rouge_l_score = compute_rouge_l(
    model=model,
    processor=processor,
    val_data=metric_data,
    max_new_tokens=64,
    do_sample=False
)
print(f"Validation ROUGE-L after LORA fine tuning: {rouge_l_score:.4f}\n")




print("###############################SPICE Score###############################")
# Example SPICE calculation
example_predictions = [{"image_id": 0, "caption": "Cat is on mat"}]
example_references = [{"image_id": 0, "caption": "The cat is sitting on the mat"}]
spice_scorer = Spice()
example_spice, _ = spice_scorer.compute_score(
    gts={item["image_id"]: [item["caption"]] for item in example_references},
    res={item["image_id"]: [item["caption"]] for item in example_predictions}
)
print(f"Example SPICE Score: {example_spice:.4f}")


# Ensure data has 'id' field; if not, add synthetic IDs
spice_val_data = metric_data.map(lambda x, idx: {**x, "id": idx}, with_indices=True)

# Compute validation SPICE
torch.cuda.empty_cache()
spice_score = compute_spice(
    model=model,
    processor=processor,
    val_data=spice_val_data,
    max_new_tokens=64,
    do_sample=False
)
print(f"Validation SPICE Score before LoRA fine-tuning: {spice_score:.4f}")



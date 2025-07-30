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
import argparse
import sys
from pathlib import Path
import json
import re
from datasets import config

# Set cache directory for datasets
config.HF_DATASETS_CACHE = "../hf_cache"

parser = argparse.ArgumentParser()
parser.add_argument('--name', help='name of trainning save dir of')
parser.add_argument('--no_log', action="store_true", help='log all printout to printout.txt')
args = parser.parse_args()

if args.name is None:
    print("Please provide the trainning save dir by --name [name]")
    exit()    

from_checkpoint = False

run_config = {}
today_dir = args.name
train_ds_num = 160000
epochs = 1
test_ds_num = 2000
metric_ds_num = 600
similarity_threshold = 0.1
think_mode = False
enhance_mode = False
eval_steps = 1000
save_steps = 2000
lora_rank = 16

if (not args.no_log):
    # Create parent directories if needed
    Path('tinyllava-lora/'+today_dir).mkdir(parents=True, exist_ok=True)

    # save_config = 

    log_file = open('tinyllava-lora/'+today_dir+"/printout.txt", "a")
    sys.stdout = Tee(sys.__stdout__, log_file)

if (from_checkpoint):
    # disabled for now
    # pretained_path = None
    # # Load the full merged model (LoRA already merged into base)
    # model = LlavaForConditionalGeneration.from_pretrained(
    #     pretained_path,
    #     torch_dtype=torch.float16,
    #     device_map="cuda",
    # )
    pass
    
else:

    model_id = "bczhou/tiny-llava-v1-hf"

    # Load the modified model
    model = CustomLlavaForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="cuda",
        # token_mixer_class = EnhancedTokenMixer
    )

    processor = AutoProcessor.from_pretrained(model_id)
    processor.patch_size = model.config.vision_config.patch_size
    print("✓ Tiny‑LLaVA loaded in FP16 on A100")

    model.set_token_mixer_processor(processor)


model.token_mixer.similarity_threshold = similarity_threshold
model.token_mixer.think_mode = think_mode
model.token_mixer.enhance_mode = enhance_mode

#########################################################

target_modules = get_target_models(model)
print(target_modules)

# 2. ***patch the flag***
model.config.is_encoder_decoder = False          # <- crucial line

model = prepare_model_for_kbit_training(model)
lora_cfg = LoraConfig(
    r=lora_rank,
    lora_alpha=lora_rank*2,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=target_modules,
)

model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()
# 2 – double‑check the special token id once
model.config.image_token_index = processor.tokenizer.convert_tokens_to_ids("<image>")


#########################################################


# load_data = asyncio.run(load_llava_instruct_150k(
#     processor=processor,
#     max_samples=max_samples,
#     seed=42,
#     num_samples_to_show=3,
#     batch_size=10
# ))

# split_ratio = 0.98
# metric_test_data_percetage = 0.4

# train_ds_num, test_ds_num, metric_ds_num = calculate_dataset_sizes(dataset_size, split_ratio, metric_test_data_percetage)

seed = 126

train_ds_iter = load_dataset(
        "liuhaotian/LLaVA-Instruct-150K",
        split="train",
        streaming=True
    ).shuffle(seed=seed, buffer_size=1000).skip(max(test_ds_num,metric_ds_num) ).take(train_ds_num)

test_ds_iter = load_dataset(
        "liuhaotian/LLaVA-Instruct-150K",
        split="train",
        streaming=True
    ).shuffle(seed=seed, buffer_size=1000).take(test_ds_num)

metric_ds_iter = load_dataset(
        "liuhaotian/LLaVA-Instruct-150K",
        split="train",
        streaming=True
    ).shuffle(seed=seed, buffer_size=1000).take(metric_ds_num)

train_data = load_llava_instruct_150k_local(
    train_ds_iter, 
    processor=processor,
    num_samples_to_show=3,
    image_dir = "../coco/train2017/"
)

test_data = load_llava_instruct_150k_local(
    test_ds_iter,
    processor=processor,
    num_samples_to_show=2,
    image_dir = "../coco/train2017/"
)


print("dataset loaded")
print("train_data:", len(train_data))
print("test_data:", len(test_data))
print("***********************************************\n\n")



# Example BLEU calculation
example_predictions = ["Cat is on mat"]
example_references = [["The cat is sitting on the mat"]]
example_predictions = [text.lower() for text in example_predictions]
example_references = [[ref.lower() for ref in refs] for refs in example_references]
nltk_bleu = sentence_bleu(
    references=[ref[0].split() for ref in example_references],
    hypothesis=example_predictions[0].split(),
    weights=(0.5, 0.5),
    smoothing_function=SmoothingFunction().method1
)
print(f"Example BLEU Score: {nltk_bleu:.4f}, Should be ~0.2727")



# test running validation BLEU
torch.cuda.empty_cache()
bleu_score = compute_bleu(
    model=model,
    processor=processor,
    val_data=metric_ds_iter,
    max_new_tokens=128,
    do_sample=False
)
print(f"Test Sample BLEU Score: {bleu_score:.4f}")



os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

# Clear GPU memory
torch.cuda.empty_cache()

training_args = TrainingArguments(
    output_dir="tinyllava-lora/"+today_dir,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    optim="paged_adamw_8bit",
    num_train_epochs=epochs,  # Increased for demonstration
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio = 0.03,
    fp16=True,
    bf16=False,
    logging_steps=1000,
    save_steps=save_steps,
    save_total_limit=None,
    report_to="none",
    remove_unused_columns=False,
    # eval_strategy="epoch",  # Evaluate at the end of each epoch, COMMENT if you don't want to validate or want to see the loss curve
    eval_strategy="steps",
    eval_steps=eval_steps,
    per_device_eval_batch_size=1, # Evaluate at the end of each epoch, COMMENT if you don't want to validate or want to see the loss curve
    weight_decay=1e-3,
)

# Create collator with tokenizer’s pad token ID
collator = CustomDataCollator(pad_token_id=processor.tokenizer.pad_token_id)



trainer = CustomTrainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data,  # Use a subset of training data for evaluation (or replace with val_data)
    data_collator=collator,
    val_data=metric_ds_iter,  # Pass the validation dataset
    processor=processor,  # Pass the processor
)

print("*************Start Trainning*************")
# Train the model
trainer.train()

peft_path = "tinyllava-lora/" + today_dir
trainer.save_model(peft_path)          # LoRA adapters only

# merge LoRA into the base weights for standalone inference
merged_model = model.merge_and_unload()
merged_path  = "tinyllava-lora/"+today_dir+"/merged"
merged_model.save_pretrained(merged_path)
processor.save_pretrained(merged_path)

print("🚀 All done – fine‑tuned Tiny‑LLaVA saved to:", merged_path)


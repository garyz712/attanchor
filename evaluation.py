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


class CustomLlavaForConditionalGeneration(LlavaForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        self.token_mixer = TokenMixer()

    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, labels=None, inputs_embeds=None, **kwargs):
        if inputs_embeds is not None:
            # If inputs_embeds is provided (e.g., from validation loop), use it directly
            filtered_kwargs = {k: v for k, v in kwargs.items() if k not in ["input_ids", "pixel_values", "inputs_embeds", "labels"]}
            return super().forward(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                **filtered_kwargs
            )
        else:
            # Otherwise, compute inputs_embeds using TokenMixer
            embedding_layer = self.get_input_embeddings()
            inputs_embeds, new_attention_mask, new_labels = self.token_mixer(
                pixel_values, input_ids, attention_mask, labels,
                processor.tokenizer, embedding_layer, self.vision_tower, self.multi_modal_projector
            )
            filtered_kwargs = {k: v for k, v in kwargs.items() if k not in ["input_ids", "pixel_values", "inputs_embeds", "labels"]}
            return super().forward(
                inputs_embeds=inputs_embeds,
                attention_mask=new_attention_mask,
                labels=new_labels,
                **filtered_kwargs
            )
            



max_samples = 150

today_dir = "05_19"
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
model.eval()



load_data = asyncio.run(load_llava_instruct_150k(
    processor=processor,
    max_samples=max_samples,
    seed=42,
    num_samples_to_show=3,
    batch_size=10
))

split_ratio = 0.9
train_data = load_data[:int(len(load_data)*split_ratio)]
test_data = load_data[int(len(load_data)*split_ratio):]

print(len(train_data))
print(len(test_data))

# Load base model with custom class
base_model_id = "bczhou/tiny-llava-v1-hf"
base_model = CustomLlavaForConditionalGeneration.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    device_map="cuda:0"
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

# Run comparison
compare_infer_results(
    ds=test_data,
    base_model=base_model,
    base_processor=base_processor,
    fine_tuned_model=model,
    fine_tuned_processor=processor,
    idxes=list(range(8)),
    max_new_tokens=64,
    do_sample=False  # Greedy decoding for consistency
)



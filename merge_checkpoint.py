#!/usr/bin/env python3
"""
Simple script to merge checkpoint-18000 into merged20 folder
"""

import torch
import os
import json
from transformers import AutoProcessor
from peft import PeftModel, PeftConfig
from utils import CustomLlavaForConditionalGeneration

def main():
    # Configuration for your specific case
    base_dir = "tinyllava-lora/09_19_150k_thres_0_06_textenh"
    checkpoint_path = os.path.join(base_dir, "checkpoint-20000")
    output_path = os.path.join(base_dir, "merged")
    model_id = "bczhou/tiny-llava-v1-hf"
    
    print("="*60)
    print("🔄 MERGING CHECKPOINT-20000 TO MERGE")
    print("="*60)
    print(f"📁 Checkpoint: {checkpoint_path}")
    print(f"📁 Output: {output_path}")
    print(f"🏗️  Base model: {model_id}")
    print("="*60)
    
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    # Check if checkpoint contains PEFT files
    if not os.path.exists(os.path.join(checkpoint_path, "adapter_config.json")):
        print(f"❌ PEFT checkpoint not found at: {checkpoint_path}")
        print(f"📁 Available files in {checkpoint_path}:")
        if os.path.exists(checkpoint_path):
            for file in os.listdir(checkpoint_path):
                print(f"   - {file}")
        return False
    
    try:
        # Load PEFT config to get base model name
        print("📋 Loading PEFT config...")
        peft_config = PeftConfig.from_pretrained(checkpoint_path)
        base_model_name_or_path = peft_config.base_model_name_or_path
        print(f"🏗️  Base model: {base_model_name_or_path}")
        
        # Load processor
        print("🔄 Loading processor...")
        processor = AutoProcessor.from_pretrained(model_id)
        processor.patch_size = 14  # Set patch size as in training
        
        # Load base model
        print("🔄 Loading base model...")
        base_model = CustomLlavaForConditionalGeneration.from_pretrained(
            base_model_name_or_path,
            torch_dtype=torch.float16,
            device_map="cuda"
        )
        base_model.set_token_mixer_processor(processor)
        
        # Load LoRA adapters using PEFT's proper method
        print("🔄 Loading LoRA adapters from checkpoint-18000...")
        checkpoint_model = PeftModel.from_pretrained(base_model, checkpoint_path)
        checkpoint_model.config.is_encoder_decoder = False
        checkpoint_model.config.image_token_index = processor.tokenizer.convert_tokens_to_ids("<image>")
        
        print(f"✅ Successfully loaded checkpoint: {checkpoint_path}")
        
        # Load token mixer config if available
        config_path = os.path.join(base_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config_dict = json.load(f)
                checkpoint_model.token_mixer.similarity_threshold = config_dict.get('similarity_threshold', 0.12)
                checkpoint_model.token_mixer.think_mode = config_dict.get('think_mode', False)
                checkpoint_model.token_mixer.enhance_mode = config_dict.get('enhance_mode', False)
                checkpoint_model.token_mixer.text_enhance_mode = config_dict.get('text_enhance_mode', False)
            print(f"📋 Loaded token mixer config: thres={checkpoint_model.token_mixer.similarity_threshold}, "
                  f"think_mode={checkpoint_model.token_mixer.think_mode}, "
                  f"enhance_mode={checkpoint_model.token_mixer.enhance_mode}, "
                  f"text_enhance_mode={checkpoint_model.token_mixer.text_enhance_mode}, "
                  )
        
        # Create output directory
        os.makedirs(output_path, exist_ok=True)
        
        # Merge LoRA into the base weights for standalone inference
        print("🔗 Merging LoRA weights into base model...")
        merged_model = checkpoint_model.merge_and_unload()
        
        # Save the merged model
        print(f"💾 Saving merged model to: {output_path}")
        merged_model.save_pretrained(output_path)
        processor.save_pretrained(output_path)
        
        # Save the config.json to the merged folder for reference
        if os.path.exists(config_path):
            import shutil
            shutil.copy2(config_path, os.path.join(output_path, "training_config.json"))
            print(f"📋 Copied training config to: {output_path}/training_config.json")
        
        print("="*60)
        print(f"✅ SUCCESS! Checkpoint-18000 merged to: {output_path}")
        print("="*60)
        return True
        
    except Exception as e:
        print(f"❌ Error merging checkpoint: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1) 
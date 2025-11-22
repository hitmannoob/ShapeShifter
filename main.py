import torch
import os
import sys
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from peft.utils.hotswap import hotswap_adapter, prepare_model_for_compiled_hotswap
from openai import OpenAI

class Shapeshifter():

  def __init__(self, base_id, adapter_dir):
    self.role = "default"
    self.base_model_id = base_id
    self.adapter_dir = adapter_dir

    self.model = None
    self.tokenizer = None
    self.bnb_config = None
    self.client = OpenAI()
    self.adapter_list = []
    self.current_adapter_role = ""
    self.base_model = None

  def load_base_model(self):
    self.bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
    self.base_model = AutoModelForCausalLM.from_pretrained(
        self.base_model_id,
        quantization_config=self.bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    self.model = self.base_model

    self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
    self.base_model.config.pad_token_id = self.tokenizer.eos_token_id


  def load_adapters(self):
    if os.path.exists(self.adapter_dir):
        self.adapter_list = [f for f in os.listdir(self.adapter_dir) if not f.startswith('.')]
        for adapter in self.adapter_list:
            adapter_path = os.path.join(self.adapter_dir, adapter)
            self.model.load_adapter(adapter_path, role=adapter)

  def generate_responses(self, input_text):

    self.router(input_text)
    
    if self.current_adapter_role == "default":
      inputs = self.tokenizer(input_text, return_tensors="pt").to(self.base_model.device)
      with torch.inference_mode():
          outputs = self.model.generate(
              **inputs,
              max_new_tokens=200,
              do_sample=True,
              temperature=0.7,
              top_p=0.9,
              repetition_penalty=1.15,
              pad_token_id=self.tokenizer.eos_token_id
          )

      return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    else:
      inputs = self.tokenizer(input_text, return_tensors="pt").to(self.base_model.device) # type: ignore
      self.model.set_adapter(self.current_adapter_role) # type: ignore
      with torch.inference_mode():
        outputs = self.model.generate( # type: ignore
              **inputs,
              max_new_tokens=200,
              do_sample=True,
              temperature=0.7,
              top_p=0.9,
              repetition_penalty=1.15,
              pad_token_id=self.tokenizer.eos_token_id # type: ignore
          )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True) # type: ignore

  def router(self, input_text):
    response = self.client.responses.create(
        model="gpt-5.1",
        input=f"Given the input and adapter list give which adapter would be most suitable for it {self.adapter_list}. Give the output name as given in the adapter list. If no adapter is suitable return default in all lower caps. Input: {input_text}"
    )
    self.current_adapter_role = response.output_text

def main():
  parser = argparse.ArgumentParser(description="Shapeshifter: Hotswapping LoRA adapters")
  
  parser.add_argument("--base_model", type=str, default="mistralai/Mistral-7B-Instruct-v0.3", help="The ID of the base model")
  parser.add_argument("--input", type=str, required=True, help="The input text prompt")
  parser.add_argument("--adapter_dir", type=str, default="adapters", help="Directory containing adapter folders")
  
  args = parser.parse_args()

  current_dir = os.path.dirname(os.path.abspath(__file__))
  full_adapter_path = os.path.join(current_dir, args.adapter_dir)

  shapeshifter = Shapeshifter(args.base_model, full_adapter_path)
  shapeshifter.load_base_model()
  shapeshifter.load_adapters()
  response = shapeshifter.generate_responses(args.input)
  print(response)
  return response

if __name__ == "__main__":
    main()
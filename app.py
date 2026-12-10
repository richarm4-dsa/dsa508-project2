import os
import urllib.request
import zipfile
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

AZURE_READ_ONLY_SAS_URL = "https://dsa508pr2.blob.core.windows.net/project2?sp=rl&st=2026-12-07T01:37:23Z&se=2027-05-29T08:52:23Z&spr=https&sv=2026-02-06&sr=c&sig=1IifX2cYqOAq5xruaZ%2FEcCcpxJGZnNbtcSKHf9vsyJ4%3D"

# Load LoRA adapter from Azure Blob Storage Read-Only SAS URL
READ_ONLY_SAS_URL = os.environ[AZURE_READ_ONLY_SAS_URL]
base_url, sas_token = READ_ONLY_SAS_URL.split("?", 1)
adapter_url = f"{base_url}/models/lora_adapter.zip?{sas_token}"

if not os.path.exists("azure_lora_adapter"):
    urllib.request.urlretrieve(adapter_url, "lora_adapter.zip")
    with zipfile.ZipFile("lora_adapter.zip", "r") as zf:
        zf.extractall("azure_lora_adapter")

base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(base_model, "azure_lora_adapter")
model.eval()

def generate_json(inputs):
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def triage_query(customer_query):
    prompt = (
        "You are a Technical Customer Engineering triage assistant. "
        "Analyze the customer technical query below and output ONLY a valid JSON object with two keys: "
        "'technical_domain' (one of: embedded_and_sbc_projects, semiconductor_and_active_devices, "
        "power_analog_and_circuit_sim, pcb_rf_and_signal_integrity, test_and_instrumentation, "
        "theoretical_and_applied_physics) and 'involves_software' (boolean).\n\n"
        f"Customer Query: {customer_query}\n\n"
        "JSON Response:"
    )
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt")

    # 1. Inference with LoRA Adapter enabled
    lora_response = generate_json(inputs)

    # 2. Inference with LoRA Adapter temporarily disabled (Unmodified Base Model)
    with model.disable_adapter():
        base_response = generate_json(inputs)

    return lora_response, base_response

demo = gr.Interface(
    fn=triage_query,
    inputs=gr.Textbox(lines=5, label="Technical Customer / Engineering Query"),
    outputs=[
        gr.Code(language="json", label="LoRA-Adapted Model Output (Fine-Tuned)"),
        gr.Code(language="json", label="Unmodified Base Model Output (Qwen2.5-1.5B)")
    ],
    title="Technical Customer Engineering Query Triage (Base vs. LoRA Adapted)",
    description="Routes incoming hardware, embedded, toolchain, and physics queries into structured JSON using a LoRA adapter hosted on Azure Blob Storage.",
    examples=[
        ["My STM32 firmware compiles cleanly in PlatformIO on Ubuntu, but I2C communication hangs when reading the external temperature sensor."],
        ["What causes Bell inequality violations in entangled photon pairs, and how does decoherence affect the superposition state?"],
        ["We are seeing 200 mV of switching ripple on our synchronous buck regulator output under a 3A load; how should we size the output LC filter?"],
        ["How should I set up differential probe grounding on my oscilloscope to measure high-speed impedance discontinuities on a 4-layer PCB?"]
    ]
)

demo.launch(server_name="0.0.0.0", server_port=7860)
_name="0.0.0.0", server_port=7860)

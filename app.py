import os
import urllib.request
import zipfile
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

AZURE_READ_ONLY_SAS_URL = "https://dsa508pr2.blob.core.windows.net/project2?sp=rl&st=2026-12-07T01:37:23Z&se=2027-05-29T08:52:23Z&spr=https&sv=2026-02-06&sr=c&sig=1IifX2cYqOAq5xruaZ%2FEcCcpxJGZnNbtcSKHf9vsyJ4%3D"

# Load LoRA adapter directly from Azure Blob Storage Read-Only SAS URL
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

def triage_query(customer_query):
    prompt = (
        "You are a Technical Customer Engineering triage assistant for a quantum and semiconductor foundry. "
        "Analyze the customer hardware query below and output ONLY a valid JSON object with two keys: "
        "'escalation_queue' (one of: semiconductor_devices, rf_microwave_cryo, measurement_metrology, "
        "pcb_packaging_layout, simulation_modeling) and 'involves_simulation' (boolean).\n\n"
        f"Customer Query: {customer_query}\n\n"
        "JSON Response:"
    )
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return response

demo = gr.Interface(
    fn=triage_query,
    inputs=gr.Textbox(lines=5, label="Customer Hardware / Foundry Query"),
    outputs=gr.Code(language="json", label="Triage Routing JSON"),
    title="Quantum & Semiconductor Foundry Pre-Escalation Triage (LoRA Adapted)",
    description="Routes incoming hardware and process queries to the appropriate engineering team.",
    examples=[
        ["We are observing elevated 1/f phase noise in our cryogenic HEMT low-noise amplifier at 4K inside the dilution refrigerator."],
        ["Can you help verify our LTspice simulation model for gate-to-drain capacitance on a power MOSFET switching stage?"],
        ["Our oscilloscope probe is picking up ground bounce across the 4-layer PCB power plane during high-speed switching."]
    ]
)

demo.launch(server_name="0.0.0.0", server_port=7860)

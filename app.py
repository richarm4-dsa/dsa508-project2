import os
import urllib.request
import zipfile
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load LoRA adapter from Azure Blob Storage Read-Only SAS URL
READ_ONLY_SAS_URL = "https://dsa508pr2.blob.core.windows.net/project2?sp=rl&st=2026-12-07T01:37:23Z&se=2027-05-29T08:52:23Z&spr=https&sv=2026-02-06&sr=c&sig=1IifX2cYqOAq5xruaZ%2FEcCcpxJGZnNbtcSKHf9vsyJ4%3D"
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
        "You are a Technical Domain triage assistant. "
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
        # 1. embedded_and_sbc_projects | involves_software: true
        ["When building my ARM Cortex-M4 project with the GNU toolchain on a Debian workstation, the serial peripheral hangs while polling an external digital thermometer over a two-wire bus."],
        # 2. theoretical_and_applied_physics | involves_software: false
        ["How does environmental decoherence degrade non-local correlations between two spatially separated two-level systems in a Bell test experiment?"],
        # 3. power_analog_and_circuit_sim | involves_software: false
        ["We are seeing 200 mV of high-frequency switching ripple across our step-down DC-DC converter output under a heavy 3A resistive load; how should we size the output LC filter?"],
        # 4. pcb_rf_and_signal_integrity | involves_software: false
        ["How should I route a 50-ohm microstrip differential pair on a four-layer FR4 board to prevent signal reflections at a right-angle bend?"],
        # 5. semiconductor_and_active_devices | involves_software: false
        ["Why does the drain-to-source on-resistance of an N-channel enhancement FET increase significantly when the gate drive drops below 4.5 V?"],
        # 6. test_and_instrumentation | involves_software: false
        ["What is the best way to compensate a 10x passive voltage divider tip using a square-wave reference source before capturing fast rising edges?"],
        # 7. power_analog_and_circuit_sim | involves_software: true
        ["My transient nodal circuit solver fails to converge at t = 12 microseconds whenever the half-bridge dead-time falls below 50 nanoseconds."],
        # 8. embedded_and_sbc_projects | involves_software: false
        ["What pull-up resistor values should I use on the clock and data lines of a 3.3 V development board talking to four peripheral chips?"],
        # 9. theoretical_and_applied_physics | involves_software: true
        ["When solving the time-dependent wave equation numerically on a 2D spatial grid, what boundary conditions prevent artificial reflections at the edges?"],
        # 10. semiconductor_and_active_devices | involves_software: false
        ["How do I select a fast-recovery Schottky barrier component to clamp inductive flyback spikes across a 24 V solenoid coil?"]
    ]
)

demo.launch(server_name="0.0.0.0", server_port=7860)

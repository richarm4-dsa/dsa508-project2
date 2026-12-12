'''
DSA508 - Big Data Platforms and Analytics
Project 2 - Fall 2026
Michelle Richardson

Description: Contains common variables for the project in once place, so they are accessible to the
Google Colab and the Github app code.
'''

READ_ONLY_SAS_URL = "https://dsa508pr2.blob.core.windows.net/project2?sp=rl&st=2026-12-07T01:37:23Z&se=2027-05-29T08:52:23Z&spr=https&sv=2026-02-06&sr=c&sig=1IifX2cYqOAq5xruaZ%2FEcCcpxJGZnNbtcSKHf9vsyJ4%3D"

# Filter words for curation
embedded_sbc_words = [
    "arduino", "raspberry pi", "esp32", "esp8266", "stm32", "microcontroller",
    "atmega", "pic16", "pic18", "gpio", "i2c", "spi", "uart", "pwm", "firmware",
    "breadboard", "single board", "sensor", "beagleboard", "beaglebone"]

semiconductor_active_device_words = [
    "mosfet", "transistor", "diode", "cmos", "bjt", "semiconductor",
    "gate driver", "igbt", "rectifier", "op-amp", "opamp", "logic gate"]

power_analog_circuit_words = [
    "power supply", "regulator", "buck", "boost", "battery", "transformer",
    "thermal", "heat sink", "motor", "spice", "ltspice", "circuit simulation", 
    "current"]

pcb_rf_signal_words = [
    "pcb", "grounding", "impedance", "antenna", "rf ", "microwave", "emi", "emc",
    "shielding", "trace", "capacitance", "inductance", "transmission line" ]

test_instrumentation_words = [
    "oscilloscope", "multimeter", "sensor", "adc", "dac", "calibration",
    "probe", "noise", "measurement", "spectrum analyzer", "signal generator"]

physics_words = [
    "quantum", "superposition", "particle", "photon", "electron", "spin",
    "entanglement", "hamiltonian", "wavefunction", "relativity", "thermodynamics",
    "momentum", "gravitational", "schrodinger", "energy level", "acceleration"]

software_words = [
    "python", "c++", "c code", "gcc", "cmake", "makefile", "compiler", "gdb",
    "linux", "ubuntu", "bash", "vs code", "vscode", "clion", "platformio",
    "code composer", "ccs", "eclipse", "keil", "mplab", "vivado", "quartus",
    "spice", "ltspice", "pspice", "ngspice", "multisim", "matlab", "simulink",
    "comsol", "ansys", "finite element", "kicad", "eagle", "altium",
    "verilog", "vhdl", "simulation", "firmware", "script", "code", "platformio",
    "rtos", "clion", "code composer", "arduino ide", "stm32cubeide", "pycharm",
    "jupyter", "vivado", "quartus"]

all_filter_words = embedded_sbc_words + \
  semiconductor_active_device_words + \
  power_analog_circuit_words + \
  pcb_rf_signal_words + \
  test_instrumentation_words + \
  physics_words + \
  software_words

PROMPT = "You are a Technical Domain triage assistant. " \
        "Analyze the technical query below and output ONLY a valid JSON object with two keys: " \
        "'technical_domain' (one of: embedded_and_sbc_projects, semiconductor_and_active_devices, " \
        "power_and_analog_circuits, pcb_rf_and_signal_integrity, test_and_instrumentation, " \
        "theoretical_and_applied_physics) and 'involves_software' (boolean).\n\n"

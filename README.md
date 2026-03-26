# LARA: LLM-based Agile Power Distribution Network Restoration

Official code repository for the paper:

**LARA: LLM-based Agile Power Distribution Network Restoration from Disastrous Events**
EACL 2026

---

## Overview

LARA is an LLM-guided coordination system for Distribution System Restoration (DSR) after grid outages. The system combines AI strategic planning with physics-based simulation to coordinate Repair Crews (RC) and Mobile Power Sources (MPS) for maximum load restoration.

### Key Features

- LLM-based strategic planning for multi-agent coordination (RC + MPS)
- Physics-aware simulation enforcing radiality, power flow, and resource constraints
- Auto-switch optimization for network reconfiguration
- Dynamic replanning when agents complete tasks
- Support for multiple LLMs via OpenRouter (DeepSeek, LLaMA, Gemini, GPT-o3, Claude)

---

## Setup

### Requirements

- Python 3.10+
- OpenRouter API key (get one at [openrouter.ai](https://openrouter.ai))

### Installation

```bash
git clone https://github.com/jishnuwarrier/LARA-Power-Restoration.git
cd LARA-Power-Restoration
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### API Key

Create a `.env` file in the project root:

```
OPENROUTER_API_KEY="your_key_here"
```

---

## Usage

```bash
# Run on a scenario (LLaMA 3.3 70B by default)
python main.py scenarios/ieee13/fault_scenario_2.pkl

# Choose a different LLM
python main.py scenarios/ieee13/fault_scenario_2.pkl --model deepseek
python main.py scenarios/ieee13/fault_scenario_2.pkl --model gemini
python main.py scenarios/ieee13/fault_scenario_2.pkl --model o3
python main.py scenarios/ieee13/fault_scenario_2.pkl --model claude

# Enable automatic switch optimization
python main.py scenarios/ieee13/fault_scenario_2.pkl --auto

# Run all 5 scenarios
python main.py --all

# Visualize the simulation (requires plotly)
python main.py scenarios/ieee13/fault_scenario_2.pkl --viz
```

### Available Scenarios (IEEE-13 bus)

| Scenario | Description |
|---|---|
| `fault_scenario_1.pkl` | Single fault, simple topology |
| `fault_scenario_2.pkl` | Two faults, MPS deployment required |
| `fault_scenario_3.pkl` | Three faults, complex coordination |
| `fault_scenario_4.pkl` | Multi-crew, switch reconfiguration |
| `fault_scenario_5.pkl` | Full complexity, all agent types |

### Creating New Scenarios

```bash
python scenario_creation/ieee13_define_scenarios.py
```

---

## Project Structure

```
LARA-Power-Restoration/
├── main.py                          # Entry point and simulation loop
├── agents/
│   └── llm_advisor.py               # LLM planning interface (OpenRouter)
├── dsr_engine/
│   ├── environment.py               # DSR simulation environment
│   ├── components.py                # Data structures (Scenario, Crew, MPS, Load)
│   └── visualizer_plotly.py         # Interactive visualization
├── scenarios/
│   └── ieee13/                      # Pre-built IEEE-13 test scenarios
├── prompts/
│   ├── system_prompt.txt            # LLM system prompt
│   └── new_prompt.txt               # Planning prompt template
├── scenario_creation/
│   └── ieee13_define_scenarios.py   # Scenario generation script
└── requirements.txt
```

---

## System Components

### Repair Crews (RC)
Travel to fault locations and perform permanent repairs. Parameterized by start location, speed, resource capacity, and repair efficiency.

### Mobile Power Sources (MPS)
Temporarily energize disconnected load islands. Subject to active power (Pmax) and apparent power (Smax) limits with fuel consumption proportional to output.

### Damage Points (DP)
Fault locations on network edges with repair demand and concurrent crew capacity limits.

### Switches
Normally-open tie switches that can be closed (subject to radiality constraints) to create alternative supply paths after repairs.

---

## Objective

Maximize time-weighted load restoration reward:

```
Reward = sum over timesteps of sum over energized loads of (P_load x W_load)
```

Earlier restoration is heavily rewarded — restoring a load at timestep 2 vs timestep 10 provides 8 additional timesteps of reward.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{lara2026,
  title     = {LARA: LLM-based Agile Power Distribution Network Restoration from Disastrous Events},
  booktitle = {Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year      = {2026}
}
```

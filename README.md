# Shapeshifter: Agentic LoRA Hotswapping PoC

**Shapeshifter** is a Proof of Concept (PoC) exploring a novel agentic architecture where **LoRA adapters function as tools**. 

Instead of a traditional agent that calls external APIs or functions, Shapeshifter dynamically swaps its own internal weights (adapters) in real-time based on the context of the user prompt. This allows the Large Language Model (LLM) to "shapeshift" into the most specialized expert for the task at hand without reloading the entire base model.

## 🧠 The Concept: Adapters as Tools

In standard agentic workflows, an LLM selects a tool (like a calculator or web search) to solve a problem. Shapeshifter evolves this concept:

1.  **The Router (Agent):** An intelligent router analyzes the incoming query.
2.  **The Tools (Adapters):** specialized LoRA adapters (e.g., `coding_adapter`, `creative_writing_adapter`, `medical_adapter`) reside in a directory.
3.  **Hotswapping:** Based on the router's decision, the system physically swaps the active LoRA adapter into the base model memory on the fly.

This approach maintains the speed of a single base model while gaining the specialization of multiple fine-tuned models.

## 🚀 Features

* **Dynamic Hotswapping:** Seamlessly switches between LoRA adapters at runtime without restarting the model.
* **Agentic Routing:** Uses an LLM-based router (OpenAI) to semantically determine the best adapter for the specific input.
* **Efficient Resource Usage:** Loads a single 4-bit quantized base model (Mistral-7B) and swaps only the lightweight adapter weights.
* **Scalable:** Add new "skills" simply by dropping a new adapter folder into the directory.

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd shapeshifter
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Environment Setup:**
    Ensure you have your OpenAI API key set for the router logic:
    ```bash
    export OPENAI_API_KEY="your-api-key-here"
    ```

## 📂 Directory Structure

You must organize your adapters in the following structure so the agent can discover them:

```text
shapeshifter/
│
├── hotswapping_lor.py   # Main script
├── requirements.txt     # Dependencies
└── adapters/            # Directory for your LoRA tools
    ├── coding_v1/       # Adapter 1 folder
    ├── math_solver/     # Adapter 2 folder
    └── creative/        # Adapter 3 folder

Specify a custom base model and adapter directory:

python hotswapping_lor.py \
  --base_model "mistralai/Mistral-7B-Instruct-v0.3" \
  --adapter_dir "my_custom_tools" \
  --input "Explain the theory of relativity."

Here is a README.md focused on your specific concept: treating LoRA adapters as modular tools within an agentic workflow.

README.md
Markdown

# Shapeshifter: Agentic LoRA Hotswapping PoC

**Shapeshifter** is a Proof of Concept (PoC) exploring a novel agentic architecture where **LoRA adapters function as tools**. 

Instead of a traditional agent that calls external APIs or functions, Shapeshifter dynamically swaps its own internal weights (adapters) in real-time based on the context of the user prompt. This allows the Large Language Model (LLM) to "shapeshift" into the most specialized expert for the task at hand without reloading the entire base model.

## 🧠 The Concept: Adapters as Tools

In standard agentic workflows, an LLM selects a tool (like a calculator or web search) to solve a problem. Shapeshifter evolves this concept:

1.  **The Router (Agent):** An intelligent router analyzes the incoming query.
2.  **The Tools (Adapters):** specialized LoRA adapters (e.g., `coding_adapter`, `creative_writing_adapter`, `medical_adapter`) reside in a directory.
3.  **Hotswapping:** Based on the router's decision, the system physically swaps the active LoRA adapter into the base model memory on the fly.

This approach maintains the speed of a single base model while gaining the specialization of multiple fine-tuned models.

## 🚀 Features

* **Dynamic Hotswapping:** Seamlessly switches between LoRA adapters at runtime without restarting the model.
* **Agentic Routing:** Uses an LLM-based router (OpenAI) to semantically determine the best adapter for the specific input.
* **Efficient Resource Usage:** Loads a single 4-bit quantized base model (Mistral-7B) and swaps only the lightweight adapter weights.
* **Scalable:** Add new "skills" simply by dropping a new adapter folder into the directory.

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd shapeshifter
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Environment Setup:**
    Ensure you have your OpenAI API key set for the router logic:
    ```bash
    export OPENAI_API_KEY="your-api-key-here"
    ```

## 📂 Directory Structure

You must organize your adapters in the following structure so the agent can discover them:

```text
shapeshifter/
│
├── hotswapping_lor.py   # Main script
├── requirements.txt     # Dependencies
└── adapters/            # Directory for your LoRA tools
    ├── coding_v1/       # Adapter 1 folder
    ├── math_solver/     # Adapter 2 folder
    └── creative/        # Adapter 3 folder
⚡ Usage
Run the script using the command line interface. You can specify the input prompt, the base model, and the adapter location.

## Basic Example:
python hotswapping_lor.py --input "Write a Python script to sort a list."


## Specify a custom base model and adapter directory:
python hotswapping_lor.py \
  --base_model "mistralai/Mistral-7B-Instruct-v0.3" \
  --adapter_dir "my_custom_tools" \
  --input "Explain the theory of relativity."


⚙️ How It Works
Initialization: The script loads the base model (Mistral-7B) in 4-bit quantization.

Discovery: It scans the adapters/ folder to register available "tools."

Routing: The input is sent to the Router (GPT), which decides: "Does this input require the 'math_solver' adapter, or should I use the 'default' base model?"

Execution: * If an adapter is chosen, peft hotswaps the weights immediately.

The model generates the response using the specialized personality.

📝 Requirements
Python 3.8+

GPU with support for bitsandbytes (CUDA)

torch, transformers, peft, accelerate, openai

    

# 🏥 Healthcare Chatbot Project

This project implements a medical symptom-checking chatbot that also finds nearby doctors without relying on any paid AI or mapping APIs. 

It uses a TinyLlama-based model fine-tuned on a medical dataset, and OpenStreetMap to find nearby doctors.

## Component Overview

1.  **`train_model_colab.py`**: A Python script designed to be copy-pasted into Google Colab. It uses a free T4 GPU to fine-tune `TinyLlama-1.1B` on a medical conversational dataset using QLoRA. It pushes the final model weights to your Hugging Face account.
2.  **`app.py`**: A Gradio web application that serves as the chat interface. It loads the model, processes user input, and uses the model to give medical advice.
3.  **`utils.py`**: Contains the logic to search for nearby doctors/clinics using the free OpenStreetMap Nominatim API based on the user's location query.
4.  **`requirements.txt`**: The dependencies needed to run the Gradio application.

## How to use this project

### Step 1: Train the AI Model (Google Colab)
This will train the model entirely in the cloud, so your laptop's resources are untouched.
1.  Go to [Google Colab](https://colab.research.google.com/).
2.  Create a new Notebook.
3.  Go to `Runtime` -> `Change runtime type` -> select `T4 GPU`.
4.  Open `train_model_colab.py` from this repository, copy all the code, and paste it into a single cell in your Colab Notebook.
5.  Go to your [Hugging Face Settings](https://huggingface.co/settings/tokens) and create an Access Token with **Write** permissions.
6.  Run the Colab cell. It will ask for your Hugging Face token and your username. Wait for it to finish (approx 30-60 mins).
7.  Once done, the model will be available on your Hugging Face account (e.g., `your-username/healthcare-chatbot-tinyllama`).

### Step 2: Deploy the Web Application (Hugging Face Spaces)
To host the web app for free so anyone can use it without running it locally, we use Hugging Face Spaces.
1.  Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **Create new Space**.
2.  Name your Space, select **Gradio** as the Space SDK, and select the free **CPU basic** hardware. Click Create.
3.  In your new Space, go to the **Files** tab and click **Add file** -> **Upload files**.
4.  Upload `app.py`, `utils.py`, and `requirements.txt` from this repository to your Space.
5.  Go to your Space's **Settings** -> **Variables and secrets** and add a new secret:
    *   **Name**: `MODEL_ID`
    *   **Value**: *The name of your Hugging Face repository from Step 1 (e.g., `your-username/healthcare-chatbot-tinyllama`)*. If you skip this, it defaults to the base TinyLlama model.
6.  Wait for the Space to 'Build'. Once finished, your chatbot is live!

### Example Prompts to Try
*   *Symptom Analysis*: "I've been feeling nauseous and dizzy for the past two days, along with a mild headache. What could this be?"
*   *Doctor Search*: "Find a doctor near Seattle" or "Are there any clinics near 90210?"

### Disclaimer
*This chatbot generates responses using an AI model trained on historical medical conversations. It does not provide certified medical advice and should not replace a real doctor.*

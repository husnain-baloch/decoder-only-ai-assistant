# Decoder-only AI Assistant

A decoder-only Transformer fine-tuned with causal language modeling on
[Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
(2,000-example subset, 1 epoch).

- Model: https://huggingface.co/husssnnain/my-assistant
- Live demo: https://huggingface.co/spaces/husssnnain/ai-assistant-streamlit

## Run locally
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Limitations
Small model trained on limited data. It can give wrong facts.

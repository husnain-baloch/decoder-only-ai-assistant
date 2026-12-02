import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "husssnnain/my-assistant"

st.set_page_config(page_title="AI Assistant", page_icon="🤖")
st.title("🤖 AI Assistant")

@st.cache_resource
def load():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.eval()
    return tok, model

tok, model = load()
max_new = st.sidebar.slider("Max new tokens", 32, 300, 128)
temp = st.sidebar.slider("Temperature", 0.1, 1.5, 0.7)
question = st.text_area("Ask something:", height=120)

if st.button("Generate") and question.strip():
    prompt = f"### Instruction:\n{question}\n### Response:\n"
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=True,
            temperature=temp, top_p=0.9, repetition_penalty=1.1,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            eos_token_id=tok.eos_token_id)
    st.write(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())

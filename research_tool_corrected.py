import streamlit as st
import pandas as pd
import json
from datetime import datetime
import time

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False

st.set_page_config(page_title="Yoruba Medical Translation Research", page_icon="📚")
st.title("📚 Yoruba Medical Translation Research System")
st.markdown("### AI Translation → Native Speaker Validation → Research Metrics")

if "pending_translations" not in st.session_state:
    st.session_state.pending_translations = []
if "rated_translations" not in st.session_state:
    st.session_state.rated_translations = []

@st.cache_resource
def load_nllb_model():
    if not AI_AVAILABLE:
        st.error("Install: pip install torch transformers sentencepiece")
        return None, None
    try:
        with st.spinner("Loading AI model..."):
            model_name = "facebook/nllb-200-distilled-600M"
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            return tokenizer, model
    except Exception as e:
        st.error(f"Failed: {e}")
        return None, None

def ai_translate(text, source_lang="eng_Latn", target_lang="yor_Latn"):
    if not AI_AVAILABLE:
        return "[AI NOT AVAILABLE]"
    tokenizer, model = load_nllb_model()
    if tokenizer is None:
        return "[Model failed]"
    try:
        tokenizer.src_lang = source_lang
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        target_id = tokenizer.convert_tokens_to_ids(target_lang)
        with torch.no_grad():
            generated = model.generate(**encoded, forced_bos_token_id=target_id, max_length=128, num_beams=5)
        return tokenizer.decode(generated[0], skip_special_tokens=True)
    except Exception as e:
        return f"[Error: {e}]"

def detect_language(text):
    yoruba_chars = set('ṣẹọàèìòùáéíóú')
    if yoruba_chars.intersection(set(text.lower())):
        return "yor_Latn", "Yoruba"
    return "eng_Latn", "English"

def tab_researcher():
    st.header("AI Translation Generator")
    user_input = st.text_area("Enter medical phrase:", height=100)
    direction = st.radio("Direction:", ["Auto-detect", "English → Yoruba", "Yoruba → English"])
    category = st.selectbox("Category:", ["general", "symptoms", "pain", "medication"])
    
    if st.button("Translate", type="primary"):
        if not user_input:
            st.error("Enter text")
            return
        if not AI_AVAILABLE:
            st.error("Install: pip install torch transformers sentencepiece")
            return
        
        with st.spinner("Translating..."):
            if direction == "Auto-detect":
                src_code, src_name = detect_language(user_input)
                tgt_code = "yor_Latn" if src_code == "eng_Latn" else "eng_Latn"
                tgt_name = "Yoruba" if src_code == "eng_Latn" else "English"
            elif direction == "English → Yoruba":
                src_code, src_name, tgt_code, tgt_name = "eng_Latn", "English", "yor_Latn", "Yoruba"
            else:
                src_code, src_name, tgt_code, tgt_name = "yor_Latn", "Yoruba", "eng_Latn", "English"
            
            translation = ai_translate(user_input, src_code, tgt_code)
            back = ai_translate(translation, tgt_code, src_code)
            
            st.success("Done!")
            st.write(f"**Original ({src_name}):** {user_input}")
            st.write(f"**Translation ({tgt_name}):** {translation}")
            st.write(f"**Back:** {back}")
            
            st.session_state.pending_translations.append({
                "id": len(st.session_state.pending_translations) + 1,
                "source": user_input,
                "translation": translation,
                "back": back,
                "category": category
            })

def tab_native_speaker():
    st.header("Native Speaker Rating")
    if not st.session_state.pending_translations:
        st.info("No pending translations")
        return
    current = st.session_state.pending_translations[0]
    st.write(f"**Original:** {current['source']}")
    st.write(f"**Translation:** {current['translation']}")
    
    with st.form("rating"):
        score = st.slider("Rating", 1, 5, 3)
        if st.form_submit_button("Submit"):
            st.session_state.rated_translations.append({**current, "score": score})
            st.session_state.pending_translations.pop(0)
            st.success("Rated!")
            st.rerun()

def tab_statistics():
    st.header("Statistics")
    if not st.session_state.rated_translations:
        st.info("No ratings yet")
        return
    df = pd.DataFrame(st.session_state.rated_translations)
    st.metric("Total Rated", len(df))
    if 'score' in df.columns:
        st.metric("Average Score", f"{df['score'].mean():.1f}/5")
    st.dataframe(df)

tab1, tab2, tab3 = st.tabs(["1. Translator", "2. Rating", "3. Statistics"])
with tab1:
    tab_researcher()
with tab2:
    tab_native_speaker()
with tab3:
    tab_statistics()

with st.sidebar:
    st.metric("Pending", len(st.session_state.pending_translations))
    st.metric("Rated", len(st.session_state.rated_translations))
    st.success("AI Ready") if AI_AVAILABLE else st.error("Install AI packages")


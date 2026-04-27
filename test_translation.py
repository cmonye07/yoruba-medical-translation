from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

print("Step 1: Loading model...")
model_name = "facebook/nllb-200-distilled-600M"

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    print("Step 2: Model loaded successfully!")
    
    # Test English to Yoruba
    text = "Where does it hurt?"
    print(f"\nStep 3: Translating: '{text}'")
    
    tokenizer.src_lang = "eng_Latn"
    encoded = tokenizer(text, return_tensors="pt")
    
    generated = model.generate(
        **encoded,
        forced_bos_token_id=tokenizer.lang_code_to_id["yor_Latn"],
        max_length=128
    )
    
    result = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"Yoruba translation: {result}")
    
    # Test Yoruba to English
    yoruba_text = "Nibo ni o ti n dun ọ?"
    print(f"\nStep 4: Translating: '{yoruba_text}'")
    
    tokenizer.src_lang = "yor_Latn"
    encoded = tokenizer(yoruba_text, return_tensors="pt")
    
    generated = model.generate(
        **encoded,
        forced_bos_token_id=tokenizer.lang_code_to_id["eng_Latn"],
        max_length=128
    )
    
    result = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"English translation: {result}")
    
except Exception as e:
    print(f"ERROR: {e}")
    print(f"Error type: {type(e).__name__}")

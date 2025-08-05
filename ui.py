import streamlit as st
import requests

st.title("📚 Aplikasi LLM end to end")
st.markdown("<small>by Anugrah Aidin Yotolembah</small>", unsafe_allow_html=True)

mode = st.selectbox("Pilih Mode:", ["pretrained", "finetuned"])
prompt = st.text_area("Masukkan Prompt:")
few_shot = st.checkbox("Gunakan Few-Shot Prompting?")

if st.button("Generate"):
    with st.spinner("Memproses..."):
        response = requests.post("http://localhost:8000/generate", json={
            "prompt": prompt,
            "mode": mode,
            "csv_path": "",  # CSV akan ditentukan di backend
            "few_shot": few_shot
        })
        if response.status_code == 200:
            result = response.json()
            st.success("Output:")
            st.write(result.get("result", result))
        else:
            st.error(f"Gagal memproses permintaan. Status code: {response.status_code}")

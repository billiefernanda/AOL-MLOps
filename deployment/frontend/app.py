import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Deteksi Penyakit Daun Sawit", page_icon="🌴")
st.title("Deteksi Penyakit Daun Kelapa Sawit")
st.write("Upload gambar daun kelapa sawit untuk mengetahui apakah daun sehat atau sakit.")

uploaded = st.file_uploader("Pilih gambar daun", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    st.image(uploaded, caption=uploaded.name)

    if st.button("Prediksi"):
        with st.spinner("Memproses gambar..."):
            try:
                response = requests.post(
                    API_URL,
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60,
                )
                response.raise_for_status()
            except requests.exceptions.ConnectionError:
                st.error("Backend belum menyala. Jalankan dulu: uvicorn main:app --reload")
                st.stop()
            except requests.exceptions.RequestException as e:
                st.error(f"Terjadi kesalahan: {e}")
                st.stop()

        data = response.json()
        label = data["class"]
        confidence = data["confidence"]

        if "sehat" in label.lower() or "healthy" in label.lower():
            st.success(f"Hasil: **{label}** ({confidence:.2%})")
        else:
            st.error(f"Hasil: **{label}** ({confidence:.2%})")

        st.progress(confidence)
        st.subheader("Probabilitas tiap kelas")
        for name, prob in data["probabilities"].items():
            st.write(f"{name}: {prob:.2%}")

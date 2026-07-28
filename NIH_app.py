import streamlit as st
from PIL import Image

from utils import load_model, predict_image
from gradcam import generate_gradcam
from vector_rag import load_chunks, build_index, retrieve
from gemini_api import generate_summary
from pdf_report import create_pdf


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI Chest X-ray Disease Detection",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 AI Chest X-ray Disease Detection")

st.write(
    "NIH ChestX-ray14 | ResNet18 + Vector RAG + Gemini AI"
)

st.divider()

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def get_model():
    return load_model()

model = get_model()


# =====================================================
# LOAD VECTOR DATABASE
# =====================================================

@st.cache_resource
def load_vector_database():

    chunks = load_chunks()

    index, embeddings = build_index(chunks)

    return chunks, index


chunks, index = load_vector_database()


# =====================================================
# FILE UPLOADER
# =====================================================

uploaded_file = st.file_uploader(

    "Upload Chest X-ray",

    type=["png", "jpg", "jpeg"]

)

# =====================================================
# START PREDICTION
# =====================================================

if uploaded_file:

    image = Image.open(uploaded_file)

    results = predict_image(image, model)

    col1, col2 = st.columns(2)

    # ==============================================
    # ORIGINAL IMAGE
    # ==============================================

    with col1:

        st.subheader("🩻 Original Chest X-ray")

        st.image(
            image,
            use_container_width=True
        )

    # ==============================================
    # TOP 3 DISEASES
    # ==============================================

    with col2:

        st.subheader("🏆 Top 3 Predicted Diseases")

        medals = ["🥇", "🥈", "🥉"]

        for medal, item in zip(medals, results[:3]):

            st.success(

                f"{medal} {item['disease']}  ({item['score']*100:.2f}%)"

            )

    st.divider()

    # ==============================================
    # GRAD CAM
    # ==============================================

    st.subheader("🔥 Grad-CAM Explainability")

    gradcam = generate_gradcam(
        model,
        image
    )

    st.image(

        gradcam,

        caption="Grad-CAM Heatmap",

        use_container_width=True

    )

    st.divider()

    # ==============================================
    # VECTOR RAG
    # ==============================================

    st.subheader("📚 Retrieved Medical Knowledge")

    query = " ".join(

        [x["disease"] for x in results[:3]]

    )

    retrieved_chunks = retrieve(

        query,

        chunks,

        index,

        top_k=3

    )

    for chunk in retrieved_chunks:

        st.info(chunk)

    st.divider()

    # ==============================================
    # GEMINI SUMMARY
    # ==============================================

    st.subheader("🤖 Gemini AI Medical Summary")

    predicted_text = "\n".join(

        [

            f"{x['disease']} ({x['score']*100:.2f}%)"

            for x in results[:3]

        ]

    )

    retrieved_text = "\n\n".join(

        retrieved_chunks

    )

    try:

        summary = generate_summary(

            predicted_text,

            retrieved_text

        )

        st.success("AI Summary Generated Successfully")

        st.write(summary)

    except Exception as e:

        summary = "Summary generation failed."

        st.error(e)

    st.divider()

    # ==============================================
    # ALL PROBABILITIES
    # ==============================================

    st.subheader("📊 All Disease Probabilities")

    for item in results:

        st.write(

            f"**{item['disease']}**"

        )

        st.progress(

            float(item["score"])

        )

        st.write(

            f"{item['score']*100:.2f}%"

        )

    st.divider()

    # ==============================================
    # PDF REPORT
    # ==============================================

    st.subheader("📄 Download Medical Report")

    pdf_file = create_pdf(

        predictions=results,

        retrieved_chunks=retrieved_chunks,

        summary=summary

    )

    with open(pdf_file, "rb") as pdf:

        st.download_button(

            label="📥 Download AI Report",

            data=pdf,

            file_name="AI_Chest_Xray_Report.pdf",

            mime="application/pdf"

        )

    st.success("✅ Report Ready")
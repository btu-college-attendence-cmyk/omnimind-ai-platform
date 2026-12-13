import os
import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
from router import MasterAIRouter

load_dotenv()

st.set_page_config(
    page_title="OmniMind AI Studio",
    page_icon="🔮",
    layout="wide"
)

router = MasterAIRouter()

st.title("🔮 OmniMind AI Studio & API Gateway")
st.caption("Your custom-branded master AI platform powered by top 10 free AI models with automatic failover routing.")

with st.sidebar:
    st.header("🔑 API Keys & Credentials")
    os.environ["GEMINI_API_KEY"] = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    os.environ["GROQ_API_KEY"] = st.text_input("Groq API Key", value=os.getenv("GROQ_API_KEY", ""), type="password")
    os.environ["OPENROUTER_API_KEY"] = st.text_input("OpenRouter API Key", value=os.getenv("OPENROUTER_API_KEY", ""), type="password")

    st.markdown("---")
    st.markdown("### 🎛️ Routing Preferences")
    models_list = ["auto"] + [m["id"] for m in router.pool.get_available_models()]
    selected_model = st.selectbox("Model Selection", models_list)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)
    max_tokens = st.slider("Max Tokens", 256, 4096, 1024)

tab1, tab2, tab3 = st.tabs(["💬 AI Playground", "⚡ Model Pool Status", "📊 Gateway Analytics"])

with tab1:
    st.subheader("Interactive AI Generation Playground")
    prompt_input = st.text_area("Enter your prompt or coding task:", placeholder="e.g., Write a secure FastAPI authentication middleware in Python")

    if st.button("🚀 Generate Response", type="primary"):
        if not prompt_input.strip():
            st.error("Please enter a prompt.")
        else:
            with st.spinner("Master AI router analyzing and querying backend free model pool..."):
                try:
                    res = router.route_and_execute(
                        prompt=prompt_input,
                        model_preference=selected_model,
                        temperature=temperature,
                        max_tokens=max_tokens
                    )

                    col1, col2 = st.columns(2)
                    col1.metric("Model Used", res.model_used)
                    col2.metric("Response Latency", f"{res.latency_ms} ms")

                    st.subheader("Generated Output:")
                    st.markdown(res.response)
                except Exception as e:
                    st.error(f"Generation error: {e}")

with tab2:
    st.subheader("Top 10 Free AI Models Connected in Backend")
    models_df = pd.DataFrame(router.pool.get_available_models())
    st.dataframe(models_df, use_container_width=True)
    st.info("💡 All 10 models run on official free tiers or local runtimes with zero usage fees.")

with tab3:
    st.subheader("API Gateway Analytics & Latency Benchmark")
    # Sample analytics chart
    chart_data = pd.DataFrame({
        "Model": ["Gemini 2.5 Flash", "Groq Llama 3 70B", "Groq Mixtral", "OpenRouter Llama 3", "Gemini Pro"],
        "Avg Latency (ms)": [320, 180, 210, 450, 750]
    })
    fig = px.bar(chart_data, x="Model", y="Avg Latency (ms)", title="Model Response Speed Comparison", color="Model")
    st.plotly_chart(fig, use_container_width=True)

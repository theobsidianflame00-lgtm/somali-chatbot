import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Somali Chatbot", page_icon="🤖")
st.title("💬 Somali AI Chatbot")
st.write("Chat with a Somali AI bot using a multilingual pretrained model!")

# Load pretrained model (cached to avoid reloading)
@st.cache_resource
def load_model():
    return pipeline("text-generation", model="Davlan/afro-xlmr-base")

chatbot = load_model()

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Bot:** {msg['content']}")

# User input
user_input = st.text_input("You:", placeholder="Type your message in Somali here...")

if st.button("Send"):
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        reply = chatbot(user_input, max_length=50, do_sample=True, top_k=50)[0]["generated_text"]
        st.session_state.messages.append({"role": "bot", "content": reply})
        st.markdown(f"**Bot:** {reply}")
    else:
        st.warning("Please enter a message before sending.")

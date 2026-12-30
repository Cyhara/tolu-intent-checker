import json
import re
import joblib
import streamlit as st

# Required so joblib can unpickle the custom tokenizer saved in tolu_intents.joblib
def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9₦ ]", " ", text)
    return text.split()

with open("model_card.json", "r", encoding="utf-8") as f:
    card = json.load(f)

with open("intents_v2.json", "r", encoding="utf-8") as f:
    intents_data = json.load(f)

responses = {i["tag"]: i["responses"] for i in intents_data["intents"]}
PIDGIN_MARKERS = {"abeg", "una", "dey", "wetin", "don", "how far", "fit", "wahala"}

def is_pidgin(text):
    t = text.lower()
    return any(w in t for w in PIDGIN_MARKERS)

st.set_page_config(page_title="Tolu · Cyhara Fashion Assistant", page_icon="🧵")
st.title("🧵 Tolu · Cyhara Fashion Intent Chatbot")
st.caption(f"Live Model: **v{card['version']}** · Updated {card.get('date', '')} · 13 intents (English & Pidgin)")
st.write("Ask Tolu about catalog, prices, tailoring, delivery, hours, or shop location.")

@st.cache_resource
def load_model():
    return joblib.load("tolu_intents.joblib")

model = load_model()

if "user_msg" not in st.session_state:
    st.session_state.user_msg = ""

col1, col2, col3 = st.columns(3)
with col1:
    if st.button("Price (Pidgin)"):
        st.session_state.user_msg = "abeg how much be ankara gown"
with col2:
    if st.button("Location"):
        st.session_state.user_msg = "abeg where una shop dey?"
with col3:
    if st.button("Out of scope"):
        st.session_state.user_msg = "what is the weather in Lagos"

message = st.text_input(
    "Your message",
    key="user_msg",
    placeholder="e.g. abeg how much be ankara gown",
)

if st.button("Send to Tolu") and message.strip():
    probs = model.predict_proba([message])[0]
    best_idx = probs.argmax()
    intent = model.classes_[best_idx]
    confidence = probs[best_idx]

    options = responses.get(intent, ["Sorry, I didn't understand. Please message us on WhatsApp."])
    reply = options[1] if (is_pidgin(message) and len(options) > 1) else options[0]

    st.success(f"**Tolu:** {reply}")
    st.caption(f"Detected intent: `{intent}` ({confidence:.0%} confident)")

    top3_idx = probs.argsort()[::-1][:3]
    top3_scores = {model.classes_[i]: float(probs[i]) for i in top3_idx}
    st.bar_chart(top3_scores)

st.caption(f"Model v{card['version']} · {card.get('trained_on', '156 labelled examples across 13 intents')}")

import streamlit as st
import joblib

# Page configuration-should be first in file everytime
st.set_page_config(
    page_title="ScamShield",
    page_icon="🛡️",
    layout="centered"
)
#Loading model
model=joblib.load("models/scamshield_model.pkl")
#Detection history
if "history" not in st.session_state:
    st.session_state.history=[]
#Sidebar
st.sidebar.title("🛡️ ScamShield")
theme=st.sidebar.radio(
    "Choose Theme",["Dark","Light"]
)
page=st.sidebar.radio(
    "Navigation",["Home","History","About"]
)
#Theme colors
if theme=="Dark":
    bg="#0B1120"
    text="white"
else:
    bg="#F1F5F9"
    text="#0F172A"
#Apply basic styling
st.markdown(f"""
<style>
.stApp{{
    background-color:{bg};
    color:{text};
}}
</style>""",unsafe_allow_html=True
)

#Home Page
if page=="Home":
    st.title("🛡️ ScamShield")
    st.subheader("SMS Spam Detection System")

    st.write(
        "Enter an SMS message to identify potential spam. "
    )

    # Message input
    message = st.text_area(
        "Enter your message:",
        placeholder="Paste your SMS message here...",
        key="message"
    )

    # Button
    if st.button("Analyze Message"):
        if message.strip() == "":
            st.warning("Please enter a message first.")
        else:
            prediction=model.predict([message])[0]
            if prediction==1:
                result="Spam"
                st.error("⚠️ SPAM MESSAGE DETECTED!")
                st.write("This message may be unwanted or suspicious.")

            else:
                result="Ham"
                st.success("✅ THIS MESSAGE IS HAM")
                st.write("Our model classified this message as genuine.")

            #saving prediction data
            st.session_state.history.append({
                "message":message,
                "result":result
            })
    if st.button("Clear message"):
        st.session_state.message = ""#accessing message key of text area box
        st.rerun()
#History Page
elif page=="History":
    st.title("Detection History")
    if len(st.session_state.history)==0:
        st.info("No messages analysed yet.")
    else:
        for item in st.session_state.history:
            st.write("Message:",item["message"])
            st.write("Result:",item["result"])
            st.divider()
        if st.button("Clear History"):
            st.session_state.history=[]
            st.rerun()
#About Page
elif page == "About":

    st.title("About ScamShield")

    st.write("""
    ScamShield is an SMS classification application
    built using Machine Learning and Natural Language Processing.

    Technologies used:
    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF
    - LinearSVC
    - Streamlit
    """)

    st.write("Model Accuracy: 98.07%")
    st.write("Model Precision: 97.44%")
    st.write("Model Recall: 87.02%")
    st.write("Model F1-score: 91.94%")

    st.warning(
        "A Ham prediction does not guarantee that a message is safe."
    )
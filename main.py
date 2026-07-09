import os
import streamlit as st
from constants import google_api_key
from langchain_google_genai import ChatGoogleGenerativeAI

os.environ["GOOGLE_API_KEY"] = google_api_key

st.title("LangChain Demo with Gemini")

input_text = st.text_input("Search the topic you want")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.8
)

if input_text:
    response = llm.invoke(input_text)
    st.write(response.content)
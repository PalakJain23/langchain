import os
import streamlit as st

from constants import google_api_key
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain
from langchain.memory import ConversationBufferMemory

os.environ["GOOGLE_API_KEY"] = google_api_key

st.title("Celebrity Search Results")

input_text = st.text_input("Search the celebrity")

# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.8
)

# Prompt 1
first_input_prompt = PromptTemplate(
    input_variables=["name"],
    template="Tell me about celebrity {name}"
)

person_memory = ConversationBufferMemory(
    input_key="name",
    memory_key="chat_history"
)

chain = LLMChain(
    llm=llm,
    prompt=first_input_prompt,
    output_key="person",
    memory=person_memory,
    verbose=True
)

# Prompt 2
second_input_prompt = PromptTemplate(
    input_variables=["person"],
    template="When was {person} born?"
)

dob_memory = ConversationBufferMemory(
    input_key="person",
    memory_key="chat_history"
)

chain2 = LLMChain(
    llm=llm,
    prompt=second_input_prompt,
    output_key="dob",
    memory=dob_memory,
    verbose=True
)

# Prompt 3
third_input_prompt = PromptTemplate(
    input_variables=["dob"],
    template="Mention 5 major world events around {dob}."
)

descr_memory = ConversationBufferMemory(
    input_key="dob",
    memory_key="description_history"
)

chain3 = LLMChain(
    llm=llm,
    prompt=third_input_prompt,
    output_key="description",
    memory=descr_memory,
    verbose=True
)

parent_chain = SequentialChain(
    chains=[chain, chain2, chain3],
    input_variables=["name"],
    output_variables=["person", "dob", "description"],
    verbose=True
)

if input_text:
    result = parent_chain.invoke({"name": input_text})

    st.write(result)

    with st.expander("Person"):
        st.info(person_memory.buffer)

    with st.expander("Major Events"):
        st.info(descr_memory.buffer)
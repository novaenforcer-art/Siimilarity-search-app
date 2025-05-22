import streamlit as st
import os 
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

st.set_page_config(page_title="Langchain Faiss", page_icon=":guardsman:")
st.header("Similar word search using Langchain and FAISS")

embeddings = HuggingFaceEmbeddings()

from langchain.document_loaders import CSVLoader

import utils.transport
import utils.session
loader = CSVLoader(file_path="mydata.csv", csv_args={
    'delimiter': ',',
    'quotechar': '"',
    'fieldnames': ['words']
})

data = loader.load()

print(data)

db = FAISS.from_documents(data, embeddings)

def get_text():
    input_text = st.text_input("you:", key= input)
    return input_text

user_input = get_text()
submit = st.button("Find")

if submit:
    docs = db.similarity_search(user_input)
    st.subheader("Results")
    st.text(docs[0].page_content)
    st.text(docs[1].page_content) 


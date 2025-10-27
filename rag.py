import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv

class RAG:
    def __init__(self, index_name="pybookidx"):
        load_dotenv()
        self.index_name = index_name
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = PineconeVectorStore(
            index_name=index_name, embedding=self.embeddings
        )
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.7,
            max_output_tokens=512,
        )

    def load_files(self, super_folder):
        pdf_files = glob.glob(f"{super_folder}/*.pdf")
        pages = []
        for file_path in pdf_files:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            pages.extend(documents)
        return pages

    def create_chunks(self, pages):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", " ", ""]
        )
        chunks = splitter.split_documents(pages)
        return chunks

    def add_documents(self, chunks):
        if not chunks:
            return False
        res = self.vectorstore.add_documents(chunks)
        return True

    def run_query(self, query):
        prompt = PromptTemplate(
            template="""You are a knowledgeable book reader.
                        Use the context to answer clearly and accurately with Example if needed.
                        Context:
                        {context}
                        Question:
                        {question}
                        Answer:""",
            input_variables=["context", "question"],
        )
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        rag_chain = (
            {
                "context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
                "question": RunnablePassthrough(),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        result = rag_chain.invoke(query)
        return result


from flask import Flask, request, jsonify
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from gpt4all import GPT4All


vectorstore = FAISS.load_local("faiss_index", embedding=OpenAIEmbeddings())

model = GPT4All("gpt4all-falcon")


app = Flask(__name__)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "")


    retriever = vectorstore.as_retriever()
    relevant_text = retiever.get_relevant_documents(user_message)


    response = model.generate(f"Based on the book, {relevant_text}: {user_message}", max_tokens=200)

    return jsonify({"reply": response})

if __name__ == "__main__":
    app.run(debug=True)
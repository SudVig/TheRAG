from flask import Flask, request, jsonify
from rag import RAG
import os
from flask_cors import CORS
app = Flask(__name__)
CORS(app)
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Initialize RAG once
rag = RAG(index_name="pybookidx")

# Ensure uploads folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/upload", methods=["POST"])
def upload():
    if "uploaded_file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["uploaded_file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    filename = file.filename
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # Process once after upload
    pages = rag.load_files(UPLOAD_FOLDER)
    chunks = rag.create_chunks(pages)
    rag.add_documents(chunks)

    return jsonify({"message": f"✅ File '{filename}' uploaded and processed"}), 200


@app.route("/query", methods=["POST"])
def get_query():
    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"error": "Query is required"}), 400

    query = data["query"]
    answer = rag.run_query(query)
    return jsonify({"answer": answer}), 200


if __name__ == "__main__":
    app.run(debug=True)

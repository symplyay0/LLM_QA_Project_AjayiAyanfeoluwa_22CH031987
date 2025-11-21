from flask import Flask, render_template, request
import google.generativeai as genai
import os

app = Flask(__name__)

# Configure Gemini API
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

@app.route("/", methods=["GET", "POST"])
def home():
    processed_question = None
    api_response = None

    if request.method == "POST":
        user_question = request.form.get("question", "")

        # Basic preprocessing
        processed_question = user_question.lower()

        try:
            model = genai.GenerativeModel("gemini-pro")
            response = model.generate_content(processed_question)
            api_response = response.text
        except Exception as e:
            api_response = f"Error: {str(e)}"

    # Render template with variables
    return render_template(
        "index.html",
        processed_question=processed_question,
        api_response=api_response
    )

if __name__ == "__main__":
    app.run(debug=True)

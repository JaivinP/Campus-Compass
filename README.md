# 📍 Campus Compass 

Campus Compass is an interactive Streamlit application that helps students discover clubs that align with their interests, skills, and experiences. The app leverages **AWS Bedrock** LLMs and **RAG (Retrieval-Augmented Generation)** techniques to provide personalized club recommendations based on a student’s resume or inputted interests.

---

## Features

* **Resume-based recommendations**: Upload a PDF resume, and the app extracts text to understand your skills and experiences.
* **Interest-based recommendations**: Input keywords or interests (e.g., robotics, music, sustainability) to get relevant clubs.
* **AI-enhanced suggestions**: Uses AWS Bedrock and embeddings to provide detailed, personalized explanations for each club.
* **Dynamic campus themes**: Change the campus from a dropdown menu (UCLA, UC Berkeley, USC, Stanford, Yale, MIT), which updates the app’s background color accordingly.
* **Structured output**: Recommendations follow a consistent format:

  ```
  - Club Name
  Type: Category1 / Category2
  Description: one paragraph describing the club, its activities, and why it matches the student's resume/interests
  ```

---

## Installation

1. **Clone the repository**:

```bash
git clone https://github.com/yourusername/campus-compass.git
cd campus-compass
```

2. **Create a virtual environment (optional but recommended)**:

```bash
python3 -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

4. **Prepare your datasets**:

* Place your `ucla_clubs.csv` inside a `datasets/` folder.
* Ensure it contains the following columns:

  * `OrganizationName`
  * `OrganizationWebSite`
  * `Category1Name`
  * `Category2Name`
  * `LLMDescription`

---

## Usage

1. **Run the Streamlit app**:

```bash
streamlit run app.py
```

2. **Select your campus** from the dropdown. The app background color will change to match the selected university.

3. **Upload your resume (PDF)** or **type your interests** in the input box.

4. Click **"Get Recommendations"**.

5. View personalized club recommendations displayed in **Markdown format**, showing the club name, type, description, and why it matches your skills/interests.

---

## How It Works

1. **Resume / interests input**: Extract text from a PDF resume using `PyPDF2`, or use text input from the user.
2. **Embedding & retrieval**: Convert club information into embeddings with `BedrockEmbeddings` and store in a FAISS index.
3. **RAG pipeline**: Retrieve the top-k most relevant clubs based on similarity to the student input.
4. **LLM recommendations**: Pass the retrieved clubs and student info to AWS Bedrock LLM for expanded, personalized explanations.
5. **Consistent formatting**: Outputs are structured with the club name as a bullet and the rest as a descriptive paragraph.

---

## Requirements

* Python 3.9+
* Streamlit
* pandas
* boto3
* PyPDF2
* langchain_community
* AWS account with Bedrock access

---

## Customization

* **Change campus colors**: Modify the `campus_colors` dictionary.
* **Adjust max recommendations**: Change `max_results` in the Streamlit slider or hardcoded variable.
* **Increase output tokens**: Adjust `max_tokens` in the `generate_conversation` function for longer LLM responses.

---

## Notes

* Ensure your AWS credentials are configured via `aws configure` or environment variables.
* The app works best with PDFs that have selectable text (not scanned images).
* Use **low temperature** (0.2–0.3) for more consistent LLM outputs.

---

## License

MIT License – feel free to use and modify for educational purposes.

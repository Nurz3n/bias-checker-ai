How to Run the Project.
1. Open the project folder
2. Create a virtual environment
In the terminal:
python -m venv venv

Activate it: 
.\.venv\Scripts\Activate.ps1

If blocked, run:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

3. Install dependencies
pip install -r requirements.txt

4. Train the model
python train_babe.py
This will:
load the BABE dataset
fine-tune DistilBERT
save the model in:

5. Run the app
python -m streamlit run app.py

How to Use
Paste a paragraph or article into the text box
Click Analyze
View:
overall bias result
number of flagged sentences
highlighted biased sentences with confidence scores

Model Info
Model: DistilBERT (transformer-based deep learning)
Task: Binary classification (Biased vs Neutral)
Dataset: BABE (Bias Annotations By Experts)
Language: English


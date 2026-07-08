

EduPro Student Segmentation
A Streamlit-based machine learning project for learner segmentation and personalized course recommendation
using the EduPro online learning platform dataset.
Project overview
This project analyzes student enrollment behavior, builds learner-level features, applies K-Means clustering for
segmentation, and recommends courses based on learner profiles and segment patterns.
The app is built with Python and Streamlit, and it uses an Excel dataset as the primary data source.
Project structure
edupro-student-segmentation/
nnn app.py
nnn requirements.txt
nnn README.md
nnn EduPro Online Platform.xlsx
nnn venv/
## Features
- Load EduPro data from Excel
- Clean and transform learner transaction data
- Create learner-level behavioral features
- Segment learners using K-Means clustering
- Evaluate cluster quality using silhouette score
- Visualize learner segments with Plotly
- Recommend courses based on learner segment and preferences
Technologies used
## • Python
## • Streamlit
## • Pandas
- NumPy
## • Scikit-learn
## • Plotly
- OpenPyXL
Setup in VS Code
- Open the project folder

Open the `edupro-student-segmentation` folder in Visual Studio Code.
- Create virtual environment
If not already created, run:
python -m venv venv
- Activate virtual environment
## Command Prompt
venv\Scripts\activate
PowerShell
.\venv\Scripts\Activate.ps1
## Git Bash
source venv/Scripts/activate
- Install dependencies
pip install -r requirements.txt
- Run the Streamlit app
streamlit run app.py
## Dataset
The project uses:
- `EduPro Online Platform.xlsx`
Make sure this file is kept in the project root folder so the app can read it directly.
## Notes
- The `venv/` folder is used only for local development.
- Do not upload the `venv/` folder to GitHub.
- Upload only source files, dataset file if allowed, and `requirements.txt`.
Recommended GitHub upload
Upload these files:
## • `app.py`
## • `requirements.txt`

- `README.md`
- `EduPro Online Platform.xlsx` (only if your submission rules allow dataset upload)
Do not upload:
## • `venv/`
## • `__pycache__/`
- temporary files
Future improvements
- Add more recommendation logic
- Try other clustering algorithms
- Improve feature engineering
- Deploy the app on Streamlit Community Cloud
## Author
Project created for EduPro learner segmentation and recommendation analysis.
1. Save the goemotions datasets in a folder as training_data inside the same folder as the script
Link:https://github.com/TIRP-Avengers/SNAtoolbox/tree/main/data

2. Save the processed data and requirements inside the same folder as the script
Link: https://github.com/TIRP-Avengers/SNAtoolbox/blob/main/data/processed/messages_nlp_corpus_priv.csv
Link: https://github.com/TIRP-Avengers/SNAtoolbox/blob/main/data/processed/messages_preprocessed_public.csv
https://github.com/TIRP-Avengers/SNAtoolbox/blob/main/requirements.txt

3. Install Required Python Modules

pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m spacy download en_core_web_md

4. Run the Python Scripts

python reporting.py
python ai_module.py



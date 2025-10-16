1. Folder structure of the module
parent_folder/
├─ models/                           (will be created after running model_training.py)
│  └─ goemotions_model.joblib        # trained bundle (will be created after running model_training.py)
├─ data/
│  ├─ edge_list_2000Q1.csv
│  ├─ edge_list_2000Q2.csv
│  ├─ ...
│  ├─ goemotions_1
│  ├─ goemotions_2
│  └─ goemotions_3
├─ messages_nlp_corpus_priv.csv 
├─ messages_preprocessed_public.csv
├─ model_training.py                 # trains a model on goemotions data and produces go_emotions_model.joblib
├─ ai_module.py                      # runs the module with the trained model and produces insight csv files
├─ sna_metrics_calc.py               # builds node_metrics.csv from /data/ edge lists
├─ run_insights.py                   # scoring, signals, clustering, semantic components
└─ reporting.py                      # interactive report (Dash + Plotly)


3. Install Required Python Modules

pip install -U pandas numpy scikit-learn joblib matplotlib
pip install -U plotly dash dash-table
pip install -U networkx jinja2

4. Run the Python Scripts

python sna_metrics.cal.py         # creates node metrics
python model_training.py          # creates the model.joblib
python ai_module.py               # creates the insight csv files
python reporting.py               # runs the intereactive dashboard using insight csv files




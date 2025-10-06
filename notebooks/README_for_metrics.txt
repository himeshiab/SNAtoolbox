1. Install Python

You need Python 3.10+ installed.

Windows:
Download from https://www.python.org/downloads/windows/
MacOS:
Install via https://www.python.org/downloads/macos/

2. Verify the installation

Use these code in Powershell or Terminal:
python --version
or
python3 --version

3. Install Required Python Modules

Run these commands inside your terminal:
pip install pandas
pip install networkx
pip install matplotlib

4. Run the Python Script

Make sure that the quarterly edge list datasets are in the same folder as the script (SNA_metrics_calc.py). You can obtain the dataset file from GitHub under ./data/processed/outputs/slices_quarter
URL Link: https://github.com/TIRP-Avengers/SNAtoolbox/tree/main/data/processed/outputs/slices_quarter

Then run these commands:

Windows (PowerShell/Command Prompt):
python SNA_metrics_calc.py

MacOS/Linux:
python3 SNA_metrics_calc.py
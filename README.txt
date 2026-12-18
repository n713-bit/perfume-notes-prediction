PERFUME NOTES PREDICTION - PROJECT GUIDE
========================================

CONTENTS
--------
app.py                  Streamlit application and machine-learning code
perfumes_cleaned.csv    Cleaned perfume dataset
requirements.txt        Required Python packages
run_windows.bat         Easy launcher for Windows
run_mac_linux.sh        Launcher for macOS / Linux

WHAT THE PROJECT DOES
---------------------
It predicts likely:
1. Top notes
2. Heart notes
3. Base notes

The model uses perfume house, concentration, fragrance family, secondary family,
character, seasons, and time of day.

Algorithm:
- TF-IDF for converting text characteristics into numerical features.
- One-vs-Rest Logistic Regression for multi-label classification.
- A separate model is trained for top, heart, and base notes.

IMPORTANT
---------
The prediction is an estimate based on patterns in this dataset, not a guarantee
of the actual ingredients of a perfume. The displayed scores are ranking scores,
not calibrated probabilities.

REQUIREMENTS
------------
1. Install Python 3.10 or newer.
2. During Python installation on Windows, enable "Add Python to PATH".
3. Internet is required only the first time to install the libraries.
   After the packages are installed, the app can run locally.

RUN ON WINDOWS
--------------
1. Extract the project ZIP into a normal folder.
2. Open the extracted folder.
3. Double-click run_windows.bat.
4. Wait for the browser page to open.
5. If it does not open automatically, copy the Local URL shown in the terminal
   (usually http://localhost:8501) into your browser.

RUN ON macOS / LINUX
--------------------
1. Open Terminal inside the extracted project folder.
2. Run:
      chmod +x run_mac_linux.sh
      ./run_mac_linux.sh

MANUAL RUN
----------
Open a terminal in the project folder and run:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

TROUBLESHOOTING
---------------
- If "python is not recognized", install Python and enable Add Python to PATH.
- If pip installation fails, check the internet connection and run the install
  command again.
- Keep app.py and perfumes_cleaned.csv in the same folder.
- Do not rename the CSV file unless you also change DATA_PATH in app.py.
- Close the terminal window to stop the application.

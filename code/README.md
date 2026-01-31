# PCB Defects
Prerequisites
- Python 3.x
- Install project requirements (`pip install -r requirements.txt`)

Steps
1. Download the dataset from:
  https://www.kaggle.com/datasets/akhatova/pcb-defects

2. Unzip the dataset into the project `data/` folder (create it if missing).
  - Linux / macOS:
    ```bash
    unzip pcb-defects.zip -d data
    ```
  - Windows (PowerShell):
    ```powershell
    Expand-Archive -Path pcb-defects.zip -DestinationPath data
    ```

3. Run the scripts in this order from the repository root:
  ```bash
  python code/convert_data_to_yolo_format.py
  python code/train.py
  python code/eval_metrics.py
  python code/infer.py
  ```

Notes
- Ensure `code/` and `data/` are at the repository root.
- Adjust Python command/environment as needed (e.g. `python3`, virtualenv).
- Check each script for required config or paths before running.
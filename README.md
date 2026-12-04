# Machine Learning for Multi-Fault Diagnosis in Electric Drive Motors

**Author:** Torin Schraven (ID: 662064142)

## Project Description & Objective
Electric vehicle drivetrains and industrial automation systems rely on electric drive motors operating under dynamic speed and load regimes. This project implements a modular, supervised machine learning pipeline that fuses synchronous stator phase current and housing vibration telemetry to classify four motor health states—**Healthy**, **Outer Race Defect**, **Inner Race Defect**, and **Complex/Mixed Faults**—while optimizing for low inference latency on embedded motor controllers via Recursive Feature Elimination (RFE).

## Dataset Used
* **Source:** Paderborn University Condition Monitoring of Electric Drives Dataset ([Bearing Data Center](https://groups.uni-paderborn.de/kat/BearingDataCenter/))
* **4-Bearing Test Subset (~650 MB):** `K001.rar` (Healthy), `KA01.rar` (Outer Race), `KI01.rar` (Inner Race), and `KB23.rar` (Mixed Fault).

## Instructions to Run
1. Install Python dependencies:
   ```bash
   sudo apt-get update && sudo apt-get install -y unar
   pip install -r requirements.txt
   ```
2. Install unrar to unpack .rar dataset files:

   sudo apt-get update && sudo apt-get install -y unrar
 ^^^ this may not work in all cases to ensure that patool can access .rar
      if it doesnt, run: 

      sudo rm -f /etc/apt/sources.list.d/yarn.list

      then 

      sudo apt-get update

      then finally, 

      sudo apt-get install -y unar p7zip-full
      
3. Download the 4-bearing test subset and run the full pipeline:
   ```bash
   python main.py --download-test --all --download-dir ~/Downloads
   ```

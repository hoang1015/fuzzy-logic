# Fuzzy rainfall detection and estimation | Baseline V1

Station 48820 · 3,672 hourly records · May–September 2026

The model estimates rainfall at the same hour as the inputs. It learns thresholds on May–July, selects four of five votes by August F1, then uses 537 fuzzy rules and centroid defuzzification for positive detections. September was examined previously. Rain labels come from DWD MOSMIX model output.

## Run

From the repository root with Python 3, run `python -m pip install -r requirements.txt` then `python run.py`. Alternatively open Baseline_V1.ipynb in Colab, run all cells and upload the unchanged CSV from data when prompted. Assertions check this specific baseline.

## September results

33 true positives, 171 false alarms, 26 missed rain hours and 490 true negatives. Accuracy 72.64%, precision 16.18%, recall 55.93%, F1 25.10%. Always predicting dry achieves 91.81% accuracy but misses all rain. See results/ for detailed metrics and predictions.

![September comparison](results/prediction_comparison.png)

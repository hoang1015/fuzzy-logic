# Report: two small Mamdani fuzzy systems for rain at Noi Bai airport

The report is `report.pdf` (Word file: `report.docx`). Figs. 3 to 7, which show data or results, each have their own program. Figs. 1 and 2 are drawings of the design, without data, and have none.

## Draw a figure

Python 3.9 or newer with three packages:

    pip install numpy pandas "matplotlib>=3.7"

Then run one program, from any folder:

    python report/code/fig5_threshold.py

It computes everything again from the data files, prints the numbers behind the figure, saves the figure as PNG and PDF in `report/figures`, and opens it in a window. This takes 2 to 10 seconds. Keep the folder `code` together: the programs share `fuzzy_rain.py`, `comparison.py`, and the folder `data`.

| In the report | Program |
|---|---|
| Fig. 3, inference for one hour | `code/fig3_inference_example.py` |
| Fig. 4, output of System 2 | `code/fig4_output_surface.py` |
| Fig. 5, choice of the limit | `code/fig5_threshold.py` |
| Fig. 6, comparison of the methods | `code/fig6_comparison.py` |
| Fig. 7, three days of heavy rain | `code/fig7_rain_event.py` |
| Tables II to V, all rules, and most other numbers in the text (those about Figs. 3, 5, 6 and 7 are printed by the programs of these figures) | `code/tables.py` |
| All of them, one after another | `code/run_all.py` |

The two fuzzy systems are in `code/fuzzy_rain.py`; its comments give the numbers of the equations in the report. The methods for comparison are in `code/comparison.py`. `code/check_with_scikit_fuzzy.py` builds both systems again with the toolbox scikit-fuzzy and compares the answers (needs `pip install scikit-fuzzy scipy networkx`).

## Data

All data are in `code/data`; nothing is downloaded. `make_data.py` lists the columns and shows how the files were made from the files of the whole project.

- Airport weather reports and rain gauges: NOAA, [GHCNh](https://doi.org/10.25921/jp3d-3v19)
- Hourly rainfall: ERA5, Copernicus Climate Change Service, by way of [Open-Meteo](https://open-meteo.com)
- Forecasts: ECMWF [open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) (CC BY 4.0), until January 2023 from [WeatherBench 2](https://doi.org/10.1029/2023MS004019)

Two methods for comparison are not computed again here, because they need the whole project: the large system and Baseline V1. Their answers were saved in `code/data/saved_answers.csv.gz`.

Baseline V1 has an F1 score of 0.218 here and 0.251 in its own README. Here it is judged by the airport reports, there by the labels it was made with.

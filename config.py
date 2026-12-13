from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, MODELS = ROOT/"data/raw", ROOT/"data/processed", ROOT/"models"
FIGS, RES = ROOT/"reports/figures", ROOT/"reports/stage_outputs"
SEED = 42
SUCCESS_MULTIPLE = 2.0      # success = revenue > 2 x budget
MIN_MONEY = 10_000          # budget/revenue below this are treated as data errors
LAG_DAYS = 180              # earlier films count as "known" only 180 days after release
TRIALS = 40

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.predict import predict_obesity

taban = {
    "Gender": "Female", "Age": 22, "family_history_with_overweight": "yes",
    "FAVC": "no", "FCVC": 2.0, "NCP": 3.0, "CAEC": "Sometimes",
    "SMOKE": "no", "CH2O": 2.0, "SCC": "no", "FAF": 1.0, "TUE": 1.0,
    "CALC": "no", "MTRANS": "Public_Transportation",
}

for boy, kilo in [(1.70, 40), (1.65, 45.5), (1.70, 70), (1.60, 120), (1.60, 150)]:
    girdi = {**taban, "Height": boy, "Weight": kilo}
    bki = kilo / (boy * boy)
    print(f"Boy {boy}, kilo {kilo}, BKI {bki:.1f} -> {predict_obesity(girdi)}")




    
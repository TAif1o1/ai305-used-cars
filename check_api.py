"""Exercise both Flask routes without starting a server or container."""
import json
from pathlib import Path
import pandas as pd
import joblib
from app import create_app
from data import ROOT, MODELS, RESULTS

def main():
    app=create_app()
    client=app.test_client()
    checks=[]
    for route,target in [("/predict/price","Price"),("/predict/class",app.config["CLASS_TARGET"])]:
        pipe=joblib.load(MODELS/f"{target}.joblib")
        rows=pd.read_csv(RESULTS/f"{target}_predictions.csv").dropna(subset=list(pipe.feature_names_in_))
        source=rows.iloc[0]
        payload=json.loads(source[list(pipe.feature_names_in_)].to_json())
        file=ROOT/"examples"/(target+".json")
        file.write_text(json.dumps(payload,indent=2))
        expected=source.predicted
        response=client.post(route,json=payload)
        out=response.get_json()
        assert response.status_code==200 and out["target"]==target
        if target=="Price":
            assert abs(out["prediction"]-float(expected))<=.011 and out["currency"]=="SAR"
        else:
            assert out["prediction"]==expected
        checks.append(dict(route=route,case="held-out prediction parity",status=200,source_index=int(source.source_index),
                           request=payload,response=out,actual=source.actual.item() if hasattr(source.actual,"item") else source.actual))
        variants=[("omitted field", {k:v for k,v in payload.items() if k!="Year"},400),
                  ("extra target",dict(payload,**{target:"invalid"}),400),
                  ("out-of-range year",dict(payload,Year=500),400),
                  ("all null",dict.fromkeys(payload),400),
                  ("unseen make",dict(payload,Make="UnseenManufacturer"),200),
                  ("missing engine",dict(payload,Engine_Size=None),200)]
        for case,item,status in variants:
            res=client.post(route,json=item)
            assert res.status_code==status,(case,res.data)
            checks.append(dict(route=route,case=case,status=res.status_code,response=res.get_json()))
        res=client.post(route,data="{bad json",content_type="application/json")
        assert res.status_code==400
        checks.append(dict(route=route,case="malformed JSON",status=400,response=res.get_json()))
    (RESULTS/"api_checks.json").write_text(json.dumps(checks,indent=2))
    print(f"{len(checks)} local Flask requests passed.")
if __name__=="__main__":
    main()


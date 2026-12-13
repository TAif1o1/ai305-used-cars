"""Two local inference routes using the trained pipelines and their saved schemas."""
import json
import math
from numbers import Real
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from data import MODELS, NUMERIC

def create_app():
    app=Flask(__name__)
    manifest=json.loads((MODELS/"manifest.json").read_text())
    by_target={m["target"]:m for m in manifest}
    # Select the classification service by training CV only. The targets answer different questions.
    classifier=max((m for m in manifest if m["target"]!="Price"),key=lambda m:m["cv_score"])["target"]
    active={k:joblib.load(MODELS/f"{k}.joblib") for k in ("Price",classifier)}
    app.config["CLASS_TARGET"]=classifier

    def infer(target):
        data=request.get_json(silent=True)
        if not isinstance(data,dict):
            return jsonify(error="Supply a JSON object."),400
        columns=by_target[target]["features"]
        missing=sorted(set(columns)-set(data))
        extra=sorted(set(data)-set(columns))
        if missing or extra:
            return jsonify(error="Unexpected input schema.",missing=missing,extra=extra),400
        bounds={"Year":(1886,2027),"Engine_Size":(0.1,20),"Mileage":(0,1_000_000)}
        row={}
        for key in columns:
            value=data[key]
            if value is None:
                row[key]=np.nan
            elif key in NUMERIC:
                lo,hi=bounds[key]
                if (isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value)
                    or not lo<=value<=hi or (key=="Year" and value!=int(value))):
                    return jsonify(error=f"Invalid {key}. Supply a number in [{lo}, {hi}] or null."),400
                row[key]=value
            elif isinstance(value,str) and value.strip():
                row[key]=value.strip()
            else:
                return jsonify(error=f"Invalid {key}. Supply a label or null."),400
        if all(pd.isna(v) for v in row.values()):
            return jsonify(error="Provide at least one observed feature."),400
        prediction=active[target].predict(pd.DataFrame([row],columns=columns))[0]
        if target=="Price":
            return jsonify(target=target,prediction=round(float(prediction),2),currency="SAR")
        return jsonify(target=target,prediction=str(prediction))

    @app.get("/")
    def explorer():
        return send_from_directory(app.root_path, "AI305_Car_Explorer.html", max_age=0)

    @app.post("/predict/price")
    def price():
        return infer("Price")

    @app.post("/predict/class")
    def classify():
        return infer(classifier)
    return app


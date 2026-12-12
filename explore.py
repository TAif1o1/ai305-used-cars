"""Reproduce the full raw audit and training-only feature comparisons."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score
from data import load_data, RESULTS, NUMERIC, CATEGORICAL

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    raw,d,groups,split=load_data(parser.parse_args().csv)
    RESULTS.mkdir(exist_ok=True)
    price=pd.to_numeric(raw.Price,errors="coerce")
    audit={
        "raw_records":len(raw),"raw_columns":len(raw.columns),"duplicate_rows":raw.duplicated().sum(),
        "duplicate_links":raw.Link.duplicated().sum(),"duplicates_except_link":raw.drop(columns="Link").duplicated().sum(),
        "negotiable_text":raw.Price.eq("Negotiable").sum(),"zero_prices":price.eq(0).sum(),
        "positive_below_2000":price.between(1,1999).sum(),"mileage_over_million":raw.Mileage.gt(1_000_000).sum(),
        "train_rows":split.eq("train").sum(),"test_rows":split.eq("test").sum(),
        "train_groups":groups[split=="train"].nunique(),"test_groups":groups[split=="test"].nunique(),
        "cross_split_groups":len(set(groups[split=="train"]) & set(groups[split=="test"]))}
    pd.Series(audit,name="count").to_csv(RESULTS/"audit.csv")
    profile=pd.DataFrame({"raw_type":raw.dtypes.astype(str),"observed":raw.count(),
                          "missing":raw.isna().sum(),"distinct_observed":raw.nunique()})
    profile.to_csv(RESULTS/"raw_profile.csv")
    raw[NUMERIC].assign(Price=price).describe().T.to_csv(RESULTS/"raw_numeric.csv")
    cats=CATEGORICAL+["Negotiable","Condition"]
    counts=[]
    for col in cats+["Link"]:
        freq=raw[col].astype("string").fillna("(missing)").value_counts()
        if col=="Link":
            continue  # identifiers are summarized in the raw profile
        counts.extend(dict(feature=col,value=v,count=n,share=n/len(raw)) for v,n in freq.items())
    pd.DataFrame(counts).to_csv(RESULTS/"raw_categories.csv",index=False)
    train=d.loc[split=="train"].copy()
    priced=train.dropna(subset="Price")
    correlations=[]
    for col in NUMERIC:
        pair=priced[[col,"Price"]].dropna()
        correlations.append(dict(feature=col,n=len(pair),pearson=pair[col].corr(pair.Price),
                                 spearman=pair[col].corr(pair.Price,method="spearman")))
    pd.DataFrame(correlations).to_csv(RESULTS/"price_correlations.csv",index=False)
    summaries=[]
    for col in cats+NUMERIC:
        groups_for_price=(pd.qcut(priced[col],q=5,duplicates="drop").astype("string")
                          if col in NUMERIC else priced[col].astype("string")).fillna("(missing)")
        s=priced.groupby(groups_for_price).Price.agg(["size","median","mean","min","max"]).reset_index()
        s.columns=["level","n","median_SAR","mean_SAR","min_SAR","max_SAR"]
        s.insert(0,"feature",col)
        summaries.append(s)
    pd.concat(summaries).to_csv(RESULTS/"price_by_feature.csv",index=False)
    # Price is binned among observed positive prices. Negotiated listings have no observed
    # price; excluding missing pairs prevents the missing-price flag leaking Negotiable.
    binned={}
    for col in NUMERIC+["Price"]:
        binned[col]=pd.qcut(train[col],q=10,duplicates="drop").astype("string")
    for col in cats:
        binned[col]=train[col].astype("string")
    associations=[]
    for target in cats:
        for feature,val in binned.items():
            if feature==target: continue
            pair=pd.concat([binned[target].rename("y"),val.rename("x")],axis=1).dropna()
            varying=pair.y.nunique()>1 and pair.x.nunique()>1
            score=adjusted_mutual_info_score(pair.y,pair.x) if varying else np.nan
            associations.append(dict(target=target,feature=feature,n=len(pair),AMI=score))
    pd.DataFrame(associations).sort_values(["target","AMI"],ascending=[True,False]).to_csv(
        RESULTS/"categorical_associations.csv",index=False)
    pd.crosstab(raw.Negotiable,raw.Price.eq("Negotiable"),rownames=["Negotiable"],
                colnames=["Price_is_text_Negotiable"]).to_csv(RESULTS/"negotiation_check.csv")
    for name in ["Gear_Type","Options"]:
        pd.crosstab(split, d[name],dropna=False).to_csv(RESULTS/f"{name}_distribution.csv")
if __name__=="__main__":
    main()


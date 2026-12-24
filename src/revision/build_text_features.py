"""Calculate date-safe latent semantic novelty and a policy-language contrast."""
from collections import Counter,defaultdict
from datetime import datetime
import json
import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from build_panel import DATA, END, ROOT, base


EASE = "保持流动性合理充裕 降低社会综合融资成本 降低存款准备金率 降息 信贷增长 加强逆周期调节"
TIGHT = "收紧流动性 防止信贷过快增长 提高存款准备金率 加息 政策利率上调 抑制通胀"
KEYS = ("growth","inflation","communication")
FEATURES = tuple(f"latent_novelty_{g}" for g in KEYS) + tuple(f"latent_count_{g}" for g in KEYS)
FEATURES += ("policy_language_contrast","policy_language_available")


def clean_body(ps, count, length):
    text="".join(ps[:count])[:length]
    text=re.sub(r"[0-9０-９]+(?:[\.．][0-9０-９]+)?","数",text)
    return re.sub(r"[^\u4e00-\u9fff]+","",text)


def corpus():
    for row in base.read_rows(DATA/"official_release_ledger.csv"):
        if not row["local_document"]:
            continue
        _, ps = base.official_content(ROOT/row["local_document"],"国家统计局")
        kind = row["indicator"]
        group = "growth" if base.INDICATORS[kind] in ("pmi","gdp") else "inflation"
        yield (row["published_at_cst"],kind,group,row["trade_date"],clean_body(ps,5,1800),row["source_url"])
    pbc=ROOT/"人民银行与中国货币网"
    days={e["source_url"]:e["trade_date"] for e in base.read_rows(DATA/"official_evidence.csv")
          if e["topic"]=="communication"}
    for row in base.read_rows(pbc/"文件索引.csv"):
        if row["类别"] not in base.COMMUNICATION or row["来源网址"] not in days:
            continue
        _,ps=base.official_content(pbc/row["本地相对路径"],"人民银行")
        yield (row["网页显示时间"],row["类别"],"communication",days[row["来源网址"]],
               clean_body(ps,8,4000),row["来源网址"])


def unit(vectors):
    norms=np.linalg.norm(vectors,axis=1,keepdims=True)
    return np.divide(vectors,norms,out=np.zeros_like(vectors),where=norms>0),norms[:,0]>0


def compare(text,history,policy):
    if len(history)<4:
        return None,None
    words=TfidfVectorizer(analyzer="char",ngram_range=(2,3),min_df=2,norm="l2",sublinear_tf=True)
    X=words.fit_transform(history)
    r=min(12,len(history)-1,X.shape[1]-1)
    if r<2:
        return None,None
    latent=TruncatedSVD(n_components=r,random_state=20261102,n_iter=7)
    V=latent.fit_transform(X)
    anchors=[EASE,TIGHT] if policy else []
    incoming,valid=unit(latent.transform(words.transform([text,*anchors])))
    prior, prior_valid=unit(V[-4:])
    if not valid[0] or not prior_valid.any():
        return None,None
    cosine=float(np.clip(np.max(prior[prior_valid]@incoming[0]),-1,1))
    tone=float((incoming[1]-incoming[2])@incoming[0]) if policy and valid[1:].all() else None
    return 1-cosine,tone


def main():
    panel=list(base.read_rows(DATA/"official_news_panel.csv"))
    result={r["trade_date"]:dict.fromkeys(FEATURES,0.0) for r in panel}
    histories=defaultdict(list)
    met=Counter()
    ledger=[]
    with threadpool_limits(limits=1):
        for stamp,kind,group,day,text,source in sorted(corpus(),key=lambda r:(datetime.fromisoformat(r[0]),r[1])):
            if len(text)<24:
                met[group+"_short_or_missing"]+=1
                continue
            time=datetime.fromisoformat(stamp)
            entries=histories[kind]
            earlier=[txt for when,txt in entries if when<time][-40:]
            novelty,tone=compare(text,earlier,group=="communication")
            entries.append((time,text))
            if novelty is None:
                met[group+"_no_basis"]+=1
                continue
            result[day][f"latent_novelty_{group}"]+=novelty
            result[day][f"latent_count_{group}"]+=1
            if tone is not None:
                result[day]["policy_language_contrast"]+=tone
                result[day]["policy_language_available"]+=1
            met[group+"_compared"]+=1
            ledger.append(dict(trade_date=day,published_at=stamp,document_type=kind,history_documents=len(earlier),
                               cosine_novelty=novelty,policy_language_contrast=tone,source_url=source))
    for data in result.values():
        for key in KEYS:
            n=data[f"latent_count_{key}"]
            if n:
                data[f"latent_novelty_{key}"]/=n
        if data["policy_language_available"]:
            data["policy_language_contrast"]/=data["policy_language_available"]
    base.write_rows(DATA/"latent_text_features.csv",[dict(trade_date=d,**f) for d,f in result.items()])
    base.write_rows(DATA/"latent_text_evidence.csv",ledger)
    (DATA/"latent_text_audit.json").write_text(json.dumps(met,ensure_ascii=False,indent=2))
    print(dict(met),flush=True)


if __name__=="__main__":
    main()

"""Render publication-resolution Chinese figures from exact experimental outputs."""
from argparse import ArgumentParser
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"thesis_final/results/metrics.json"
OUT=HERE/"manuscript/figures"
WIDTH=2400
BLACK="#172732"
SLATE="#4c5e69"
GRID="#d7e0e4"
NAVY="#185d7b"
OCHRE="#9d4b2d"
TEAL="#346e64"
LIGHT="#e7f1f3"
CASH="#f4ede3"
COLORS=(NAVY,OCHRE,TEAL)
CJK=Path("/System/Library/Fonts/STHeiti Light.ttc")


@lru_cache(maxsize=None)
def font(size):
    return ImageFont.truetype(str(CJK),size)


def blank(height):
    return Image.new("RGB",(WIDTH,height),"white")


def text(fg,coord,label,size=51,anchor="mm",color=BLACK):
    fg.text(coord,label,font=font(size),anchor=anchor,fill=color)


def line(fg,points,color=BLACK,w=4):
    fg.line(points,fill=color,width=w)


def box(fg,coords,label,fill=LIGHT,size=50):
    fg.rounded_rectangle(coords, radius=26, fill=fill, outline=GRID, width=4)
    x0,y0,x1,y1=coords
    body=label.split("\n")
    center=(y0+y1)/2
    for j,part in enumerate(body):
        text(fg,((x0+x1)/2,center+(j-(len(body)-1)/2)*size*1.45),part,size)


def arrow(fg,a,b,color=SLATE,w=5):
    line(fg,(a,b),color,w)
    angle=math.atan2(b[1]-a[1],b[0]-a[0])
    tips=[b,(b[0]-27*math.cos(angle+.48),b[1]-27*math.sin(angle+.48)),
             (b[0]-27*math.cos(angle-.48),b[1]-27*math.sin(angle-.48))]
    fg.polygon(tips,fill=color)


def save(im,name):
    im.save(OUT/(name+".png"),dpi=(380,380),optimize=True)


def four_cells():
    im=blank(720)
    d=ImageDraw.Draw(im)
    box(d,(132,75,1030,285),"A0  盘前\n股票历史、盘前新闻")
    box(d,(1370,75,2268,285),"A1  盘前\n股票历史、盘前新闻、国债",CASH)
    box(d,(132,435,1030,645),"B0  开盘后\n股票历史、盘前新闻、开盘")
    box(d,(1370,435,2268,645),"B1  开盘后\n股票历史、盘前新闻、开盘、国债",CASH)
    for y in (180,540):
        arrow(d,(1060,y),(1340,y))
        text(d,(1200,y-57),"加入国债",42)
    for x in (581,1819):
        arrow(d,(x,307),(x,411))
        text(d,(x+44,358),"观察开盘",41,"lm")
    save(im,"four_cells")


def news_timeline():
    im=blank(1160)
    d=ImageDraw.Draw(im)
    rows=[
        (365,"早盘公告顺延","6月12日 09:00","6月13日 09:00","6月14日 09:00",
             "6月13日 09:20:30","7天期逆回购公告","归入6月14日"),
        (890,"休市期间公告","11月29日 09:00","11月30日（周六）","12月2日 09:00",
             "11月30日 09:00","制造业PMI发布","归入12月2日")
    ]
    points=(240,1110,2155)
    for y,title,first,middle,last,event,subnote,assignment in rows:
        text(d,(160,y-270),title,62,"lm",NAVY)
        line(d,((180,y),(2210,y)),SLATE,6)
        for x,label in zip(points,(first,middle,last),strict=True):
            line(d,((x,y-22),(x,y+22)),BLACK,5)
            text(d,(x,y+55),label,48,"mt")
        event_x=1380 if title=="早盘公告顺延" else 1110
        arrow(d,(event_x,y-14),(2090,y-14),NAVY,6)
        d.ellipse((event_x-15,y-31,event_x+15,y+1),fill=OCHRE)
        text(d,(event_x,y-130),event,45)
        text(d,(event_x,y-79),subnote,43)
        text(d,(2155,y+147),assignment,49,"mt",NAVY)
    save(im,"news_timeline")


def rolling_timeline():
    im=blank(960)
    d=ImageDraw.Draw(im)
    text(d,(115,110),"第 s 次更新",55,"lm",NAVY)
    box(d,(120,180,1720,355),"过去 1000 个已实现交易日",LIGHT,56)
    box(d,(1735,180,2270,355),"后续 21 日预测",CASH,50)
    text(d,(170,410),"训练窗起点",44,"lm")
    text(d,(1720,410),"首个预测日",44)
    arrow(d,(870,500),(1260,500))
    text(d,(1450,500),"窗口向前移动 21 个有效日",48,"lm")
    text(d,(115,607),"第 s+1 次更新",55,"lm",NAVY)
    box(d,(266,685,1835,860),"保留 979 日并加入刚实现的 21 日",LIGHT,56)
    box(d,(1850,685,2270,860),"下一批预测",CASH,50)
    d.rectangle((120,685,251,860),fill="#edf0f1",outline=GRID,width=4)
    text(d,(185,899),"移出 21 日",41,"mt")
    save(im,"rolling_timeline")


def dashed(d,a,b,color):
    dx,dy=b[0]-a[0],b[1]-a[1]
    distance=math.hypot(dx,dy)
    for start in range(0,int(distance),39):
        last=min(start+23,distance)
        interpolate=lambda v:(a[0]+dx*v/distance,a[1]+dy*v/distance)
        line(d,(interpolate(start),interpolate(last)),color,7)


def marker(d,x,y,color,i):
    s=16
    if i==0:
        d.ellipse((x-s,y-s,x+s,y+s),fill=color)
    elif i==1:
        d.rectangle((x-s,y-s,x+s,y+s),fill=color)
    else:
        d.polygon(((x,y-s-4),(x+s+3,y+s),(x-s-3,y+s)),fill=color)


def annual(old):
    im=blank(1150)
    d=ImageDraw.Draw(im)
    x0,x1,y0,y1=235,2290,170,900
    models=("logit","gbdt","tabpfn")
    labels=("逻辑回归","梯度提升树","TabPFN-v2")
    years=sorted(old["annual"]["tabpfn"])
    def x(i): return x0+(x1-x0)*i/(len(years)-1)
    def y(v): return y1-(v+12)*(y1-y0)/18
    text(d,(x0,71),"开盘后国债增量（千分之一Brier单位）",49,"lm")
    for tick in (-12,-9,-6,-3,0,3,6):
        line(d,((x0,y(tick)),(x1,y(tick))),SLATE if tick==0 else GRID,5 if tick==0 else 3)
        text(d,(x0-35,y(tick)),str(tick),47,"rm")
    line(d,((x0,y0),(x0,y1),(x1,y1)))
    for i,period in enumerate(years):
        text(d,(x(i),959),period,47)
    text(d,((x0+x1)/2,1051),"评价年份",51)
    for i,key in enumerate(models):
        points=[(x(j),y(1000*old["annual"][key][year]["delta_post"])) for j,year in enumerate(years)]
        for a,b in zip(points[:-1],points[1:],strict=True):
            if i==1:
                dashed(d,a,b,COLORS[i])
            else:
                line(d,(a,b),COLORS[i],7)
        for xx,yy in points:
            marker(d,xx,yy,COLORS[i],i)
        anchor=865+482*i
        marker(d,anchor,112,COLORS[i],i)
        text(d,(anchor+37,112),labels[i],48,"lm")
    save(im,"annual_zh")


def layers(old):
    records={r["variant"]:r for r in old["news"] if r["model"]=="tabpfn"}
    im=blank(1040)
    d=ImageDraw.Draw(im)
    x0,x1,y0,y1=405,2270,130,810
    def x(v): return x0+(v+6)*(x1-x0)/10
    d.rectangle((x(-1),y0,x(1),y1),fill=LIGHT)
    for tick in (-6,-4,-2,0,2,4):
        line(d,((x(tick),y0),(x(tick),y1)),SLATE if tick==0 else GRID,5)
        text(d,(x(tick),y1+53),str(tick),47)
    labels=("无新闻","主题","事实","字符文本")
    for i,k in enumerate(("k0","k1","k2","k3")):
        r=records[k]["effects"]["delta_post"]["20"]
        yy=y0+95+155*i
        a,b,p=[x(1000*r[key]) for key in ("low","high","estimate")]
        text(d,(x0-33,yy),labels[i],51,"rm")
        line(d,((a,yy),(b,yy)),NAVY,8)
        for bound in (a,b):
            line(d,((bound,yy-22),(bound,yy+22)),NAVY,5)
        marker(d,p,yy,NAVY,i==3)
    line(d,((x0,y1),(x1,y1)),BLACK,4)
    text(d,((x0+x1)//2,970),"开盘后国债增量（千分之一Brier单位）",51)
    save(im,"layers_zh")


def calibration(old,diag):
    series=diag.get("murphy",{}).get("tabpfn",{}).get("extension")
    if series:
        groups={k:v["bin_counts"] for k,v in series.items()}
        bins=(0,.40,.45,.50,.55,.60,1)
    else:
        data=next(x for x in old["news"] if x["model"]=="tabpfn" and x["variant"]=="k3")
        groups={k:[{"n":v["n"],"mean_probability":v["p"],"frequency":v["y"]}
                   for v in data["metrics"][k]["calibration"]] for k in ("B0","B1")}
        bins=(0,.20,.40,.60,.80,1)
    im=blank(1430)
    d=ImageDraw.Draw(im)
    x0,x1,y0,y1=176,1050,198,1072
    h0,h1=1350,2315
    text(d,(x0,84),"实际上涨比例",53,"lm")
    text(d,(h0,84),"预测交易日数",53,"lm")
    for v in (0,.2,.4,.6,.8,1):
        label=f"{v:.1f}"
        x=x0+(x1-x0)*v
        y=y1-(y1-y0)*v
        line(d,((x0,y),(x1,y)),GRID)
        line(d,((x,y0),(x,y1)),GRID)
        text(d,(x,y1+53),label,47)
        text(d,(x0-32,y),label,47,"rm")
    line(d,((x0,y0),(x0,y1),(x1,y1)))
    dashed(d,(x0,y1),(x1,y0),SLATE)
    highest=max(item["n"] for items in groups.values() for item in items)
    step=max(10,math.ceil(highest/50)*10)
    vertical_top=step*math.ceil(highest/step)
    for n in range(0,vertical_top+1,step):
        y=y1-(y1-y0)*n/vertical_top
        line(d,((h0,y),(h1,y)),GRID)
        text(d,(h0-24,y),str(n),45,"rm")
    line(d,((h0,y0),(h0,y1),(h1,y1)))
    cell=(h1-h0)/(len(bins)-1)
    for j,(a,b) in enumerate(zip(bins[:-1],bins[1:],strict=True)):
        x=h0+(j+.5)*cell
        text(d,(x,y1+42),f"{a:.2f}",37)
        text(d,(x,y1+94),f"至 {b:.2f}",35)
    for i,(key,items) in enumerate(groups.items()):
        XY=[(x0+(x1-x0)*item["mean_probability"],y1-(y1-y0)*item["frequency"])
            for item in items if item["n"]]
        if len(XY)>1:
            line(d,XY,COLORS[i],6)
        for x,y in XY:
            marker(d,x,y,COLORS[i],i)
        for j,item in enumerate(items):
            if item["n"]:
                x=h0+(j+.22+i*.28)*cell
                y=y1-(y1-y0)*item["n"]/vertical_top
                d.rectangle((x,y,x+.26*cell,y1),fill=COLORS[i])
    text(d,((x0+x1)/2,1230),"组内平均预测概率",50)
    text(d,((h0+h1)/2,1230),"预测概率箱",50)
    marker(d,417,1350,NAVY,0)
    text(d,(467,1350),"开盘后不含国债",46,"lm")
    marker(d,1043,1350,OCHRE,1)
    text(d,(1093,1350),"开盘后含国债",46,"lm")
    dashed(d,(1650,1350),(1725,1350),SLATE)
    text(d,(1746,1350),"完全校准线",46,"lm")
    save(im,"calibration_zh")


def main():
    ap=ArgumentParser()
    ap.add_argument("--partial",action="store_true")
    args=ap.parse_args()
    old=json.loads(OLD.read_text())
    diag=HERE/"predictions"/("diagnostics_partial.json" if args.partial else "diagnostics.json")
    OUT.mkdir(exist_ok=True)
    four_cells()
    news_timeline()
    rolling_timeline()
    annual(old)
    layers(old)
    calibration(old,json.loads(diag.read_text()))


if __name__=="__main__":
    main()

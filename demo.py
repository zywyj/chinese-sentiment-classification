"""Build a self-contained local demonstration from compare.py and eval.py outputs."""
import csv
from html import escape
import json
from pathlib import Path


def main():
    root = Path("output")
    report = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    with (root / "grouped/test.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # This case was selected on the seed-42 split. Never substitute a random row.
    if (len(rows) <= 365 or rows[364]["text"] != rows[365]["text"]
            or rows[364]["label"] == rows[365]["label"]
            or rows[364]["prediction"] != rows[365]["prediction"]
            or report["training"]["seed"] != 42):
        raise ValueError("This demo requires the original grouped experiment with seed 42")
    labels = ["负面", "正面"]
    cases = []
    for i in [364, 365]:
        row = rows[i]
        actual, predicted = int(row["label"]), int(row["prediction"])
        cases.append([i, labels[actual], labels[predicted], "正确" if actual == predicted else "错误"])
    keys = ["rbt3", "tfidf_logistic_regression", "tfidf_naive_bayes"]
    data = {
        "quote": escape(rows[364]["text"]),
        "cases": cases, "prob": format(float(rows[364]["negative_probability"]), ".2%"),
        "test": [report["grouped_test"][name] for name in keys],
        "val": [report["validation_thresholds"][k] for k in ["0.40", "0.50", "0.60"]],
    }
    dest = root / "demo.html"
    dest.write_text(PAGE.replace("__INSERT_DATA__", json.dumps(data, ensure_ascii=False)),
                    encoding="utf-8")
    print("Open output/demo.html locally. Do not publish the generated page.")


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>中文评论情感分类 · 现场演示</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f9fc;color:#132e55;font:clamp(16px,1.35vw,22px)/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:4vh 4vw}header,nav,section,.bar{display:flex;gap:1em;align-items:center;flex-wrap:wrap}header{justify-content:space-between;font-size:.89em;color:#405873}button{background:transparent;color:#193e63;cursor:pointer;font:inherit;border:1px solid #c2d4e6;border-radius:7px;padding:.32em .95em}button[aria-pressed=true]{background:#153963;color:#fff;border-color:#153963}button:hover{box-shadow:0 0 0 2px #79b6db}nav{border-bottom:1px solid #bfd0e1;gap:2em;margin-bottom:1.2em}nav button{padding:.55em 0;border:none;border-radius:0;border-bottom:4px solid transparent}nav button[aria-pressed=true]{background:transparent;border-color:#095cb5;color:#095cb5;font-weight:bold}h1{font-size:1.9em;line-height:1.4;margin:.55em 0 .5em}h2{font-size:1.28em;margin:0 0 .6em}
section{align-items:flex-start;gap:4%;margin:1.6em 0}table{width:56%;border-collapse:collapse;text-align:right;background:white;white-space:nowrap}td,th{padding:.8em .6em;border:1px solid #dce6ef}th:first-child,td:first-child{text-align:left}thead{background:#183859;color:white}aside{width:40%}aside p{margin:.5em 0}b{color:#075baa;font-size:1.3em}.bad{color:#a23e1a;background:#fff1e7;font-weight:bold}.good{color:#055b53;background:#dcf4ee;font-weight:bold}
footer{font-size:.86em;color:#4b637a;border-top:1px solid #c5d2df;padding-top:1em}.bar{gap:.7em;min-height:3em}.quote{font-size:1.15em;max-width:44em}
@media(max-width:760px){table,aside{width:100%}aside{margin-top:1em}nav{gap:1em}th,td{padding:.6em .27em}main{padding:2vh 4vw}h1{font-size:1.55em}}
</style></head>
<body><main>
<header><strong>长沙理工大学　 /　 人工智能高级课程答辩</strong><button id="reset">重置</button></header>
<h1>用中文评论筛查差评</h1>
<nav aria-label="演示主题"></nav>
<div class="bar"></div>
<section aria-live="polite"></section>
<footer>本页离线展示已保存的预测结果，不会重新训练或调用在线模型。负面为 0，正面为 1。表格按记录计数，相同原文的记录各计一次。</footer>
</main>
<script>
const data=__INSERT_DATA__;
const $=s=>document.querySelector(s), topics=['测试集对照','同文异标','验证集阈值'];
const buttons=(root,labels,k,select)=>{$(root).replaceChildren();labels.forEach((label,i)=>{let b=document.createElement('button');b.textContent=label;b.setAttribute('aria-pressed',String(i===k));b.onclick=()=>{select(i);$(root).children[i]?.focus()};$(root).appendChild(b)})}
const pct=x=>(x*100).toFixed(2)+'%';
function table(head,rows){return '<table><thead><tr>'+head.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map((x,i)=>i?'<td>'+x+'</td>':'<th scope="row">'+x+'</th>').join('')+'</tr>').join('')+'</tbody></table>'}
function render(i=0,j=i===2?1:0){
buttons('nav',topics,i,k=>render(k))
if(i===1){
$('.bar').innerHTML='<div class="quote">“'+data.quote+'”</div>'
$('section').innerHTML=table(['测试索引','原标签','预测','结果'],data.cases)+'<aside><h2>为什么至少错一条？</h2><p>这两条原文完全相同，RBT3 给出的负面概率都为 <b>'+data.prob+'</b>。同一个判断只能与其中一个标签相符。</p><p>两条都保留计分。索引从 0 开始。</p></aside>'
return}
buttons('.bar',i===0?['RBT3','逻辑回归','朴素贝叶斯']:['0.40','0.50','0.60'],j,k=>render(i,k))
const m=(i===0?data.test:data.val)[j],[[a,b],[c,d]]=m.confusion_matrix;
let extra;
if(i===0){extra='判对 '+(a+d)+' 条，准确率为 <b>'+pct(m.accuracy)+'</b>。宏平均 F1 为 '+m.macro_f1.toFixed(4)+'。'}
else{const [[x,y],[z,w]]=data.val[1].confusion_matrix;extra=j===1?'这是测试时固定使用的阈值。负面概率达到 0.50 就交给客服复核。':'与 0.50 相比，客服'+(j?'少':'多')+'读 '+Math.abs(a+c-x-z)+' 条，'+(j?'少':'多')+'找回 '+Math.abs(a-x)+' 条差评，误报'+(j?'减少':'增加')+' '+Math.abs(c-z)+' 条。'}
const cell=(x,g)=>'<span class="'+(g?'good':'bad')+'">'+x+'</span>'
$('section').innerHTML=table(['原标签','预测负面','预测正面','合计'],[['负面',cell(a,1),cell(b),a+b],['正面',cell(c),cell(d,1),c+d],['合计',a+c,b+d,a+b+c+d]])+'<aside><h2>'+(i===0?'测试集':'验证集')+' · 共 2,035 条</h2><p>原有 '+(a+b)+' 条差评，漏了 <b>'+b+'</b> 条。负面召回率为 '+pct(a/(a+b))+'。</p><p>需要读 '+(a+c)+' 条，其中 <b>'+c+'</b> 条标为正面。负面精确率为 '+pct(a/(a+c))+'。</p><p>'+extra+'</p></aside>';
}
$('#reset').onclick=()=>render()
render()
</script></body></html>'''


if __name__ == "__main__":
    main()

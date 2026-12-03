"""Generate notebooks/Censor_Pipeline_Walkthrough.ipynb (then execute with nbconvert).

    python notebooks/build_notebook.py
    python -m nbconvert --to notebook --execute --inplace notebooks/Censor_Pipeline_Walkthrough.ipynb
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# AI-Powered Auto Censor Screening & Kids-Safe Streaming - walkthrough\n"
       "This notebook walks through the whole project with the saved artefacts: data profiling, EDA, model comparison "
       "for every detector, the rule-based scoring, one full movie analysis (agents, verifier, certificate, manifest) "
       "and the system metrics. Heavy steps (training, screening) are run by the scripts in `src/` - here we load "
       "their outputs so the notebook executes in seconds."),
    code("import sys, json, os\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT)); os.chdir(ROOT)\nimport pandas as pd\nfrom IPython.display import Image, Markdown, display\n"
         "pd.set_option('display.max_colwidth', 80)"),
    md("## 1. Data profiling & cleaning\n"
       "Toxicity text = Jigsaw (EN) + HASOC 2021 (HI) + DravidianLangTech offensive (Tamil / Tanglish). "
       "Cleaning: lower-case, URL / mention / RT removal, repeated-letter squashing, Tanglish/Hinglish spelling "
       "normalisation, de-duplication (also removes cross-split leakage) and texts with conflicting labels dropped; "
       "each source/class capped for balance; 70/15/15 stratified split."),
    code("prof = json.loads(Path('data/processed/toxicity_profile.json').read_text())\n"
         "{k: v for k, v in prof.items() if not isinstance(v, dict)}"),
    code("pd.DataFrame(prof['raw_by_source'], index=['raw rows']).T.join(pd.DataFrame(prof['train_by_source_label'], index=['train']).T)"),
    code("from src.audio.text_clean import clean_text\nfor t in ['RT @user: Dei LOOSU poda naayeee!!! https://t.co/x', 'Shut the f*ck up', 'otha thevudiya']:\n"
         "    print(f'{t!r:45} -> {clean_text(t)!r}')"),
    md("## 2. EDA"),
    code("eda = json.loads(Path('reports/eda_summary.json').read_text(encoding='utf-8'))\n"
         "print('lexicon:', eda['lexicon'])\nprint('word-list hit rate (source|label):', eda['text']['lexicon_hit_rate'])\n"
         "display(Image('reports/figures/eda_text.png'))"),
    code("print(json.dumps(eda['rlvs'], indent=1)[:600])\ndisplay(Image('reports/figures/eda_rlvs_samples.png'))"),
    code("print(eda['weapons']); print(eda['smoking_images'])\ndisplay(Image('reports/figures/eda_weapons.png'))"),
    md("## 3. Models\n### 3.1 Profanity / toxicity (Precision, Recall, F1)"),
    code("tox = pd.read_csv('reports/toxicity_model_comparison.csv'); tox.round(3)"),
    code("display(Image('reports/figures/toxicity_comparison.png')); display(Image('reports/figures/toxicity_confusion.png'))"),
    md("### 3.2 Violence (Accuracy, F1, ROC-AUC per RLVS test clip)"),
    code("pd.read_csv('reports/violence_model_comparison.csv').round(3)"),
    code("display(Image('reports/figures/violence_roc.png')); display(Image('reports/figures/violence_confusion.png'))"),
    md("### 3.3 Object detection (mAP@0.5, Precision, Recall) and smoking"),
    code("p = Path('reports/metrics/detector_weapons.json')\njson.loads(p.read_text()) if p.exists() else 'weapons detector not trained yet'"),
    code("p = Path('reports/smoking_model_comparison.csv')\npd.read_csv(p).round(3) if p.exists() else 'not run'"),
    md("### 3.4 Speech-to-text (WER)"),
    code("p = Path('reports/asr_wer.csv')\npd.read_csv(p).pivot(index='test_set', columns='whisper', values='wer').round(3) if p.exists() else 'not run'"),
    md("## 4. Rule-based severity scoring\n`severity = weight × confidence × duration_factor × frequency_factor`"),
    code("from src.config import SEVERITY_WEIGHTS, CERT_RULES\nfrom src.scoring.severity import score_segments, recommend_certificate\n"
         "print(SEVERITY_WEIGHTS); print(CERT_RULES)\n"
         "demo = [dict(category='strong_abuse', start=10, end=10.6, confidence=0.95, source='audio'),\n"
         "        dict(category='violence', start=40, end=52, confidence=0.82, source='vision'),\n"
         "        dict(category='violence', start=90, end=95, confidence=0.7, source='vision'),\n"
         "        dict(category='smoking_drugs', start=120, end=126, confidence=0.66, source='vision')]\n"
         "scored = score_segments(demo)\npd.DataFrame(scored)[['segment_id','category','duration','confidence','severity_formula','action']]"),
    code("recommend_certificate(scored, duration_sec=600)"),
    md("## 5. One full screening (saved output of the LangChain multi-agent pipeline)"),
    code("from apps.common import list_analyses\nruns = list_analyses(); runs[['title','version','recommended','segments','confirmed','dismissed','processing_sec']]"),
    code("state = json.loads(Path('outputs', runs[runs.title.str.contains('Reel A')].iloc[-1].movie_id, 'analysis.json').read_text(encoding='utf-8'))\n"
         "print(state['recommendation']['certificate'], state['recommendation']['reasons'])\n"
         "pd.DataFrame(state['segments'])[['segment_id','category','source','start','end','confidence','severity_score','status','action']].head(20)"),
    code("pd.DataFrame(state['audio']['words'])[lambda d: d.toxicity_label != 'clean'].head(15)"),
    code("display(Markdown(state['report_md']))"),
    code("json.dumps(state['manifest'], indent=1)[:1500]"),
    md("## 6. System metrics"),
    code("for tag in ('llm', 'rules'):\n    p = Path(f'reports/metrics/system_{tag}.json')\n"
         "    if p.exists():\n        s = json.loads(p.read_text()); s.pop('movie_ids', None); print(tag, s)\n"
         "pm = Path('reports/system_metrics_per_movie_llm.csv')\npm = pm if pm.exists() else Path('reports/system_metrics_per_movie_rules.csv')\n"
         "pd.read_csv(pm) if pm.exists() else None"),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).parent / "Censor_Pipeline_Walkthrough.ipynb"
nbf.write(nb, out)
print(out)

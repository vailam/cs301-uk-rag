"""Reproduce sampled evidence-group recall from evaluation.jsonl.
Usage: python retrieval_sample_metrics.py results/evaluation.jsonl
Gold evidence groups were annotated from corpus text with AI assistance.
A hit means at least one listed relevant chunk in a group was retrieved;
it does not mean all facts needed for the answer were retrieved.
"""
import json,sys,statistics
from pathlib import Path
# Seed 301: 12 single-section and 12 two-section, excluding prompt-development
# and reference-review questions. Alternative chunk IDs within each group.
# Each group denotes a reference evidence section, not a unique required chunk.
GOLD = {
'SIN009': ['syllabus-p001-c004'],
'SIN021': ['prior_learning-p002-c001'],
'SIN016': ['prior_learning-p002-c002'],
'GEN002': ['grading-p005-c005 grading-p005-c006'],
'GEN004': ['attendance-p002-c005 attendance-p002-c006'],
'DEV032': ['academic_standing-p002-c004'],
'GEN003': ['grading-p006-c005 grading-p006-c006'],
'DEV033': ['academic_standing-p002-c005'],
'DEV009': ['examinations-p002-c003 examinations-p002-c004 examinations-p002-c005'],
'SIN010': ['syllabus-p001-c005'],
'DEV045': ['attendance-p003-c000 attendance-p003-c001'],
'GEN007': ['withdrawal-p003-c001'],
'GEN022': ['registration-p002-c001 registration-p002-c002','attendance-p003-c002 attendance-p003-c003'],
'DEV048': ['attendance-p001-c005','examinations-p003-c002'],
'DEV019': ['withdrawal-p002-c003','withdrawal-p003-c000'],
'DEV023': ['withdrawal-p002-c003','withdrawal-p003-c001 withdrawal-p003-c002'],
'GEN023': ['grading-p002-c005','retroactive_withdrawal-p001-c002 retroactive_withdrawal-p001-c003'],
'DEV049': ['examinations-p001-c003','grading-p006-c000'],
'GEN017': ['withdrawal-p003-c001 withdrawal-p003-c002 withdrawal-p003-c003','attendance-p001-c004 attendance-p001-c005'],
'DEV021': ['attendance-p001-c005','withdrawal-p002-c001 withdrawal-p002-c002'],
'GEN019': ['registration-p003-c004','academic_forgiveness-p001-c001 academic_forgiveness-p001-c002 academic_forgiveness-p001-c003 academic_forgiveness-p001-c004 academic_forgiveness-p001-c005'],
'DEV050': ['examinations-p003-c000','attendance-p003-c002 attendance-p003-c003'],
'DEV046': ['academic_standing-p002-c001 academic_standing-p002-c002','academic_standing-p003-c000'],
'DEV018': ['attendance-p001-c005','attendance-p003-c005'],
}
def main():
    rows=[json.loads(l) for l in Path(sys.argv[1]).read_text(encoding='utf-8').splitlines() if l.strip()]
    result={'sample_size':len(GOLD),'annotation':'AI-assisted manual evidence-group mapping; stratified seed 301; 12 questions per answerable category', 'gold_groups':{q:[g.split() for g in groups] for q,groups in GOLD.items()},'methods':{}}
    for method in ('bm25','dense','hybrid'):
        details=[]
        for r in rows:
            q=r['question_id']
            if r['method']!=method or q not in GOLD: continue
            ids=set(r['retrieved_chunk_ids'][:5]); hits=[bool(ids.intersection(g.split())) for g in GOLD[q]]
            details.append({'question_id':q,'hits':hits,'retrieved_chunk_ids':r['retrieved_chunk_ids'][:5]})
        assert len(details)==len(GOLD)
        two=[d for d in details if len(d['hits'])==2]
        single=[d for d in details if len(d['hits'])==1]
        result['methods'][method]={'any_evidence_hit_at_5':sum(any(d['hits']) for d in details),'evidence_group_hits':sum(sum(d['hits']) for d in details),'evidence_group_total':sum(len(d['hits']) for d in details),'single_section_hit_at_5':sum(all(d['hits']) for d in single),'both_section_hit_at_5':sum(all(d['hits']) for d in two),'details':details}
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()

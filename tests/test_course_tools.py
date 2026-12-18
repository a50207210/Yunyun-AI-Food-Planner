from pathlib import Path
from planner import load_foods
from rag_tools import NutritionAssistant
from course_tools import run_once, parse_request
from app import spin_slot, build_app
import pytest
BASE=Path(__file__).resolve().parents[1]
@pytest.fixture
def assistant(): return NutritionAssistant(load_foods(BASE/'data/foods.csv'),BASE/'data/knowledge.json')
def test_two_stage(assistant):
    calls=[]
    def fake(s,u):
        calls.append(u)
        return '{"tool":"calculate_food_nutrition","arguments":{"food_query":"雞胸肉","grams":20}}' if len(calls)==1 else '測試模型回答'
    t=run_once('雞胸肉20公克的熱量',assistant,call=fake)
    assert len(calls)==2 and t['result']['ok'] and 'actual_result' in calls[1]
def test_rag(assistant):
    calls=[]
    def fake(s,u):
        calls.append(u)
        return '{"tool":"search_nutrition_knowledge","arguments":{"query":"營養標示每份"}}' if len(calls)==1 else '測試模型回答'
    t=run_once('營養標示每份',assistant,call=fake)
    assert t['result']['retrieved'] and len(calls)==2
@pytest.mark.parametrize('raw',['{}','[]','{"tool":"x","arguments":[]}'])
def test_invalid(raw):
    with pytest.raises(ValueError): parse_request(raw)
def test_slot():
    assert '牛' not in list(spin_slot('300元',['不吃牛']))[-1]
def test_app(): assert build_app() is not None

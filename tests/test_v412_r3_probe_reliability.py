"""R3 targeted regression: no real network, no real DB or Provider calls."""
import asyncio
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest
from app.services import chat_gateway as gateway, model_directory as directory
from app.services.model_availability import capability_verification_digest, verification_is_current, model_policy_digest
from app.services.model_registry import ModelError
from tests.test_v4_1_verification_probes import make_model, mock_transport, ok_chat
from tests.test_v412_s3_vision_request_contract import model, verified, finish_fixture, ID, REQ, NOW


@pytest.mark.parametrize('feature,budget', [('reasoning',1024),('json_object',256),('tool_calling',512),('streaming',128)])
def test_v2_options_respect_declared_parameters_and_budget(feature,budget):
    m=make_model('local','chat','llama_cpp','qwen3.5-4b',features={'reasoning':'declared',feature:'declared'})
    options=gateway._feature_probe_options(m,feature,request_version=2)
    assert options==dict(max_tokens=budget, thinking='enabled' if feature=='reasoning' else 'disabled',temperature=0.0)
    limited=replace(m,metadata={**m.metadata,'max_output_tokens':32,'generation_parameters':['max_tokens','thinking']})
    assert gateway._feature_probe_options(limited,feature,request_version=2)['max_tokens']==32
    assert 'temperature' not in gateway._feature_probe_options(limited,feature,request_version=2)
    no_controls=replace(m,metadata={**m.metadata,'generation_parameters':['streaming','response_format']})
    if feature!='reasoning':
        assert gateway._feature_probe_options(no_controls,feature,request_version=2)=={}


def test_deepseek_thinking_never_receives_temperature():
    m=make_model('deepseek','chat','deepseek_chat','deepseek-v4-pro',features={'reasoning':'declared'})
    assert gateway._feature_probe_options(m,'reasoning',request_version=2)==dict(max_tokens=1024,thinking='enabled')


@pytest.mark.parametrize('feature', ['reasoning','json_object','tool_calling','streaming'])
def test_historical_feature_evidence_preserved_without_rehash(feature):
    m=model({'features':{feature:'verified'}},purpose='chat')
    original={'digest':gateway.feature_verification_digest(m,feature)}
    m.metadata['feature_verification']={feature:deepcopy(original)}
    assert gateway.feature_states(m)[feature]=='verified'
    assert m.metadata['feature_verification'][feature]==original
    newer={'digest':gateway.feature_verification_digest(m,feature,request_version=2),'request_contract_version':2}
    m.metadata['feature_verification'][feature]=newer
    assert gateway.feature_states(m)[feature]=='verified'
    assert gateway.feature_states(replace(m,metadata={**m.metadata,'max_output_tokens':16}))[feature]=='declared'
    newer['request_contract_version']=999
    assert gateway.feature_states(m)[feature]=='declared'


@pytest.mark.parametrize('feature',['json_object','tool_calling','streaming'])
def test_adding_reasoning_does_not_invalidate_unrelated_new_success(feature):
    m=model({'features':{feature:'verified'}},purpose='chat')
    newer={'digest':gateway.feature_verification_digest(m,feature,request_version=2),'request_contract_version':2}
    m.metadata['feature_verification']={feature:newer}
    changed=replace(m,metadata={**m.metadata,'features':{feature:'verified','reasoning':'declared'}})
    assert gateway.feature_states(changed)[feature]=='verified'


def test_vision_old_and_new_success_evidence_use_own_contract():
    m,row=verified()
    old=deepcopy(m.metadata)
    assert verification_is_current(row,m)
    assert m.metadata==old
    assert gateway.vision_probe_options(m,request_version=2).max_tokens==256
    assert gateway.vision_request_digest(m)!=gateway.vision_request_digest(m,request_version=2)
    evidence={**m.metadata['capability_verification'],'vision_request_contract_version':2,
              'success_vision_request_digest':gateway.vision_request_digest(m,request_version=2)}
    new=replace(m,metadata={'capability_verification':evidence})
    assert verification_is_current(row,new)
    assert not verification_is_current(row,replace(new,metadata={**new.metadata,'max_output_tokens':128}))
    evidence['vision_request_contract_version']=None
    assert not verification_is_current(row,new)


@pytest.mark.parametrize('feature,reply',[('reasoning',{'content':'','reasoning_content':'computed 8'}),
 ('json_object',{'content':'{"value":'}),('tool_calling',{'content':None,'tool_calls':[{'function':{'arguments':'{'}}]})])
def test_incomplete_generation_classified_before_parsing_and_never_retried(feature,reply):
    m=make_model('local','chat','llama_cpp','qwen3.5-4b',features={'reasoning':'declared',feature:'declared'})
    calls=[]
    async def run():
        def handler(req):
            calls.append(req)
            return ok_chat(reply,finish='length')
        async with mock_transport(handler):
            with pytest.raises(ModelError,match='CHAT_OUTPUT_TRUNCATED'):
                await gateway.verify_feature(m,feature)
    asyncio.run(run())
    assert len(calls)==1


@pytest.mark.parametrize('error',['CHAT_OUTPUT_TRUNCATED','PROVIDER_TIMEOUT','PROVIDER_HTTP_429','CHAT_STREAM_INCOMPLETE'])
@pytest.mark.parametrize('prior',['verified','declared'])
def test_feature_interruption_preserves_evidence_and_does_not_promote(error,prior):
    m=model({'features':{'reasoning':prior}},purpose='chat')
    if prior=='verified':
        m.metadata['feature_verification']={'reasoning':{'digest':gateway.feature_verification_digest(m,'reasoning')}}
    m.metadata['feature_attempt']=dict(request_id=str(REQ),feature='reasoning',deadline=(NOW+timedelta(seconds=30)).isoformat(),
        digest=gateway.feature_verification_digest(m,'reasoning',request_version=2),request_contract_version=2)
    row=dict(id=ID,model_metadata=m.metadata,db_now=NOW)
    before=deepcopy(m.metadata)
    with patch.object(directory,'to_model',return_value=m),patch.object(directory,'update_row',new_callable=AsyncMock) as update,patch.object(directory,'record_event',new_callable=AsyncMock) as event:
        result=asyncio.run(directory.finish_feature_verification(None,None,row,'tester',REQ,'reasoning',error))
    after=update.await_args.kwargs['model_metadata']
    assert result=={'status':'uncertain','feature':'reasoning','error':error}
    assert after['features']==before['features'] and after.get('feature_verification')==before.get('feature_verification')
    assert after['feature_last_attempt']['reasoning']['error']==error and 'feature_attempt' not in after
    assert event.await_args.args[3]=='verify_interrupted'
    assert m.metadata==before


@pytest.mark.parametrize('error,status',[('CHAT_OUTPUT_TRUNCATED','uncertain'),('PROVIDER_TIMEOUT','uncertain'),('PROVIDER_HTTP_429','unavailable')])
@pytest.mark.parametrize('prior',[True,False])
def test_base_interruption_never_clears_defaults_or_current_success(error,status,prior):
    m,old=verified() if prior else (model(),{})
    row={**finish_fixture(m),**old,'attempt_id':REQ,'row_version':7,'attempt_deadline':NOW+timedelta(seconds=30),
         'db_now':NOW,'legacy_dimensions':[],'verified_at':NOW if prior else None,'semantic_conflict':False,'is_default':prior,
         'verified_policy':model_policy_digest(m) if prior else None,'verification_status':'verifying'}
    before=deepcopy(row)
    with patch.object(directory,'get_model',new_callable=AsyncMock,return_value=row),patch.object(directory,'to_model',return_value=m),patch.object(directory,'update_row',new_callable=AsyncMock) as update,patch.object(directory,'record_event',new_callable=AsyncMock):
        result=asyncio.run(directory.finish_verification(None,m,'tester',REQ,7,error=error,settings=object()))
    changes=update.await_args.kwargs
    assert result=={'status':status,'error':error}
    assert changes['verification_status']==('verified' if prior else status)
    assert changes['attempt_id'] is None
    assert not {'model_metadata','enabled','is_default','verified_policy','verified_at'}.intersection(changes)
    assert row==before
    if prior:
        assert directory.current_vision_evidence({**row,**changes},m)


def test_completed_wrong_answer_still_fails_not_uncertain():
    m,old=verified()
    row={**finish_fixture(m),**old,'attempt_id':REQ,'row_version':7,'attempt_deadline':NOW+timedelta(seconds=30),
         'db_now':NOW,'legacy_dimensions':[],'is_default':True}
    with patch.object(directory,'get_model',new_callable=AsyncMock,return_value=row),patch.object(directory,'to_model',return_value=m),patch.object(directory,'update_row',new_callable=AsyncMock) as update,patch.object(directory,'record_event',new_callable=AsyncMock):
        result=asyncio.run(directory.finish_verification(None,m,'tester',REQ,7,error='VISION_PROBE_COLOR_MISMATCH',settings=object()))
    assert result['status']=='failed' and result['default_cleared'] is True
    assert update.await_args.kwargs['enabled'] is False

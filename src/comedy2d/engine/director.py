"""Local story director: generate compact story plans, compile to validated engine data."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from src.llm.ollama_client import OllamaClient, OllamaError
from .schema import (BACKGROUNDS, SPEAKERS, CHARACTERS, ACTIONS, EXPRESSIONS,
                     PROP_STATES, SFX, obj, enum, arr, string, validate_episode,
                     EpisodeValidationError)

PLAN_SCHEMA = obj(title=string(100), beats=arr(obj(
    speaker=enum(SPEAKERS), text=string(240), background=enum(BACKGROUNDS),
    actors=arr(obj(character=enum(CHARACTERS), expression=enum(EXPRESSIONS),
                   action=enum(ACTIONS)), 1, 3),
    props=arr(obj(kind=enum(PROP_STATES), state=enum(sorted({s for states in PROP_STATES.values() for s in states}))), 0, 2),
    sound=enum(('', *SFX))), 5, 8))

SYSTEM = ('You direct original absurd short comedy. Return only JSON matching the supplied schema. '
          'Start immediately with a funny premise, escalate visually, end with a surprising punchline. '
          'Use 5 to 8 beats, 55 to 75 spoken English words total. One spoken line per beat. '
          'Bro is overconfident, Dude sensible, Demon supernatural, System disembodied. '
          'Include the speaker in actors unless System. No duplicate actors or prop kinds. '
          'Demon expressions only scary or terrified; other characters never use these. '
          'Choose only registered assets. Maintain continuity across beats. '
          'Prop states by kind: ' + json.dumps(PROP_STATES))

class DirectorError(RuntimeError):
    pass

def compile_plan(plan):
    from .schema import _check
    _check(plan, PLAN_SCHEMA, 'plan')
    words = sum(len(b['text'].split()) for b in plan['beats'])
    if not 50 <= words <= 85:
        raise EpisodeValidationError('plan: use 50 to 85 spoken words')
    if len({b['text'].strip().casefold() for b in plan['beats']}) != len(plan['beats']):
        raise EpisodeValidationError('plan: repeated dialogue')
    beats = []
    for b in plan['beats']:
        actors = sorted(b['actors'], key=lambda a: CHARACTERS.index(a['character']))
        positions = {1: [.5], 2: [.28,.72], 3: [.2,.5,.8]}[len(actors)]
        names = [a['character'] for a in actors]
        if len(set(p['kind'] for p in b['props'])) != len(b['props']):
            raise EpisodeValidationError('plan: duplicate prop kind')
        beats.append(dict(dialogue=dict(speaker=b['speaker'],text=b['text']), background=b['background'],
            actors=[dict(character=a['character'],expression=a['expression'],x=x,y=.64,scale=.85 if len(actors)==3 else 1.05) for a,x in zip(actors,positions)],
            actions=[dict(character=a['character'],action=a['action'],start=0,end=1,intensity=.65) for a in actors],
            props=[dict(id=p['kind'],kind=p['kind'],state=p['state'],x=.5 if len(b['props'])==1 else [.25,.75][i],y=.32,scale=.75,attached_to='') for i,p in enumerate(b['props'])],
            prop_changes=[], contacts=[], camera=dict(mode='two_shot' if len(names)==2 and not b['props'] else 'wide',targets=names,intensity=.5),
            sfx=[dict(name=b['sound'],at=.75,volume=.45)] if b['sound'] else []))
    result = dict(title=plan['title'],beats=beats)
    validate_episode(result)
    return result

def generate_episode(topic, *, client, model, attempts=2):
    if not isinstance(topic,str) or not topic.strip() or len(topic)>500:
        raise ValueError('Topic must contain 1 to 500 characters')
    if not 1 <= attempts <= 3:
        raise ValueError('attempts must be 1 to 3')
    feedback = ''
    for i in range(attempts):
        try:
            plan = client.generate_json('Create a comedy episode from this topic: '+json.dumps(topic)+feedback,
                PLAN_SCHEMA,system=SYSTEM,model=model,options={'temperature':.5,'num_predict':4096,'num_ctx':8192})
            return compile_plan(plan), i+1
        except (EpisodeValidationError, OllamaError) as exc:
            feedback = '\nPrevious attempt failed: '+str(exc)[:300]+'\nGenerate a corrected complete plan.'
    raise DirectorError(f'No valid episode after {attempts} attempts. {feedback}')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('topic'); parser.add_argument('output',type=Path)
    parser.add_argument('--model',default='qwen3:4b'); parser.add_argument('--attempts',type=int,default=2)
    args=parser.parse_args(); start=time.monotonic()
    episode, attempts=generate_episode(args.topic,client=OllamaClient(timeout=240,keep_alive=0),model=args.model,attempts=args.attempts)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=args.output.parent,delete=False) as f:
        tmp=Path(f.name); json.dump(episode,f,indent=2)
    try: os.replace(tmp,args.output)
    finally: tmp.unlink(missing_ok=True)
    print(json.dumps(dict(model=args.model,attempts=attempts,seconds=round(time.monotonic()-start,2),output=str(args.output),title=episode['title']),indent=2))

if __name__=='__main__': main()

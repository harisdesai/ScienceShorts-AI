"""Persistent, explicitly authorized private-upload schedule. One due upload per tick."""
import json
import time
from pathlib import Path
from .publishing import queue, next_episode, upload_next
from .approval import review
from .studio import parse_package
from .engine.batch import digest, save
from src.youtube.uploader import _upload_lock


def schedule_path(package, output):
    series, _ = parse_package(Path(package).read_bytes())
    return Path(output) / series.series_id / 'schedule.json'


def load(package, output):
    p = schedule_path(package, output)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def authorize(package, output, *, confirmed, kids, synthetic, interval, now=None):
    if confirmed is not True or type(kids) is not bool or type(synthetic) is not bool or type(interval) is not int or not 60 <= interval <= 604800:
        raise ValueError('Explicit authorization, disclosures and interval required')
    p = schedule_path(package, output)
    with _upload_lock(p.with_suffix('.lock')):
        series, rows, locked = queue(package, output)
        if locked or next_episode(rows) is None:
            raise ValueError('No eligible episode')
        entries = []
        for r in rows:
            if r['upload'].get('status') == 'completed':
                continue
            if r['upload'] or r['review'] != 'approved' or r['status'] != 'completed':
                raise ValueError('Approve every remaining episode first')
            entries.append({'number':r['number'], 'sha':digest(r['path']), 'metadata':review(package,output,r['number'])['metadata']})
        state = {'status':'active','fingerprint':parse_package(Path(package).read_bytes())[1], 'entries':entries,'kids':kids,'synthetic':synthetic,'interval':interval,'due':time.time() if now is None else now}
        save(p,state)
        return state


def pause(package, output):
    p = schedule_path(package, output)
    with _upload_lock(p.with_suffix('.lock')):
        state = load(package,output)
        if state and state['status']=='active':
            state['status']='paused'; save(p,state)


def tick(package, output, *, now=None, uploader=None):
    p = schedule_path(package,output)
    real_clock = now is None
    now = time.time() if real_clock else now
    with _upload_lock(p.with_suffix('.lock')):
        state = load(package,output)
        if not state or state['status']!='active' or now < state['due']:
            return state
        try:
            if state['fingerprint'] != parse_package(Path(package).read_bytes())[1]:
                raise ValueError('Package changed')
            _, rows, locked = queue(package,output)
            if locked: return state
            remaining = []
            for e in state['entries']:
                r = rows[e['number']-1]
                if r['status']!='completed' or digest(r['path'])!=e['sha'] or r['review']!='approved' or review(package,output,e['number'])['metadata']!=e['metadata']:
                    raise ValueError('Authorized episode changed')
                if r['upload'].get('status')=='completed' and r['upload'].get('video_id') and r['upload'].get('file_sha256')==e['sha']:
                    continue
                if r['upload']: raise ValueError('Uncertain upload; reconcile in YouTube Studio')
                remaining.append(e)
            if not remaining:
                state['status']='completed'
            else:
                candidate=next_episode(rows)
                if candidate is None or candidate['number']!=remaining[0]['number']: raise ValueError('Queue changed')
                e=remaining[0]
                upload_next(package,output,number=e['number'],confirmed=True,made_for_kids=state['kids'],synthetic=state['synthetic'],uploader=uploader,expected=e)
                state['due']=(time.time() if real_clock else now)+state['interval']
                if len(remaining)==1: state['status']='completed'
        except Exception:
            state['status']='blocked'; state['error']='Upload or authorization check failed. Inspect upload records and YouTube Studio before authorizing again.'
        save(p,state)
        return state

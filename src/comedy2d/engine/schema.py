"""Strict, data-only episode contract. Rendering and audio are separate stages."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

CHARACTERS = ('Bro', 'Dude', 'Demon')
SPEAKERS = (*CHARACTERS, 'System')
BACKGROUNDS = ('computer_room', 'park_day', 'park_dark', 'dino_era', 'cyber_3000', 'bedroom')
PROPS = ('computer', 'error_popup', 'time_machine', 'portal', 'sun_breaker', 'ice_block', 'penguin', 'phone_sun', 'ring_light', 'closet_lock', 'bunny_ears')
EXPRESSIONS = ('smug_ram', 'deadpan', 'flex', 'startup', 'panic', 'zero_files', 'scary', 'terrified')
ACTIONS = ('idle', 'run', 'jump', 'fall', 'shiver', 'bounce', 'recoil', 'chase', 'sleep', 'talk', 'facepalm', 'point', 'scratch_head', 'stumble', 'anticipation', 'victory_dance')
CAMERAS = ('wide', 'closeup', 'two_shot', 'zoom', 'shake', 'flash')
SFX = ('ding', 'thud', 'warp', 'roar', 'laser', 'clunk', 'crash', 'ice', 'snap', 'drone', 'boing', 'slam', 'glitch', 'alarm')
PROP_STATES = {
    'computer': ('idle', 'downloading', 'cleaning', 'zero_files'),
    'sun_breaker': ('on', 'off', 'broken'),
    'closet_lock': ('locked', 'unlocked'),
    **{p: ('visible', 'hidden') for p in PROPS if p not in ('computer', 'sun_breaker', 'closet_lock')},
}
CONTACT_ANCHORS = {"sun_breaker": ("handle",), "phone_sun": ("grip",), "computer": ("center",), "time_machine": ("center",)}
MIN_DURATION_SEC = 3
MAX_DURATION_SEC = 60

class EpisodeValidationError(ValueError):
    """Invalid episode data, with a field path in the message."""

# One structural contract drives both export and runtime validation.
def obj(**fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}

def enum(values):
    return {'type': 'string', 'enum': list(values)}

def num(lo, hi):
    return {'type': 'number', 'minimum': lo, 'maximum': hi}

def string(limit):
    return {'type': 'string', 'minLength': 1, 'maxLength': limit}

def arr(item, lo, hi):
    return {'type': 'array', 'items': item, 'minItems': lo, 'maxItems': hi}

EPISODE_JSON_SCHEMA = obj(
    title=string(100),
    beats=arr(obj(
        dialogue=obj(speaker=enum(SPEAKERS), text=string(240)),
        silent_duration_sec=num(.2, 5),
        smooth_motion=num(0, 1),
        punchline_effects=arr(obj(kind=enum(("impact_frame", "spotlight", "shock", "freeze")), at=num(0,1), duration=num(.08,.8), strength=num(0,1)), 0, 4),
        background=enum(BACKGROUNDS),
        actors=arr(obj(character=enum(CHARACTERS), expression=enum(EXPRESSIONS), x=num(0, 1), y=num(0, 1), scale=num(.25, 2), end_x=num(0,1), end_y=num(0,1), angle=num(-90,90), end_angle=num(-90,90)), 1, 3),
        actions=arr(obj(character=enum(CHARACTERS), action=enum(ACTIONS), start=num(0, 1), end=num(0, 1), intensity=num(0, 1)), 0, 12),
        props=arr(obj(id=string(32), kind=enum(PROPS), state=enum(sorted({s for states in PROP_STATES.values() for s in states})), x=num(0, 1), y=num(0, 1), scale=num(.1, 2), attached_to=enum(('', *CHARACTERS))), 0, 10),
        prop_changes=arr(obj(prop_id=string(32), state=enum(sorted({s for states in PROP_STATES.values() for s in states})), at=num(0, 1)), 0, 12),
        contacts=arr(obj(character=enum(CHARACTERS[:2]), prop_id=string(32), hand=enum(("left", "right")), anchor=enum(("handle", "grip", "center")), start=num(0,1), end=num(0,1)), 0, 6),
        camera=obj(mode=enum(CAMERAS), targets=arr(enum(CHARACTERS), 0, 3), intensity=num(0, 1)),
        sfx=arr(obj(name=enum(SFX), at=num(0, 1), volume=num(0, 1)), 0, 8),
    ), 1, 32),
)

for optional in ("contacts", "dialogue", "silent_duration_sec", "smooth_motion", "punchline_effects"):
    EPISODE_JSON_SCHEMA["properties"]["beats"]["items"]["required"].remove(optional)
EPISODE_JSON_SCHEMA["properties"]["beats"]["items"]["properties"]["contacts"]["items"]["required"].remove("anchor")

EPISODE_JSON_SCHEMA["properties"]["beats"]["items"]["properties"]["actors"]["items"]["properties"]["floor_y"] = num(0,1)

for field in ("end_x", "end_y", "angle", "end_angle"):
    EPISODE_JSON_SCHEMA["properties"]["beats"]["items"]["properties"]["actors"]["items"]["required"].remove(field)

_prop_fields = EPISODE_JSON_SCHEMA["properties"]["beats"]["items"]["properties"]["props"]["items"]["properties"]
_prop_fields.update(pickup_at=num(0,1), release_at=num(0,1), carrier=enum(CHARACTERS[:2]), floor_y=num(0,1))

_CODE = re.compile(r'```|\b(?:exec|eval|__import__|compile)\s*\(|\b(?:os|subprocess|bpy)\s*\.', re.I)
_ID = re.compile(r'[a-zA-Z][a-zA-Z0-9_]{0,31}\Z')

def fail(path, message):
    raise EpisodeValidationError(f'{path}: {message}')

def _check(value, spec, path):
    kind = spec['type']
    if kind == 'object':
        if not isinstance(value, dict): fail(path, 'expected object')
        missing = set(spec['required']) - value.keys()
        extra = value.keys() - spec['properties'].keys()
        if missing or extra: fail(path, f'missing={sorted(missing)} unknown={sorted(map(str, extra))}')
        for key, child in spec['properties'].items():
            if key in value: _check(value[key], child, f'{path}.{key}')
    elif kind == 'array':
        if not isinstance(value, list) or not spec['minItems'] <= len(value) <= spec['maxItems']: fail(path, 'invalid array or length')
        for i, item in enumerate(value): _check(item, spec['items'], f'{path}[{i}]')
    elif kind == 'number':
        if type(value) not in (int, float) or not spec['minimum'] <= value <= spec['maximum']: fail(path, 'number outside allowed range')
    elif kind == 'string':
        if not isinstance(value, str): fail(path, 'expected string')
        if 'enum' in spec:
            if value not in spec['enum']: fail(path, 'unsupported value')
        elif not value.strip() or len(value) > spec['maxLength'] or _CODE.search(value) or any(ord(c) < 32 for c in value): fail(path, 'invalid text')

@dataclass(frozen=True)
class DialogueSpec:
    speaker: str
    text: str

@dataclass(frozen=True)
class ActorPose:
    character: str
    expression: str
    x: float
    y: float
    scale: float
    end_x: float | None = None
    end_y: float | None = None
    angle: float = 0.
    end_angle: float | None = None
    floor_y: float | None = None

@dataclass(frozen=True)
class ActionSpec:
    character: str
    action: str
    start: float
    end: float
    intensity: float

@dataclass(frozen=True)
class PropSpec:
    id: str
    kind: str
    state: str
    x: float
    y: float
    scale: float
    attached_to: str
    pickup_at: float | None = None
    release_at: float | None = None
    carrier: str = ""
    floor_y: float | None = None

@dataclass(frozen=True)
class PropChange:
    prop_id: str
    state: str
    at: float

@dataclass(frozen=True)
class CameraSpec:
    mode: str
    targets: tuple[str, ...]
    intensity: float

@dataclass(frozen=True)
class SfxCueSpec:
    name: str
    at: float
    volume: float

@dataclass(frozen=True)
class ContactSpec:
    character: str
    prop_id: str
    hand: str
    start: float
    end: float
    anchor: str = "handle"

@dataclass(frozen=True)
class PunchlineCue:
    kind: str
    at: float
    duration: float
    strength: float

@dataclass(frozen=True)
class BeatSpec:
    dialogue: DialogueSpec
    background: str
    actors: tuple[ActorPose, ...]
    actions: tuple[ActionSpec, ...]
    props: tuple[PropSpec, ...]
    prop_changes: tuple[PropChange, ...]
    camera: CameraSpec
    sfx: tuple[SfxCueSpec, ...]
    contacts: tuple[ContactSpec, ...] = ()
    silent_duration_sec: float = 0.
    smooth_motion: float = 0.
    punchline_effects: tuple[PunchlineCue, ...] = ()

@dataclass(frozen=True)
class Comedy2DEpisode:
    title: str
    beats: tuple[BeatSpec, ...]


def validate_episode(payload: dict[str, Any]) -> Comedy2DEpisode:
    """Parse untrusted JSON data. Each beat has dialogue or an explicit silent duration and a complete scene snapshot."""
    _check(payload, EPISODE_JSON_SCHEMA, 'episode')
    beats = []
    for i, b in enumerate(payload['beats']):
        path = f'beats[{i}]'
        actors = {a['character'] for a in b['actors']}
        if len(actors) != len(b['actors']): fail(path, 'duplicate actor')
        if ('dialogue' in b) == ('silent_duration_sec' in b): fail(path, 'provide exactly one of dialogue or silent_duration_sec')
        dialogue = DialogueSpec(**b['dialogue']) if 'dialogue' in b else DialogueSpec('', '')
        speaker = dialogue.speaker
        if speaker and speaker != 'System' and speaker not in actors: fail(path, 'speaker not in scene')
        for a in b['actors']:
            if 'floor_y' in a and a['character']=='Demon': fail(path, 'grounding supports human characters only')
            if (a['expression'] in ('scary', 'terrified')) != (a['character'] == 'Demon'): fail(path, 'expression incompatible with character')
        for j, a in enumerate(b['actions']):
            if a['character'] not in actors or a['start'] >= a['end']: fail(path, 'invalid action actor or interval')
            if a['character'] == 'Demon' and a['action'] in ('facepalm', 'point', 'scratch_head'): fail(path, 'gesture requires Bro or Dude')
            for prev in b['actions'][:j]:
                # Talk and shiver are additive layers; other actions own the base pose.
                layer = lambda x: x if x in ('talk', 'shiver') else 'base'
                if a['character'] == prev['character'] and layer(a['action']) == layer(prev['action']) and max(a['start'], prev['start']) < min(a['end'], prev['end']): fail(path, 'conflicting actions')
        props = {}
        for p in b['props']:
            if not _ID.fullmatch(p['id']) or p['id'] in props: fail(path, 'invalid or duplicate prop ID')
            if p['state'] not in PROP_STATES[p['kind']]: fail(path, 'invalid prop state')
            if p['attached_to'] and p['attached_to'] not in actors: fail(path, 'attachment actor absent')
            if any(k in p for k in ('pickup_at','release_at','carrier')):
                if not ('pickup_at' in p and 'release_at' in p and p.get('carrier') in actors and p['pickup_at'] < p['release_at'] and not p['attached_to'] and p['kind']=='phone_sun'):
                    fail(path, 'invalid phone carry interval')
            if 'floor_y' in p and p['attached_to']: fail(path, 'attached prop cannot be grounded')
            props[p['id']] = p['kind']
        seen = set()
        for c in b['prop_changes']:
            if c['prop_id'] not in props or c['state'] not in PROP_STATES[props[c['prop_id']]]: fail(path, 'invalid prop change')
            key = (c['prop_id'], c['at'])
            if key in seen: fail(path, 'conflicting prop changes')
            seen.add(key)
        contacts = b.get('contacts', [])
        for j, c in enumerate(contacts):
            if c['character'] not in actors or c.get('anchor', 'handle') not in CONTACT_ANCHORS.get(props.get(c['prop_id']), ()) or c['start'] >= c['end']:
                fail(path, 'invalid contact actor, anchor or interval')
            if any(p['id'] == c['prop_id'] and p['attached_to'] for p in b['props']): fail(path, 'contact target must be stationary')
            for prev in contacts[:j]:
                if (c['character'], c['hand']) == (prev['character'], prev['hand']) and max(c['start'],prev['start']) < min(c['end'],prev['end']): fail(path, 'conflicting contacts')
        cam = b['camera']; targets = cam['targets']
        if len(set(targets)) != len(targets) or not set(targets) <= actors: fail(path, 'invalid camera targets')
        expected = {'closeup': 1, 'two_shot': 2}.get(cam['mode'])
        if expected is not None and len(targets) != expected: fail(path, 'wrong camera target count')
        beats.append(BeatSpec(dialogue, b['background'], tuple(ActorPose(**a) for a in b['actors']), tuple(ActionSpec(**a) for a in b['actions']), tuple(PropSpec(**p) for p in b['props']), tuple(PropChange(**c) for c in b['prop_changes']), CameraSpec(cam['mode'], tuple(targets), cam['intensity']), tuple(SfxCueSpec(**s) for s in b['sfx']), tuple(ContactSpec(**c) for c in contacts), b.get("silent_duration_sec", 0.), b.get("smooth_motion", 0.), tuple(PunchlineCue(**c) for c in b.get("punchline_effects", []))))
    return Comedy2DEpisode(payload['title'], tuple(beats))

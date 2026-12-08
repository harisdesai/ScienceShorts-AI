import copy
import unittest
from src.comedy2d.engine.schema import validate_episode, EpisodeValidationError


def fixture():
    beat = dict(dialogue=dict(speaker='Bro', text='Free intelligence!'), background='computer_room', actors=[dict(character='Bro', expression='smug_ram', x=.5, y=.5, scale=1)], actions=[], props=[dict(id='pc', kind='computer', state='idle', x=.5, y=.5, scale=1, attached_to='')], prop_changes=[], camera=dict(mode='closeup', targets=['Bro'], intensity=.5), sfx=[])
    return dict(title='RAM', beats=[copy.deepcopy(beat) for _ in range(3)])

class SchemaTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(len(validate_episode(fixture()).beats), 3)

    def test_invalid(self):
        cases = [
            ('unknown', 1), ('background', 'unknown'),
            ('dialogue', dict(speaker='Dude', text='Hi')),
            ('dialogue', dict(speaker='Bro', text='exec(abc)')),
            ('camera', dict(mode='closeup', targets=['Dude'], intensity=.5)),
            ('sfx', [dict(name='ding', at=float('nan'), volume=1)]),
            ('sfx', [dict(name='ding', at=True, volume=1)]),
            ('sfx', [dict(name='ding', at=1.1, volume=1)]),
            ('prop_changes', [dict(prop_id='missing', state='idle', at=.5)]),
            ('prop_changes', [dict(prop_id='pc', state='broken', at=.5)]),
            ('actions', [dict(character='Bro', action='jump', start=.8, end=.2, intensity=1)]),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                data = fixture(); data['beats'][0][key] = value
                with self.assertRaises(EpisodeValidationError): validate_episode(data)

    def test_action_layers(self):
        data = fixture(); a = dict(character='Bro', action='jump', start=0, end=1, intensity=1)
        data['beats'][0]['actions'] = [a, dict(a, action='talk')]
        validate_episode(data)
        data['beats'][0]['actions'].append(dict(a, action='fall'))
        with self.assertRaises(EpisodeValidationError): validate_episode(data)

    def test_flexible_beat_count(self):
        for count in (1, 20, 32):
            data = fixture()
            data['beats'] = [copy.deepcopy(data['beats'][0]) for _ in range(count)]
            self.assertEqual(len(validate_episode(data).beats), count)
        for count in (0, 33):
            data = fixture()
            data['beats'] = [copy.deepcopy(data['beats'][0]) for _ in range(count)]
            with self.assertRaises(EpisodeValidationError):
                validate_episode(data)

if __name__ == '__main__': unittest.main()

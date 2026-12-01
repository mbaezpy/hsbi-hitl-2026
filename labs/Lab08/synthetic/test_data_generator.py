"""Local API-free checks: python -m unittest test_data_generator."""
import csv
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import data_generator as g


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.labels = g.load_labels()
        self.label = 'account_access_passcode'
        self.info = self.labels[self.label]

    def test_prompt_modes_and_quotas(self):
        a, basic, _ = g.make_prompts(self.label, self.info, 'basic', 7)
        b, guided, quota = g.make_prompts(self.label, self.info, 'guided', 7)
        c, boundary, _ = g.make_prompts(self.label, self.info, 'boundary', 7)
        self.assertEqual(len(self.labels), 9)
        self.assertEqual(a, b); self.assertEqual(a, c)
        self.assertIn(self.info['description'], basic)
        self.assertNotIn(self.info['boundary_guidance'], basic)
        self.assertNotIn(self.info['cases'][0]['guidance'], basic)
        self.assertIn(self.info['boundary_guidance'], guided)
        self.assertIn(self.info['cases'][0]['guidance'], guided)
        self.assertIn(self.info['boundary_guidance'], boundary)
        self.assertNotIn(self.info['cases'][0]['guidance'], boundary)
        self.assertEqual(list(quota.values()), [2, 2, 2, 1])
        self.assertEqual(g.case_id('Blocked dependent task'), 'blocked_dependent_task')
        with self.assertRaisesRegex(ValueError, 'Unresolved'): g.render('{{missing}}', {})

    def test_response_validation(self):
        quota = g.case_quotas(self.info['cases'], 4)
        examples = [{'text': f'Message {i}', 'case_id': name} for i, name in enumerate(quota)]
        valid = json.dumps({'examples': examples})
        self.assertEqual(len(g.validate_response(valid, 4, 'guided', quota)), 4)
        with self.assertRaisesRegex(ValueError, 'valid JSON'): g.validate_response('not json', 1, 'basic', {})
        with self.assertRaisesRegex(ValueError, 'Expected'): g.validate_response(valid, 3, 'guided', quota)
        bad = [dict(x) for x in examples]; bad[-1]['case_id'] = bad[0]['case_id']
        with self.assertRaisesRegex(ValueError, 'quotas'): g.validate_response(json.dumps({'examples': bad}), 4, 'guided', quota)
        bad[-1]['case_id'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'invalid scenario'): g.validate_response(json.dumps({'examples': bad}), 4, 'guided', quota)
        with self.assertRaisesRegex(ValueError, 'null case_id'): g.validate_response(valid, 4, 'basic', {})
        with self.assertRaisesRegex(ValueError, 'duplicates'): g.validate_response(json.dumps({'examples': [{'text':' hi ', 'case_id':None}, {'text':'Hi', 'case_id':None}]}), 2, 'basic', {})
        with self.assertRaisesRegex(ValueError, 'missing case_id'): g.validate_response('{"examples":[{"text":"hi"}]}', 1, 'basic', {})

    def test_mock_generation_and_overwrite(self):
        response = json.dumps({'examples': [{'text':'First message', 'case_id':None}, {'text':'Second message', 'case_id':None}]})
        mock = types.SimpleNamespace(generate=lambda *args: response)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'KICONNECT_API_KEY':'dummy', 'KICONNECT_MODEL':'dummy'}), patch.object(g.importlib, 'import_module', return_value=mock), redirect_stdout(StringIO()):
            args = ['--mode','basic','--label',self.label,'--n-per-class','2','--output-dir',directory]
            g.main(args)
            path = Path(directory)/'synthetic-basic.csv'
            with path.open(newline='', encoding='utf-8') as stream: rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2); self.assertEqual(list(rows[0]), ['text','label','case'])
            self.assertEqual(rows[0]['label'], self.label); self.assertEqual(rows[0]['case'], '')
            original = path.read_bytes()
            with self.assertRaises(FileExistsError): g.main(args)
            self.assertEqual(path.read_bytes(), original)
            g.main(args + ['--overwrite']); self.assertEqual(path.read_bytes(), original)
            bad_dir = Path(directory)/'bad'; mock.generate = lambda *args: '{"examples":[]}'
            with redirect_stderr(StringIO()), self.assertRaisesRegex(RuntimeError, 'failed validation'):
                g.main(args[:-1] + [str(bad_dir)])
            self.assertFalse((bad_dir/'synthetic-basic.csv').exists())

    def test_guided_mock_csv(self):
        quotas = g.case_quotas(self.info['cases'], 7)
        items = [{'text':f'{name} {index}', 'case_id':name} for name,n in quotas.items() for index in range(n)]
        mock = types.SimpleNamespace(generate=lambda *args: json.dumps({'examples':items}))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'KICONNECT_API_KEY':'dummy', 'KICONNECT_MODEL':'dummy'}), patch.object(g.importlib, 'import_module', return_value=mock), redirect_stdout(StringIO()):
            g.main(['--mode','guided','--label',self.label,'--n-per-class','7','--output-dir',directory])
            with (Path(directory)/'synthetic-guided.csv').open(newline='',encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
            self.assertEqual({k:sum(r['case']==k for r in rows) for k in quotas}, quotas)

    def test_dry_run_never_calls_provider(self):
        with patch.object(g.importlib, 'import_module', side_effect=AssertionError('API called')), redirect_stdout(StringIO()):
            g.main(['--mode','all','--label',self.label,'--dry-run'])


    def test_provider_request_formats(self):
        import kiconnect_client, gemini_client, openai_client
        calls = []
        def chat_create(**kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"examples":[]}'))])
        def responses_create(**kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(output_text='{"examples":[]}')
        class FakeClient:
            def __init__(self, **kwargs):
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=chat_create))
                self.responses = types.SimpleNamespace(create=responses_create)
        with patch.dict('sys.modules', {'openai':types.SimpleNamespace(OpenAI=FakeClient)}):
            for adapter in [kiconnect_client, gemini_client, openai_client]:
                self.assertEqual(adapter.generate('secret','model','system','user',g.SCHEMA), '{"examples":[]}')
        self.assertEqual([x['model'] for x in calls], ['model']*3)
        self.assertEqual(calls[0]['response_format']['type'], 'json_schema')
        self.assertEqual(calls[1]['response_format']['type'], 'json_schema')
        self.assertEqual(calls[2]['text']['format']['type'], 'json_schema')
        self.assertEqual(calls[2]['input'][1]['content'], 'user')


if __name__ == '__main__': unittest.main()

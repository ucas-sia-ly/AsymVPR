"""Small filesystem fixtures and a fake API; no GPU, model, or network needed."""
import json
import gzip
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from generation import night
from generation.freeze import sha256
from generation.freeze import freeze


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'gsv/Images/City/City_0000001.jpg'
        self.source.parent.mkdir(parents=True)
        Image.new('RGB', (8, 6), 'gray').save(self.source)
        self.raw = self.root / 'api.png'
        Image.new('RGB', (16, 12), 'navy').save(self.raw)
        self.meta = self.root / 'api.json'
        self.meta.write_text('{}')
        self.job = dict(sample_id='sample_1', city='City', place_id=1, style_id='led_lamps',
                        source_relpath='Images/City/City_0000001.jpg',
                        source_sha256=sha256(self.source), source_dimensions=[8, 6],
                        prompt='Night scene', negative_prompt='', seed=12,
                        sampling={'target_shape': [12, 16]}, historical_quality={'raw_quality_verdict': 'unknown'},
                        output_sha256='historical', raw_output_sha256='historical', metadata_sha256='historical')
        self.recipes = self.root / 'recipes'
        self.recipes.mkdir()
        (self.recipes / 'jobs.jsonl.gz').write_bytes(b'fixture used only by generate')
        self.args = SimpleNamespace(output=self.root / 'output', source_root=self.root / 'gsv',
                                    recipes=self.recipes, url='http://localhost:8001/generate',
                                    timeout=30, retry_uncertain=False, dataset=self.root / 'existing')
        self.health = dict(json.loads((night.ROOT / 'backend_identity.json').read_text()),
                           model_loaded=True, generator_ready=True)
        self.response = dict(result_path=str(self.raw), source_dimensions=[8, 6],
                             target_shape=[12, 16], canvas_policy='source_aspect_v1')
        self.posts = 0
        owner = self

        class Response:
            def __init__(self, data):
                self.data = data

            def raise_for_status(self):
                pass

            def json(self):
                return self.data

        class Session:
            def get(self, *a, **kw):
                return Response(owner.health)

            def post(self, *a, **kw):
                owner.posts += 1
                return Response(owner.response)

        requests_stub = ModuleType('requests')
        requests_stub.Session = Session
        self.session = patch.dict(sys.modules, {'requests': requests_stub})
        self.session.start()
        self.addCleanup(self.session.stop)

    def test_generate_and_resume_without_duplicate_post(self):
        night.generate(self.args, [self.job])
        night.generate(self.args, [self.job])
        self.assertEqual(self.posts, 1)
        directory = night.pair_path(self.args.output, self.job)
        with Image.open(directory / 'night.png') as image:
            self.assertEqual(image.size, (8, 6))
        row = json.loads((directory / 'record.json').read_text())
        self.assertFalse(row['eligible_for_training'])
        self.assertEqual(row['historical_quality'], self.job['historical_quality'])
        self.assertEqual(json.loads((self.args.output / 'complete.json').read_text())['count'], 1)
        (directory / 'night.png').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            night.generate(self.args, [self.job])
        self.assertEqual(self.posts, 1)

    def test_source_corruption_blocks_post(self):
        self.source.write_bytes(b'wrong source')
        with self.assertRaisesRegex(ValueError, 'Source checksum mismatch'):
            night.generate(self.args, [self.job])
        self.assertEqual(self.posts, 0)

    def test_wrong_service_blocks_post(self):
        self.health['source_commit'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            night.generate(self.args, [self.job])
        self.assertEqual(self.posts, 0)

    def test_uncertain_post_is_not_repeated(self):
        directory = night.pair_path(self.args.output, self.job)
        directory.mkdir(parents=True)
        night.atomic_json(directory / 'request.json', {'recipe_sha256': night.fingerprint(self.job)})
        with self.assertRaisesRegex(ValueError, 'Uncertain prior request'):
            night.generate(self.args, [self.job])
        self.assertEqual(self.posts, 0)

    def test_saved_response_recovers_without_post(self):
        directory = night.pair_path(self.args.output, self.job)
        directory.mkdir(parents=True)
        night.atomic_json(directory / 'response.json',
                          {'recipe_sha256': night.fingerprint(self.job), 'response': self.response})
        night.generate(self.args, [self.job])
        self.assertEqual(self.posts, 0)

    def test_wrong_canvas_is_not_published(self):
        self.response['target_shape'] = [16, 12]
        with self.assertRaisesRegex(ValueError, 'canvas differs'):
            night.generate(self.args, [self.job])
        self.assertFalse((self.args.output / 'complete.json').exists())

    def test_export_preserves_bytes_and_source_mapping(self):
        directory = night.pair_path(self.args.dataset, self.job)
        directory.mkdir(parents=True)
        for name, field in night.FILES.items():
            content = self.meta if name.endswith('.json') else self.raw
            (directory / name).write_bytes(content.read_bytes())
            self.job[field] = sha256(directory / name)
        night.export_existing(self.args, [self.job])
        target = night.pair_path(self.args.output, self.job)
        night.check_files(target, self.job)
        self.assertEqual((target / 'source.jpg').resolve(), self.source)
        self.assertEqual(self.posts, 0)

    def test_freeze_recovers_missing_sampling_from_verified_sidecar(self):
        directory = night.pair_path(self.args.dataset, self.job)
        directory.mkdir(parents=True)
        metadata = dict(self.response, seed=self.job['seed'], raw_dimensions=[16, 12])
        night.atomic_json(directory / 'generation.json', metadata)
        row = dict(self.job, condition='night', sampling={}, source_path=str(self.source),
                   dataset_stage='original', generation_campaign='original',
                   dataset_identity=self.job['sample_id'], result_sha256='historical',
                   metadata_sha256=sha256(directory / 'generation.json'))
        manifest = self.args.dataset / 'manifest.jsonl'
        manifest.write_text(json.dumps(row) + '\n')
        night.atomic_json(self.args.dataset / 'complete.json',
                          dict(manifest_sha256=sha256(manifest), count=1, by_city={'City': 1}))
        output = self.root / 'new_recipes'
        freeze(self.args.dataset, output)
        with gzip.open(output / 'jobs.jsonl.gz', 'rt') as f:
            recovered = json.loads(f.readline())
        self.assertEqual(recovered['sampling']['target_shape'], [12, 16])
        self.assertEqual(recovered['sampling_recovered_from'], 'sha256_verified_generation_sidecar')
        (directory / 'generation.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'sidecar checksum mismatch'):
            freeze(self.args.dataset, self.root / 'bad_recipes')


if __name__ == '__main__':
    unittest.main()
